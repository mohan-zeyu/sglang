"""How often do independent verify rows share the exact recurrent checkpoint?

Reads the JSONL written by a server run with SGLANG_SPEC_CHECKPOINT_TRACE_PATH.
Within one verify step (one batch), rows with the same checkpoint_hash entered
verify with identical recurrent state, so a shared kernel could read that
state once. Reported:

  read saving   = 1 - distinct checkpoints / rows   (fraction of S0 reads saved)
  by round r    = the same, restricted to each request's r-th verify
  prompt-only   = rows sharing a prompt in the same step but NOT the checkpoint
                  (what a "common prompt" heuristic would wrongly count)

  python analyze_checkpoint_trace.py /tmp/ckpt_trace.*.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from collections import Counter, defaultdict

FIELDS = ["rid", "prompt_hash", "checkpoint_hash", "checkpoint_len", "verify_idx", "accept_len"]


def load(paths):
    steps = []
    for pattern in paths:
        for path in sorted(glob.glob(pattern)):
            with open(path) as f:
                for line in f:
                    obj = json.loads(line)
                    steps.append([dict(zip(FIELDS, r)) for r in obj["rows"]])
    return steps


def bucket(r: int) -> str:
    if r <= 4:
        return str(r)
    if r <= 16:
        return "5-16"
    if r <= 64:
        return "17-64"
    return "65+"


def bar(frac: float, width: int = 30) -> str:
    n = round(frac * width)
    return "#" * n + "." * (width - n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+")
    p.add_argument("--json", default=None, help="also write the summary here")
    args = p.parse_args()

    steps = load(args.paths)
    rows_by_bucket = Counter()
    distinct_by_bucket = Counter()
    share_ge2_by_bucket = Counter()
    total_rows = total_distinct = prompt_only_rows = 0
    last_shared_round = defaultdict(lambda: -1)  # rid -> last verify_idx with a partner
    rid_prompt = {}
    accept = []

    for rows in steps:
        ckpt_count = Counter(r["checkpoint_hash"] for r in rows)
        prompt_count = Counter(r["prompt_hash"] for r in rows)
        seen = set()
        for r in rows:
            b = bucket(r["verify_idx"])
            rows_by_bucket[b] += 1
            total_rows += 1
            accept.append(r["accept_len"])
            rid_prompt[r["rid"]] = r["prompt_hash"]
            if r["checkpoint_hash"] not in seen:
                seen.add(r["checkpoint_hash"])
                distinct_by_bucket[b] += 1
                total_distinct += 1
            if ckpt_count[r["checkpoint_hash"]] >= 2:
                share_ge2_by_bucket[b] += 1
                last_shared_round[r["rid"]] = max(last_shared_round[r["rid"]], r["verify_idx"])
            elif prompt_count[r["prompt_hash"]] >= 2:
                prompt_only_rows += 1

    if total_rows == 0:
        print("no rows: was the server started with SGLANG_SPEC_CHECKPOINT_TRACE_PATH and a spec-v2 algorithm?")
        return

    saving = 1 - total_distinct / total_rows
    order = ["0", "1", "2", "3", "4", "5-16", "17-64", "65+"]
    print(f"steps={len(steps)} rows={total_rows} requests={len(rid_prompt)} "
          f"mean accept_len={statistics.mean(accept):.2f}")
    print(f"\nS0 read saving over the whole run: {saving:6.2%}  {bar(saving)}")
    print(f"rows sharing only the prompt (not the checkpoint): {prompt_only_rows / total_rows:6.2%}")
    print("\nby verify round  rows    share>=2   read saving")
    by_round = {}
    for b in order:
        n = rows_by_bucket[b]
        if not n:
            continue
        s = 1 - distinct_by_bucket[b] / n
        by_round[b] = {"rows": n, "share_ge2": share_ge2_by_bucket[b] / n, "read_saving": s}
        print(f"  {b:>6}  {n:8d}   {share_ge2_by_bucket[b] / n:7.1%}   {s:7.1%}  {bar(s)}")

    rounds = [last_shared_round[rid] for rid in rid_prompt]
    never = sum(r < 0 for r in rounds)
    shared_rounds = sorted(r for r in rounds if r >= 0)
    print(f"\nlast round a request still had a partner: never={never}/{len(rounds)}", end="")
    if shared_rounds:
        q = lambda f: shared_rounds[min(len(shared_rounds) - 1, int(f * len(shared_rounds)))]  # noqa: E731
        print(f", median={q(0.5)}, p90={q(0.9)}, max={shared_rounds[-1]}")
    else:
        print()

    after_first = sum(rows_by_bucket[b] - distinct_by_bucket[b] for b in order if b != "0")
    saving_after_first = after_first / total_rows
    print(f"\nsaving from rounds >= 1 only: {saving_after_first:6.2%} of all S0 reads")
    print("stop rule: if this is ~0 and round 0 alone is a small share of reads, "
          "sharing disappears after the first round -- stop before the scheduler.")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(
                {
                    "rows": total_rows,
                    "read_saving": saving,
                    "saving_after_first_round": saving_after_first,
                    "prompt_only_rows": prompt_only_rows / total_rows,
                    "by_round": by_round,
                    "last_shared_round": {"never": never, "values": shared_rounds},
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
