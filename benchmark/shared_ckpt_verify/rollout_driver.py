"""Send GRPO-style rollout groups to a running SGLang server.

Each prompt is sent as G independent chat requests with distinct seeds (how
RL trainers fan out a group), so the server sees them as unrelated requests
that happen to share a prompt. Run the server with
SGLANG_SPEC_CHECKPOINT_TRACE_PATH set, then analyze the trace with
analyze_checkpoint_trace.py.

  python rollout_driver.py --port 30000 --num-prompts 32 --fanout 8 \
      --concurrent-groups 2 --max-tokens 2048
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Short GSM8K/MATH-style prompts (written for this script); use --prompts-file
# for a real RL dataset.
BUILTIN_PROMPTS = [
    "A bakery sells muffins for $3 and cookies for $1.50. Mia buys 4 muffins and 6 cookies and pays with a $50 bill. How much change does she get?",
    "A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. What is its average speed for the whole trip?",
    "Find all real x such that x^2 - 5x + 6 = 0, then compute the sum of their squares.",
    "A rectangle has perimeter 46 and area 120. What are its side lengths?",
    "How many positive integers less than 1000 are divisible by 7 but not by 11?",
    "Tom is twice as old as Ann. In 6 years the sum of their ages will be 48. How old is Ann now?",
    "What is the remainder when 2^100 is divided by 13?",
    "A tank fills in 6 hours with pipe A and 9 hours with pipe B. How long with both pipes open?",
    "Compute the number of ways to arrange the letters of the word BALLOON.",
    "If log_2(x) + log_2(x - 2) = 3, find x.",
    "A store discounts a $240 jacket by 25%, then adds 8% sales tax. What is the final price?",
    "Find the sum of the interior angles of a convex 14-gon, in degrees.",
    "Solve for integers: 3x + 5y = 47 with x, y positive. List all solutions.",
    "The mean of five numbers is 18. Four of them are 12, 20, 15 and 25. What is the fifth?",
    "What is the smallest positive integer n such that n! has at least 20 trailing zeros?",
    "A circle is inscribed in a square of side 10. What is the area between the circle and the square?",
    "Write a Python function that returns the longest palindromic substring of a string, and explain its complexity.",
    "Explain step by step how to reverse a singly linked list in place, then give C code.",
    "Prove that the square root of 2 is irrational.",
    "A farmer has chickens and cows, 30 heads and 74 legs in total. How many cows are there?",
]


def load_prompts(path: Path | None, n: int) -> list[str]:
    if path is None:
        prompts = BUILTIN_PROMPTS
    else:
        prompts = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                obj = json.loads(line) if line.startswith("{") else {"prompt": line}
                prompts.append(obj.get("prompt") or obj.get("question") or obj["text"])
    return [prompts[i % len(prompts)] for i in range(n)]


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def run_group(args, prompt: str, group_idx: int) -> list[dict]:
    url = f"http://{args.host}:{args.port}/v1/chat/completions"
    bodies = []
    for j in range(args.fanout):
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed + group_idx * 1000 + j,
        }
        if args.top_k is not None:
            body["top_k"] = args.top_k
        if args.chat_template_kwargs:
            body["chat_template_kwargs"] = json.loads(args.chat_template_kwargs)
        bodies.append(body)
    with ThreadPoolExecutor(args.fanout) as pool:
        outs = list(pool.map(lambda b: post(url, b, args.timeout), bodies))
    return [
        {
            "group": group_idx,
            "member": j,
            "completion_tokens": o["usage"]["completion_tokens"],
            "text_head": o["choices"][0]["message"].get("content", "")[:120]
            if o["choices"][0]["message"].get("content")
            else (o["choices"][0]["message"].get("reasoning_content") or "")[:120],
        }
        for j, o in enumerate(outs)
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--model", default="default")
    p.add_argument("--num-prompts", type=int, default=32)
    p.add_argument("--fanout", type=int, default=8)
    p.add_argument("--concurrent-groups", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=2048)
    # RL rollouts usually sample at temperature 1.0; rerun with the model's
    # recommended chat settings to see the serving case.
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--chat-template-kwargs", default=None, help='e.g. \'{"enable_thinking": true}\'')
    p.add_argument("--prompts-file", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--out", type=Path, default=Path("rollouts.jsonl"))
    args = p.parse_args()

    prompts = load_prompts(args.prompts_file, args.num_prompts)
    t0 = time.time()
    with ThreadPoolExecutor(args.concurrent_groups) as pool, args.out.open("w") as f:
        for rows in pool.map(lambda ip: run_group(args, ip[1], ip[0]), enumerate(prompts)):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            print(f"group {rows[0]['group']}: tokens {[r['completion_tokens'] for r in rows]}")
    print(f"done in {time.time() - t0:.0f}s, wrote {args.out}")


if __name__ == "__main__":
    main()
