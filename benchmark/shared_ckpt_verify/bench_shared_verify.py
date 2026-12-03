"""Single-layer benchmark + correctness check for shared-checkpoint GDN verify.

Variants (all verify B requests of T draft tokens; B = num_groups * G):
  sgl_recurrent_distinct  SGLang's production recurrent verify, each request
                          reads its own copy of S0 (what serving does today)
  sgl_recurrent_same      same kernel, all members' indices point at ONE buffer
                          (free L2 reuse, the control the pitch asks for)
  chunk_indep_distinct    this prototype's chunk kernel, group size 1, own copy
  chunk_indep_same        group size 1, every member points at the group's buffer
  chunk_shared            group size G, S0 read once per (group, head, V-tile)

Timing uses triton.testing.do_bench, which zeroes a 256 MB buffer before each
call (cold L2; the 5090 has 96 MB). Reuse *inside* one launch is kept, which is
the real serving pattern. The S0-free `prepare` step is timed separately: it is
identical for every chunk variant and would be a fused kernel in production.

Example (RTX 5090, Qwen3.8-27B GDN shapes):
  python bench_shared_verify.py --out results_5090.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch
import triton
from triton.testing import do_bench

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gdn_shared_verify as gsv  # noqa: E402

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def build_pool(*, B: int, G: int, HV: int, K: int, V: int, dtype, device, seed: int):
    """Slots 0..B-1: each request's own slot, holding its group's S0.
    Slots B..B+B/G-1: one extra checkpoint buffer per group (for *_same)."""
    num_groups = B // G
    gen = torch.Generator(device="cpu").manual_seed(seed)
    s0 = (torch.randn(num_groups, HV, V, K, generator=gen) * 0.3).to(device, dtype)
    pool = torch.empty(B + num_groups, HV, V, K, device=device, dtype=dtype)
    pool[:B] = s0.repeat_interleave(G, dim=0)
    pool[B:] = s0
    return pool


def make_case(args, *, B: int, G: int, T: int, device):
    raw = gsv.make_inputs(
        num_reqs=B,
        draft_len=T,
        num_k_heads=args.num_k_heads,
        num_v_heads=args.num_v_heads,
        head_k_dim=args.head_k_dim,
        head_v_dim=args.head_v_dim,
        device=device,
        seed=args.seed,
    )
    pool = build_pool(
        B=B,
        G=G,
        HV=args.num_v_heads,
        K=args.head_k_dim,
        V=args.head_v_dim,
        dtype=DTYPES[args.state_dtype],
        device=device,
        seed=args.seed + 1,
    )
    num_groups = B // G
    i32 = dict(device=device, dtype=torch.int32)
    own = torch.arange(B, **i32)
    group_buf = (B + torch.arange(B, device=device) // G).to(torch.int32)
    shared_members = gsv.contiguous_groups(B, G, device)
    singleton = gsv.contiguous_groups(B, 1, device)
    gen = torch.Generator(device="cpu").manual_seed(args.seed + 2)
    accept_lens = torch.randint(1, T + 1, (B,), generator=gen).to(device)
    layouts = {
        # name: (members, src_slots per group, slot each request reads for sgl kernel)
        "distinct": (singleton, own, own),
        "same": (singleton, group_buf, group_buf),
        # Group reads S0 from member 0's own slot, then member 0 commits into it.
        "shared": (shared_members, shared_members[:, 0].contiguous(), own),
    }
    del num_groups
    return raw, pool, own, accept_lens, layouts


def chunk_fns(prep, pool, own, accept_lens, members, src, cfg, precision):
    bv, nw = cfg
    Kd, gL = gsv.prepare_commit(prep, accept_lens)

    def verify():
        return gsv.grouped_verify(
            prep,
            pool=pool,
            src_slots=src,
            members=members,
            block_v=bv,
            num_warps=nw,
            precision=precision,
        )

    def verify_commit():
        _, U = verify()
        gsv.grouped_commit(
            U,
            Kd,
            gL,
            pool=pool,
            src_slots=src,
            members=members,
            dst_slots=own,
            block_v=bv,
            num_warps=nw,
            precision=precision,
        )

    return verify, verify_commit


def tune(make_fns, configs, reps):
    best = None
    for cfg in configs:
        try:
            v, _ = make_fns(cfg)
            t = do_bench(v, rep=reps)
        except Exception as e:  # noqa: BLE001 - out-of-resources configs
            print(f"    skip cfg {cfg}: {type(e).__name__}", file=sys.stderr)
            continue
        if best is None or t < best[0]:
            best = (t, cfg)
    return best[1]


def rel_err(x: torch.Tensor, ref: torch.Tensor) -> float:
    x, ref = x.double(), ref.double()
    return ((x - ref).norm() / ref.norm().clamp_min(1e-30)).item()


def check_case(args, *, B, G, T, device, precision):
    raw, pool0, own, accept_lens, layouts = make_case(args, B=B, G=G, T=T, device=device)
    prep = gsv.prepare(raw)
    Kd, gL = gsv.prepare_commit(prep, accept_lens)
    O_ref, S_ref = gsv.reference_verify(raw, pool0, own, accept_lens)
    S_ref = S_ref.to(pool0.dtype).double()  # compare after the same storage rounding
    res = {}
    outs = {}
    for name in ("distinct", "same", "shared"):
        members, src, _ = layouts[name]
        pool = pool0.clone()
        O, U = gsv.grouped_verify(
            prep, pool=pool, src_slots=src, members=members, out_dtype=torch.float32,
            precision=precision,
        )
        gsv.grouped_commit(
            U, Kd, gL, pool=pool, src_slots=src, members=members, dst_slots=own,
            precision=precision,
        )
        O = O.permute(0, 2, 1, 3)
        outs[name] = (O, pool[:B].clone())
        res[f"{name}_O_rel"] = rel_err(O, O_ref)
        res[f"{name}_state_rel"] = rel_err(pool[:B], S_ref)
        res[f"{name}_other_slots_untouched"] = bool(torch.equal(pool[B:], pool0[B:]))
    res["shared_vs_distinct_O_bitwise"] = bool(torch.equal(outs["shared"][0], outs["distinct"][0]))
    res["shared_vs_distinct_state_bitwise"] = bool(
        torch.equal(outs["shared"][1], outs["distinct"][1])
    )
    O_sgl = gsv.sglang_recurrent_verify(raw, pool=pool0, src_slots=own)
    if O_sgl is not None:
        res["sgl_recurrent_O_rel"] = rel_err(O_sgl, O_ref)
    return res


def bench_case(args, *, B, G, T, device, configs):
    raw, pool, own, accept_lens, layouts = make_case(args, B=B, G=G, T=T, device=device)
    prep = gsv.prepare(raw)
    row = {"B": B, "G": G, "T": T}
    row["prepare_ms"] = do_bench(lambda: gsv.prepare(raw), rep=args.reps)
    for name in ("distinct", "same", "shared"):
        members, src, _ = layouts[name]
        make = lambda cfg, m=members, s=src: chunk_fns(  # noqa: E731
            prep, pool, own, accept_lens, m, s, cfg, args.precision
        )
        cfg = tune(make, configs, args.tune_reps) if args.tune else configs[0]
        verify, verify_commit = make(cfg)
        key = "chunk_shared" if name == "shared" else f"chunk_indep_{name}"
        row[f"{key}_verify_ms"] = do_bench(verify, rep=args.reps)
        row[f"{key}_verify_commit_ms"] = do_bench(verify_commit, rep=args.reps)
        row[f"{key}_cfg"] = list(cfg)
    for name in ("distinct", "same"):
        slots = layouts[name][2]
        if gsv.sglang_recurrent_verify(raw, pool=pool, src_slots=slots) is None:
            break
        row[f"sgl_recurrent_{name}_verify_ms"] = do_bench(
            lambda s=slots: gsv.sglang_recurrent_verify(raw, pool=pool, src_slots=s),
            rep=args.reps,
        )
    # Bytes of S0 a perfect kernel must read: once per request vs once per group.
    elt = pool.element_size()
    state_bytes = args.num_v_heads * args.head_k_dim * args.head_v_dim * elt
    row["s0_read_MB_indep"] = B * state_bytes / 1e6
    row["s0_read_MB_shared"] = (B // G) * state_bytes / 1e6
    row["state_write_MB"] = B * state_bytes / 1e6
    return row


def print_table(rows):
    cols = [
        ("B", "B"), ("G", "G"), ("T", "T"),
        ("sgl_recurrent_distinct_verify_ms", "sgl_dist"),
        ("sgl_recurrent_same_verify_ms", "sgl_same"),
        ("chunk_indep_distinct_verify_ms", "ind_dist"),
        ("chunk_indep_same_verify_ms", "ind_same"),
        ("chunk_shared_verify_ms", "shared"),
        ("chunk_indep_same_verify_commit_ms", "ind_same+c"),
        ("chunk_shared_verify_commit_ms", "shared+c"),
    ]
    print("\nVerify time per layer, ms (+c = verify then commit accepted prefix)")
    print(" | ".join(h for _, h in cols) + " | shared/ind_same | shared/sgl_same")
    for r in rows:
        cells = []
        for k, _ in cols:
            v = r.get(k)
            cells.append("-" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v)))
        s1 = r["chunk_indep_same_verify_ms"] / r["chunk_shared_verify_ms"]
        sgl = r.get("sgl_recurrent_same_verify_ms")
        s2 = f"{sgl / r['chunk_shared_verify_ms']:.2f}x" if sgl else "-"
        print(" | ".join(cells) + f" | {s1:.2f}x | {s2}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Defaults: Qwen3.8-27B / Qwen3.5-27B GDN layer (16 qk heads, 48 v heads, 128 dims).
    p.add_argument("--num-k-heads", type=int, default=16)
    p.add_argument("--num-v-heads", type=int, default=48)
    p.add_argument("--head-k-dim", type=int, default=128)
    p.add_argument("--head-v-dim", type=int, default=128)
    p.add_argument("--state-dtype", choices=list(DTYPES), default="bf16")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 32, 128])
    p.add_argument("--fanouts", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--draft-lens", type=int, nargs="+", default=[4, 8])
    p.add_argument("--precision", choices=["tf32", "ieee"], default="tf32")
    p.add_argument("--reps", type=int, default=200, help="do_bench rep window (ms)")
    p.add_argument("--tune-reps", type=int, default=50)
    p.add_argument("--no-tune", dest="tune", action="store_false")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--skip-check", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}  triton {triton.__version__}  torch {torch.__version__}")
    configs = [(bv, nw) for bv, nw in itertools.product((16, 32, 64), (2, 4, 8))]
    if not args.tune:
        configs = [(32, 4)]

    report = {"args": {k: str(v) for k, v in vars(args).items()}, "checks": [], "bench": []}
    failures = 0
    if not args.skip_check:
        print("Correctness (rel err vs fp64 recurrence; states compared after storage rounding)")
        tol_O = 1e-5 if args.precision == "ieee" else 5e-3
        tol_S = tol_O if args.state_dtype == "fp32" else 1e-2
        for G, T in itertools.product(args.fanouts, args.draft_lens):
            for precision in dict.fromkeys(("ieee", args.precision)):
                res = check_case(args, B=max(G, 8), G=G, T=T, device=device, precision=precision)
                t_O = 1e-5 if precision == "ieee" else tol_O
                ok = (
                    all(res[f"{n}_O_rel"] < t_O for n in ("distinct", "same", "shared"))
                    and all(res[f"{n}_state_rel"] < max(tol_S, t_O) for n in ("distinct", "same", "shared"))
                    and all(res[f"{n}_other_slots_untouched"] for n in ("distinct", "same", "shared"))
                )
                failures += not ok
                res.update(G=G, T=T, precision=precision, ok=ok)
                report["checks"].append(res)
                print(
                    f"  G={G} T={T} {precision:5s} {'OK ' if ok else 'FAIL'} "
                    f"O_rel shared={res['shared_O_rel']:.1e} distinct={res['distinct_O_rel']:.1e} "
                    f"state_rel shared={res['shared_state_rel']:.1e} "
                    f"bitwise(shared==distinct) O={res['shared_vs_distinct_O_bitwise']} "
                    f"state={res['shared_vs_distinct_state_bitwise']}"
                    + (f" sgl_O_rel={res['sgl_recurrent_O_rel']:.1e}" if "sgl_recurrent_O_rel" in res else "")
                )
    if not args.check_only:
        assert device.type == "cuda", "benchmarking needs a GPU"
        for B, G, T in itertools.product(args.batch_sizes, args.fanouts, args.draft_lens):
            if B % G:
                continue
            print(f"bench B={B} G={G} T={T}", file=sys.stderr)
            report["bench"].append(bench_case(args, B=B, G=G, T=T, device=device, configs=configs))
        print_table(report["bench"])
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.out}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
