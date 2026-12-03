# Shared-checkpoint GDN verification: week-1 prototype

Question: when several independent rollouts enter a DFlash verify step from the
**same** recurrent checkpoint S0, can one kernel read S0 once for all of them,
even though their drafts differ?

```
 today (per request)                    shared (per group of G)
 req0: S0 copy0 ──► verify(d0)          S0 ──┬─► [W0;Qg0]  ┐
 req1: S0 copy1 ──► verify(d1)               ├─► [W1;Qg1]  ├ one [G*T,K]x[K,V] GEMM
 ...                                         └─► [W7;Qg7]  ┘
 req7: S0 copy7 ──► verify(d7)          then per request: small T x T causal part,
                                        sample, commit own prefix to own slot
 S0 reads: G                            S0 reads: 1   (state writes stay G)
```

Math, per head, chunked/WY form of one T-token block:
`U = Ub - W S0`, `O = Qg S0 + M U`, commit `S_L = gamma_L S0 + Kd_L^T U[:L]`.
Only the `S0` products are shared; `W, Ub, Qg, M` don't touch S0.

## Files

| file | what |
|---|---|
| `gdn_shared_verify.py` | Triton grouped verify + commit kernels, fp64 reference, SGLang recurrent baseline wrapper |
| `bench_shared_verify.py` | correctness checks + single-layer benchmark (fan-out 2/4/8, draft 4/8) |
| `rollout_driver.py` | sends GRPO-style groups (G separate requests, distinct seeds) |
| `analyze_checkpoint_trace.py` | read saving by verify round, from the server trace |
| `python/sglang/srt/speculative/checkpoint_trace.py` | env-gated trace hook (`SGLANG_SPEC_CHECKPOINT_TRACE_PATH`), off by default |

## Run on the 5090

Install this branch (editable) in your SGLang env:

```bash
git clone -b claude/project-thread-bwwheb https://github.com/mohan-zeyu/sglang
cd sglang && pip install -e "python"
cd benchmark/shared_ckpt_verify
```

### 1. Kernel prototype (~10 min, no model needed)

```bash
python bench_shared_verify.py --out kernel_bf16.json
python bench_shared_verify.py --state-dtype fp32 --out kernel_fp32.json
```

Exit code 1 means a correctness check failed. The table compares `shared`
against `ind_same` (independent verifies pointing at one buffer, so L2 reuse is
already free) and against SGLang's production recurrent kernel. Shapes default
to the Qwen3.8-27B GDN layer (16 qk heads, 48 v heads, dim 128).

### 2. Checkpoint-sharing measurement (~30-60 min)

Server: the cookbook's RTX 5090 DFlash2 recipe for Qwen3.8-27B (NVFP4 FP4-head,
bf16 SSM state), with three deliberate divergences: `--max-running-requests 8`
and `--cuda-graph-max-bs-decode 8` (the cookbook pins 1; a group needs 8), and
`--disable-radix-cache` (1 state slot per request so 8 fit; it does not change
which checkpoints are equal).

```bash
SGLANG_SPEC_CHECKPOINT_TRACE_PATH=/tmp/ckpt_trace python -m sglang.launch_server \
  --trust-remote-code --model-path RadixArk/Qwen3.8-27B-NVFP4 \
  --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.91 --chunked-prefill-size 1024 \
  --attention-backend flashinfer --reasoning-parser qwen3 --mamba-ssm-dtype bfloat16 \
  --speculative-algorithm DFLASH --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 \
  --speculative-num-draft-tokens 8 \
  --max-running-requests 8 --cuda-graph-max-bs-decode 8 --disable-radix-cache --port 30000
```

Client (one group of 8 at a time, RL-style temperature 1.0):

```bash
python rollout_driver.py --num-prompts 20 --fanout 8 --concurrent-groups 1 --max-tokens 2048
python analyze_checkpoint_trace.py "/tmp/ckpt_trace.*.jsonl" --json sharing_t1.json
```

Then repeat with Qwen's recommended thinking settings (`--temperature 0.6
--top-p 0.95 --top-k 20`), deleting the old trace files first. If boot OOMs,
drop to `--max-running-requests 4 --fanout 4`.

## Stop rule

Stop before touching the scheduler if the analyzer shows sharing only at
round 0 (`saving from rounds >= 1` near 0) **and** the kernel gain at the
measured fan-out is small. Round 0 is roughly 1 of ~250 rounds for a 2k-token
rollout at accept length ~4, so round-0-only sharing caps the end-to-end S0
read saving well under 1%.

Upper bound to keep in mind even if sharing persists: commit still writes G
states, so per-layer state traffic goes from `G reads + G writes` to
`1 read + G writes`, at most a 2x cut, and the 5090's 96 MB L2 can already hold
a whole group's S0 (1.5 MB/layer bf16).
