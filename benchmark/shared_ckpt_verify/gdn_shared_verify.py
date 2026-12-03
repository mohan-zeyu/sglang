"""Shared-checkpoint GDN target verification: prototype kernels and reference.

Several independent requests that start a verify step from the *same* recurrent
checkpoint S0 can read S0 once. The chunked (WY) form of one GDN verify block
of T draft tokens splits into

  S0-free part (per request, O(T^2 K)):  W, Ub, Qg, M  (see `prepare`)
  S0 part (per request, reads K x V):    U = Ub - W @ S0
                                         O = Qg @ S0 + M @ U
  commit at accepted length L:           S_L = gamma_L * S0 + Kd_L^T @ U[:L]

The grouped kernels stack the S0-reading rows of every member of a group into
one [G*T, K] x [K, BV] matmul per (head, V-tile), so S0 is loaded once per
group. Group size 1 is the independent baseline on the same code path.

State layout matches SGLang's GDN pool: [slots, HV, V, K], K contiguous.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl


class RawInputs(NamedTuple):
    """Per-request verify inputs in the layout the SGLang GDN layer sees."""

    q: torch.Tensor  # [N, T, H, K], pre-l2norm
    k: torch.Tensor  # [N, T, H, K], pre-l2norm
    v: torch.Tensor  # [N, T, HV, V]
    a: torch.Tensor  # [N, T, HV]
    b: torch.Tensor  # [N, T, HV]
    A_log: torch.Tensor  # [HV]
    dt_bias: torch.Tensor  # [HV]


class Prepared(NamedTuple):
    """S0-free per-request terms, fp32, all [N, HV, T, *]."""

    W: torch.Tensor  # [N, HV, T, K]
    Ub: torch.Tensor  # [N, HV, T, V]
    Qg: torch.Tensor  # [N, HV, T, K]
    M: torch.Tensor  # [N, HV, T, T]
    log_gamma: torch.Tensor  # [N, HV, T], inclusive cumsum of log decay
    k: torch.Tensor  # [N, HV, T, K], l2-normed, expanded to HV


def make_inputs(
    *,
    num_reqs: int,
    draft_len: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 0,
) -> RawInputs:
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=gen).to(device=device, dtype=dtype)

    N, T, H, HV, K, V = (
        num_reqs,
        draft_len,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
    )
    # Arbitrary but in the range trained Qwen3.5-style GDN layers land in:
    # per-token decay exp(g) mostly in [0.3, 0.97].
    A_log = torch.log(torch.empty(HV).uniform_(0.5, 4.0, generator=gen)).to(device)
    dt_bias = (torch.randn(HV, generator=gen) * 0.5 - 2.0).to(device)
    return RawInputs(
        q=randn(N, T, H, K),
        k=randn(N, T, H, K),
        v=randn(N, T, HV, V),
        a=randn(N, T, HV),
        b=randn(N, T, HV),
        A_log=A_log.float(),
        dt_bias=dt_bias.float(),
    )


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gates(raw: RawInputs, softplus_threshold: float = 20.0):
    """Same gate math as SGLang's fused_sigmoid_gating kernel (softplus_beta=1)."""
    x = raw.a.float() + raw.dt_bias.float()
    softplus = torch.where(x <= softplus_threshold, torch.log1p(torch.exp(x)), x)
    g = -torch.exp(raw.A_log.float()) * softplus
    beta = torch.sigmoid(raw.b.float())
    return g, beta  # [N, T, HV] each


def _expand_heads(raw: RawInputs, compute_dtype: torch.dtype):
    N, T, H, K = raw.q.shape
    HV = raw.v.shape[2]
    head_map = torch.arange(HV, device=raw.q.device) // (HV // H)
    scale = K**-0.5
    q = _l2norm(raw.q.to(compute_dtype))[:, :, head_map] * scale
    k = _l2norm(raw.k.to(compute_dtype))[:, :, head_map]
    v = raw.v.to(compute_dtype)
    g, beta = gates(raw)
    to_nhtd = lambda x: x.permute(0, 2, 1, 3).contiguous()  # noqa: E731
    return (
        to_nhtd(q),
        to_nhtd(k),
        to_nhtd(v),
        g.to(compute_dtype).permute(0, 2, 1).contiguous(),
        beta.to(compute_dtype).permute(0, 2, 1).contiguous(),
    )


def prepare(raw: RawInputs) -> Prepared:
    q, k, v, g, beta = _expand_heads(raw, torch.float32)
    T = q.shape[2]
    c = torch.cumsum(g, dim=-1)  # [N, HV, T]
    idx = torch.arange(T, device=q.device)
    incl = idx[:, None] >= idx[None, :]
    strict = idx[:, None] > idx[None, :]
    diff = c[..., :, None] - c[..., None, :]
    decay_incl = torch.where(incl, torch.exp(torch.where(incl, diff, 0.0)), 0.0)
    decay_strict = torch.where(strict, decay_incl, 0.0)

    kk = k @ k.transpose(-1, -2)
    A = beta[..., :, None] * kk * decay_strict
    eye = torch.eye(T, device=q.device, dtype=torch.float32)
    lower = eye + A
    gamma = torch.exp(c)
    Ub = torch.linalg.solve_triangular(
        lower, beta[..., None] * v, upper=False, unitriangular=True
    )
    W = torch.linalg.solve_triangular(
        lower, (beta * gamma)[..., None] * k, upper=False, unitriangular=True
    )
    Qg = gamma[..., None] * q
    M = (q @ k.transpose(-1, -2)) * decay_incl
    return Prepared(
        W=W.contiguous(),
        Ub=Ub.contiguous(),
        Qg=Qg.contiguous(),
        M=M.contiguous(),
        log_gamma=c.contiguous(),
        k=k.contiguous(),
    )


def prepare_commit(prep: Prepared, accept_lens: torch.Tensor):
    """Kd [N, HV, T, K] and gamma_L [N, HV] for committing L tokens (1 <= L <= T)."""
    N, HV, T, _ = prep.k.shape
    L_idx = (accept_lens.long() - 1).clamp(min=0)
    c_L = torch.gather(prep.log_gamma, 2, L_idx[:, None, None].expand(N, HV, 1))
    tok = torch.arange(T, device=prep.k.device)
    keep = tok[None, None, :] <= L_idx[:, None, None]
    w = torch.where(keep, torch.exp(torch.where(keep, c_L - prep.log_gamma, 0.0)), 0.0)
    Kd = (w[..., None] * prep.k).contiguous()
    return Kd, torch.exp(c_L[..., 0]).contiguous()


# ---------------------------------------------------------------------------
# Reference: fp64 token-by-token recurrence.
# ---------------------------------------------------------------------------


def reference_verify(
    raw: RawInputs,
    pool: torch.Tensor,
    src_slots: torch.Tensor,
    accept_lens: Optional[torch.Tensor] = None,
):
    """Returns O [N, T, HV, V] and, if accept_lens is given, the committed
    states [N, HV, V, K] after accept_lens[r] tokens of request r."""
    q, k, v, g, beta = _expand_heads(raw, torch.float64)
    N, HV, T, _ = q.shape
    H = pool[src_slots.long()].double().transpose(-1, -2).clone()  # [N, HV, K, V]
    out = torch.empty(N, HV, T, v.shape[-1], dtype=torch.float64, device=q.device)
    committed = torch.empty_like(H) if accept_lens is not None else None
    for t in range(T):
        H = torch.exp(g[..., t])[..., None, None] * H
        pred = torch.einsum("nhkv,nhk->nhv", H, k[:, :, t])
        u = beta[..., t, None] * (v[:, :, t] - pred)
        H = H + k[:, :, t, :, None] * u[..., None, :]
        out[:, :, t] = torch.einsum("nhkv,nhk->nhv", H, q[:, :, t])
        if accept_lens is not None:
            done = (accept_lens.to(q.device) == t + 1)[:, None, None, None]
            committed = torch.where(done, H, committed)
    O = out.permute(0, 2, 1, 3)
    states = committed.transpose(-1, -2) if committed is not None else None
    return O, states


# ---------------------------------------------------------------------------
# Triton kernels.
# ---------------------------------------------------------------------------


@triton.jit
def _grouped_verify_kernel(
    pool,
    src_slot_ptr,  # [num_groups], slot holding the group's shared S0
    members_ptr,  # [num_groups, MAXG], request ids, -1 = empty
    W,
    Qg,
    Ub,
    M,
    O,  # [N, HV, T, V]
    U,  # [N, HV, T, V], fp32 scratch kept for the commit
    stride_pool_slot,
    HV: tl.constexpr,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    MAXG: tl.constexpr,
    R: tl.constexpr,  # rows per program, >= MAXG * T, power of 2, >= 16
    BV: tl.constexpr,
    PREC: tl.constexpr,
):
    i_g = tl.program_id(0)
    i_h = tl.program_id(1)
    i_v = tl.program_id(2)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    o_r = tl.arange(0, R)

    slot = tl.load(src_slot_ptr + i_g).to(tl.int64)
    p_s = pool + slot * stride_pool_slot + i_h * V * K + o_v[None, :] * K + o_k[:, None]
    b_s = tl.load(p_s).to(tl.float32)  # [K, BV], the only S0 read

    m_r = o_r // T
    t_r = o_r % T
    in_range = o_r < MAXG * T
    req_r = tl.load(members_ptr + i_g * MAXG + m_r, mask=in_range, other=-1)
    valid = in_range & (req_r >= 0)
    req64 = tl.where(valid, req_r, 0).to(tl.int64)
    row = (req64 * HV + i_h) * T + t_r

    b_w = tl.load(W + row[:, None] * K + o_k[None, :], mask=valid[:, None], other=0.0)
    b_qg = tl.load(Qg + row[:, None] * K + o_k[None, :], mask=valid[:, None], other=0.0)
    b_ub = tl.load(Ub + row[:, None] * V + o_v[None, :], mask=valid[:, None], other=0.0)
    same_req = (m_r[:, None] == m_r[None, :]) & valid[:, None] & valid[None, :]
    b_m = tl.load(M + row[:, None] * T + t_r[None, :], mask=same_req, other=0.0)

    b_u = b_ub - tl.dot(b_w, b_s, input_precision=PREC)
    b_o = tl.dot(b_qg, b_s, input_precision=PREC)
    b_o += tl.dot(b_m, b_u, input_precision=PREC)

    tl.store(U + row[:, None] * V + o_v[None, :], b_u, mask=valid[:, None])
    tl.store(
        O + row[:, None] * V + o_v[None, :],
        b_o.to(O.dtype.element_ty),
        mask=valid[:, None],
    )


@triton.jit
def _grouped_commit_kernel(
    pool,
    src_slot_ptr,  # [num_groups]
    members_ptr,  # [num_groups, MAXG]
    dst_slot_ptr,  # [N], each request's own slot
    U,  # [N, HV, T, V]
    Kd,  # [N, HV, T, K]
    gamma_L,  # [N, HV]
    stride_pool_slot,
    HV: tl.constexpr,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    MAXG: tl.constexpr,
    TP: tl.constexpr,  # T padded to a power of 2 >= 16
    BV: tl.constexpr,
    PREC: tl.constexpr,
):
    i_g = tl.program_id(0)
    i_h = tl.program_id(1)
    i_v = tl.program_id(2)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, TP)
    t_ok = o_t < T
    tile = i_h * V * K + o_v[None, :] * K + o_k[:, None]

    slot = tl.load(src_slot_ptr + i_g).to(tl.int64)
    # Loaded before any store below: a member's dst may be this same slot.
    b_s = tl.load(pool + slot * stride_pool_slot + tile).to(tl.float32)

    for m in tl.static_range(MAXG):
        req = tl.load(members_ptr + i_g * MAXG + m)
        if req >= 0:
            req64 = req.to(tl.int64)
            row = (req64 * HV + i_h) * T + o_t
            b_kd = tl.load(Kd + row[:, None] * K + o_k[None, :], mask=t_ok[:, None], other=0.0)
            b_u = tl.load(U + row[:, None] * V + o_v[None, :], mask=t_ok[:, None], other=0.0)
            b_gl = tl.load(gamma_L + req64 * HV + i_h)
            b_new = b_gl * b_s + tl.dot(tl.trans(b_kd), b_u, input_precision=PREC)
            dst = tl.load(dst_slot_ptr + req64).to(tl.int64)
            tl.store(
                pool + dst * stride_pool_slot + tile,
                b_new.to(pool.dtype.element_ty),
            )


def _rows(maxg: int, draft_len: int) -> int:
    return max(16, triton.next_power_of_2(maxg * draft_len))


def grouped_verify(
    prep: Prepared,
    *,
    pool: torch.Tensor,
    src_slots: torch.Tensor,
    members: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    block_v: int = 32,
    num_warps: int = 4,
    precision: str = "tf32",
):
    """Verify every request in `members`; group i reads S0 from pool[src_slots[i]].

    Returns (O [N, HV, T, V], U [N, HV, T, V] fp32).
    """
    N, HV, T, K = prep.W.shape
    V = prep.Ub.shape[-1]
    maxg = members.shape[1]
    O = torch.empty(N, HV, T, V, device=pool.device, dtype=out_dtype)
    U = torch.empty(N, HV, T, V, device=pool.device, dtype=torch.float32)
    grid = (members.shape[0], HV, triton.cdiv(V, block_v))
    _grouped_verify_kernel[grid](
        pool,
        src_slots,
        members,
        prep.W,
        prep.Qg,
        prep.Ub,
        prep.M,
        O,
        U,
        pool.stride(0),
        HV=HV,
        T=T,
        K=K,
        V=V,
        MAXG=maxg,
        R=_rows(maxg, T),
        BV=block_v,
        PREC=precision,
        num_warps=num_warps,
    )
    return O, U


def grouped_commit(
    U: torch.Tensor,
    Kd: torch.Tensor,
    gamma_L: torch.Tensor,
    *,
    pool: torch.Tensor,
    src_slots: torch.Tensor,
    members: torch.Tensor,
    dst_slots: torch.Tensor,
    block_v: int = 32,
    num_warps: int = 4,
    precision: str = "tf32",
) -> None:
    N, HV, T, K = Kd.shape
    V = U.shape[-1]
    grid = (members.shape[0], HV, triton.cdiv(V, block_v))
    _grouped_commit_kernel[grid](
        pool,
        src_slots,
        members,
        dst_slots,
        U,
        Kd,
        gamma_L,
        pool.stride(0),
        HV=HV,
        T=T,
        K=K,
        V=V,
        MAXG=members.shape[1],
        TP=max(16, triton.next_power_of_2(T)),
        BV=block_v,
        PREC=precision,
        num_warps=num_warps,
    )


def contiguous_groups(num_reqs: int, group_size: int, device) -> torch.Tensor:
    """members[i] = [i*G, ..., i*G+G-1]; requires num_reqs % group_size == 0."""
    assert num_reqs % group_size == 0
    return torch.arange(num_reqs, device=device, dtype=torch.int32).view(-1, group_size)


def sglang_recurrent_verify(raw: RawInputs, *, pool: torch.Tensor, src_slots: torch.Tensor):
    """SGLang's production GDN recurrent verify (no per-draft snapshots), or None
    if sglang is not importable. Returns O [N, T, HV, V]."""
    try:
        from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update,
        )
    except Exception:  # noqa: BLE001
        return None
    N, T, H, K = raw.q.shape
    HV, V = raw.v.shape[2], raw.v.shape[3]
    cu = torch.arange(0, N * T + 1, T, device=raw.q.device, dtype=torch.int32)
    o = fused_sigmoid_gating_delta_rule_update(
        A_log=raw.A_log,
        a=raw.a.reshape(N * T, HV),
        dt_bias=raw.dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=raw.q.reshape(1, N * T, H, K),
        k=raw.k.reshape(1, N * T, H, K),
        v=raw.v.reshape(1, N * T, HV, V),
        b=raw.b.reshape(N * T, HV),
        initial_state_source=pool,
        initial_state_indices=src_slots.to(torch.int32),
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        is_kda=False,
        disable_state_update=True,
    )
    return o.reshape(N, T, HV, V)
