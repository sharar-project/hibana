"""Native MXFP4 routed experts (K9) and fused sigmoid score-space routing (K10) for NemoChonk.

Routed experts (`E=512, K=768, I=4096, topk=10`, non-gated `w1` + `clamped_relu2(16.0)` + `w2`):
- Small `M` (`M <= 64` for decode/verify): native CUDA kernel (`csrc/mxfp4_moe.cu`)
  reading linear checkpoint `[E, N, K//2]` + `[E, N, K//32]` E8M0 tensors directly and dequantizing in registers.
- Large `M` (prefill): SM 12.1 CuTe DSL / FlashInfer grouped FP4 GEMM with fused `clamped_relu2(16.0)` + inline
  MXFP8 quantization and deterministic weighted combine (with Triton `tl.dot_scaled` fallback).

Routing (K10):
- `sigmoid_score_route`: fused `sigmoid(logits) + router_biases` (`score` bias space, lower-id tie-break,
  `routed_scale=3.16`, optional `slots` mask).
- `sigmoid_score_route_budget`: `route_budget` sharing variant preserving top-`keep` per token under expert cap.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hibana.kernels.builds import load_cuda_extension
from hibana.kernels.mxfp8 import quantize_mxfp8

_SRC = Path(__file__).resolve().parent / "csrc" / "mxfp4_moe.cu"
_ROUTE_CANDIDATES = 20
_TILE_ROWS = 32


@functools.cache
def _module():
    return load_cuda_extension("hibana_mxfp4_moe", _SRC)


# ------------------------------------------------------------------ K10: Sigmoid score-space routing + route_budget


@functools.cache
def _has_module(mod: str, attr: str) -> bool:
    try:
        return hasattr(__import__(mod, fromlist=[attr]), attr)
    except Exception:
        return False


def sigmoid_score_route(
    logits: torch.Tensor,
    router_biases: torch.Tensor | None = None,
    *,
    topk: int = 10,
    routed_scale: float = 3.16,
    slots: torch.Tensor | None = None,
    steps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid + score-space bias top-k routing (lower-id tie-break, renormalized * `routed_scale`).

    Returns `(ids int32 [M, topk], weights float32 [M, topk])`. Padded rows (`slots[r // steps] == 0`)
    receive `ids = E` and `weights = 0.0`.
    """
    m, e = logits.shape
    assert logits.stride(-1) == 1
    ids = torch.empty((m, topk), dtype=torch.int32, device=logits.device)
    weights = torch.empty((m, topk), dtype=torch.float32, device=logits.device)
    if m == 0:
        return ids, weights
    # Note: tl.arange requires power of 2 -> pad TOPK_PAD = next_power_of_2(topk)
    _sigmoid_score_route_pow2(logits, router_biases, ids, weights, topk, routed_scale, slots, steps)
    return ids, weights


@triton.jit
def _sigmoid_score_route_p2_kernel(
    Logits, Bias, Slots, Ids, Weights,
    stride_l, E: tl.constexpr, TOPK: tl.constexpr, KP: tl.constexpr, SCALE: tl.constexpr,
    BLOCK_E: tl.constexpr, STEPS: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_SLOTS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_E)
    mask = cols < E
    logits = tl.load(Logits + row * stride_l + cols, mask=mask, other=0.0).to(tl.float32)
    scores = tl.div_rn(1.0, 1.0 + libdevice.exp(-logits))
    if HAS_BIAS:
        bias = tl.load(Bias + cols, mask=mask, other=0.0).to(tl.float32)
        keys = scores + bias
    else:
        keys = scores
    keys = tl.where(mask, keys, float("-inf"))
    keys = tl.where(keys != keys, float("inf"), keys)

    real = True
    if HAS_SLOTS:
        real = tl.load(Slots + row // STEPS) != 0

    work = keys
    chosen_scores = tl.zeros((KP,), dtype=tl.float32)
    chosen_ids = tl.zeros((KP,), dtype=tl.int32)
    k_idx = tl.arange(0, KP)
    total = 0.0
    for k in tl.static_range(TOPK):
        best = tl.max(work, 0)
        pick = tl.min(tl.where(work == best, cols, BLOCK_E), 0)
        hit = cols == pick
        sc = tl.sum(tl.where(hit, scores, 0.0), 0)
        total += sc
        chosen_ids = tl.where(k_idx == k, pick.to(tl.int32), chosen_ids)
        chosen_scores = tl.where(k_idx == k, sc, chosen_scores)
        work = tl.where(hit, float("-inf"), work)

    safe_total = tl.where(total > 0.0, total, 1.0)
    w = tl.where(total > 0.0, tl.div_rn(chosen_scores, safe_total) * SCALE, 0.0)
    chosen_ids = tl.where(real, chosen_ids, E)
    w = tl.where(real, w, 0.0)
    k_mask = k_idx < TOPK
    tl.store(Ids + row * TOPK + k_idx, chosen_ids, mask=k_mask)
    tl.store(Weights + row * TOPK + k_idx, w, mask=k_mask)


def _sigmoid_score_route_pow2(logits, bias, ids, weights, topk, routed_scale, slots, steps):
    m, e = logits.shape
    kp = max(2, triton.next_power_of_2(topk))
    block_e = triton.next_power_of_2(e)
    _sigmoid_score_route_p2_kernel[(m,)](
        logits,
        bias if bias is not None else logits,
        slots if slots is not None else ids,
        ids,
        weights,
        logits.stride(0),
        E=e,
        TOPK=topk,
        KP=kp,
        SCALE=float(routed_scale),
        BLOCK_E=block_e,
        STEPS=steps,
        HAS_BIAS=bias is not None,
        HAS_SLOTS=slots is not None,
        num_warps=4,
    )


@triton.jit
def _or_op(a, b):
    return a | b


@triton.jit
def _route_score_rank_kernel(
    L, Bias, Slots, Cand, S, Bits, Top1Bits, Dense, stride_l,
    E: tl.constexpr, BLOCK: tl.constexpr, KEEP: tl.constexpr,
    C: tl.constexpr, CP: tl.constexpr, STEPS: tl.constexpr,
    HAS_BIAS: tl.constexpr, HAS_SLOTS: tl.constexpr, K: tl.constexpr,
):
    t = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < E
    logits = tl.load(L + t * stride_l + cols, mask=mask, other=0.0).to(tl.float32)
    scores = tl.div_rn(1.0, 1.0 + libdevice.exp(-logits))
    if HAS_BIAS:
        keys = scores + tl.load(Bias + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        keys = scores
    keys = tl.where(mask, keys, float("-inf"))
    keys = tl.where(keys != keys, float("inf"), keys)

    j = tl.arange(0, CP)
    ids = tl.zeros([CP], dtype=tl.int32)
    cand_sc = tl.zeros([CP], dtype=tl.float32)
    w = tl.arange(0, BLOCK // 32)
    bits = tl.zeros([BLOCK // 32], dtype=tl.int32)
    top1_bits = tl.zeros([BLOCK // 32], dtype=tl.int32)
    dense = tl.zeros([BLOCK], dtype=tl.float32)
    work = keys
    for c in tl.static_range(C):
        best = tl.max(work, 0)
        e = tl.min(tl.where(work == best, cols, BLOCK), 0)
        hit = cols == e
        sc = tl.sum(tl.where(hit, scores, 0.0), 0)
        ids = tl.where(j == c, e, ids)
        cand_sc = tl.where(j == c, sc, cand_sc)
        if c < K:
            dense = tl.where(hit, sc, dense)
        if c == 0:
            top1_bits = tl.where(w == e // 32, top1_bits | (1 << (e % 32)), top1_bits)
        if c < KEEP:
            bits = tl.where(w == e // 32, bits | (1 << (e % 32)), bits)
        work = tl.where(hit, float("-inf"), work)

    tl.store(Cand + t * CP + j, ids)
    tl.store(S + t * CP + j, cand_sc)
    real = True
    if HAS_SLOTS:
        real = tl.load(Slots + t // STEPS) != 0
        bits = tl.where(real, bits, 0)
        top1_bits = tl.where(real, top1_bits, 0)
    tl.store(Bits + t * (BLOCK // 32) + w, bits)
    tl.store(Top1Bits + t * (BLOCK // 32) + w, top1_bits)
    tl.store(Dense + t * BLOCK + cols, tl.where(real, dense, 0.0))


@triton.jit
def _budget_score_sum_kernel(Dense, Score, R, BLOCK: tl.constexpr, EB: tl.constexpr, RB: tl.constexpr):
    ex = tl.program_id(0) * EB + tl.arange(0, EB)
    rr = tl.arange(0, RB)
    acc = tl.zeros([EB], dtype=tl.float32)
    for r0 in range(0, R, RB):
        tile = tl.load(Dense + (r0 + rr)[:, None] * BLOCK + ex[None, :], mask=(r0 + rr)[:, None] < R, other=0.0)
        for i in tl.static_range(RB):
            acc += tl.sum(tl.where(rr[:, None] == i, tile, 0.0), 0)
    tl.store(Score + ex, acc)


@triton.jit
def _budget_select_set_kernel(
    Score, Bits, Top1Bits, Slots, Set, R, Budget, PerRequest, MinCap,
    E: tl.constexpr, BLOCK: tl.constexpr, NW: tl.constexpr, RB: tl.constexpr,
    STEPS: tl.constexpr, HAS_SLOTS: tl.constexpr, STRICT: tl.constexpr,
):
    g = tl.program_id(0)
    if PerRequest > 0:
        reqs = R // STEPS
        if HAS_SLOTS:
            reqs = 0
            for q0 in range(0, R // STEPS, RB):
                q = q0 + tl.arange(0, RB)
                reqs += tl.sum((tl.load(Slots + q, mask=q < R // STEPS, other=0) != 0).to(tl.int32), 0)
        Budget = tl.minimum(Budget, tl.maximum(MinCap, PerRequest * reqs))
    w = tl.arange(0, NW)
    rr = tl.arange(0, RB)
    core = tl.zeros([NW], dtype=tl.int32)
    top1 = tl.zeros([NW], dtype=tl.int32)
    for r0 in range(0, R, RB):
        b = tl.load(Bits + (r0 + rr)[:, None] * NW + w[None, :], mask=(r0 + rr)[:, None] < R, other=0)
        core = core | tl.reduce(b, 0, _or_op)
        if STRICT:
            b1 = tl.load(Top1Bits + (r0 + rr)[:, None] * NW + w[None, :], mask=(r0 + rr)[:, None] < R, other=0)
            top1 = top1 | tl.reduce(b1, 0, _or_op)
    cols = tl.arange(0, BLOCK)
    incore = (((tl.gather(core, cols // 32, 0) >> (cols % 32)) & 1) != 0) & (cols < E)
    s = tl.load(Score + cols, mask=cols < E, other=0.0)
    f = g * 32 + tl.arange(0, 32)
    sf = tl.load(Score + f, mask=f < E, other=0.0)
    inf = (((tl.gather(core, f // 32, 0) >> (f % 32)) & 1) != 0) & (f < E)

    n_core = tl.sum(incore.to(tl.int32), 0)
    forced = inf
    elig = (~incore) & (s > 0.0) & (cols < E)
    elig_f = (~inf) & (sf > 0.0) & (f < E)
    need = Budget - n_core
    if STRICT:
        intop1 = (((tl.gather(top1, cols // 32, 0) >> (cols % 32)) & 1) != 0) & (cols < E)
        intop1_f = (((tl.gather(top1, f // 32, 0) >> (f % 32)) & 1) != 0) & (f < E)
        n_top1 = tl.sum(intop1.to(tl.int32), 0)
        if n_core > Budget:
            if n_top1 <= Budget:
                forced = intop1_f
                elig = incore & (~intop1)
                elig_f = inf & (~intop1_f)
                need = Budget - n_top1
            else:
                forced = tl.zeros([32], dtype=tl.int1)
                elig = intop1
                elig_f = intop1_f
                need = Budget

    key = tl.where(elig, s, -1.0)
    kf = tl.where(elig_f, sf, -1.0)
    ahead = (key[None, :] > kf[:, None]) | ((key[None, :] == kf[:, None]) & (cols[None, :] < f[:, None]))
    rank = tl.sum(ahead.to(tl.int32), 1)
    sel = forced | (elig_f & (rank < need))
    tl.store(Set + g, tl.sum(tl.where(sel, 1 << (f % 32), 0), 0))


@triton.jit
def _route_score_pick_kernel(
    Logits, Bias, Slots, Cand, S, Set, Ids, W, R, stride_l, SCALE: tl.constexpr,
    E: tl.constexpr, BLOCK: tl.constexpr, K: tl.constexpr, C: tl.constexpr, CP: tl.constexpr, NW: tl.constexpr,
    RB: tl.constexpr, STEPS: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_SLOTS: tl.constexpr,
    KP: tl.constexpr, NONE: tl.constexpr, REPEAT: tl.constexpr, STRICT: tl.constexpr,
):
    rr = tl.arange(0, RB)
    core = tl.load(Set + tl.arange(0, NW))
    rows = tl.program_id(0) * RB + rr
    live = rows < R
    j = tl.arange(0, CP)[None, :]
    cand = tl.load(Cand + rows[:, None] * CP + j, mask=live[:, None], other=0)
    sc = tl.load(S + rows[:, None] * CP + j, mask=live[:, None], other=1.0)
    word = tl.reshape(tl.gather(core, tl.reshape(cand // 32, [RB * CP]), 0), [RB, CP])
    pull = (j < C) & (((word >> (cand % 32)) & 1) != 0)
    real = tl.full([RB], 1, tl.int1)
    if HAS_SLOTS:
        real = tl.load(Slots + rows // STEPS, mask=live, other=0) != 0
    a = pull.to(tl.int32)
    slot = tl.cumsum(a, 1) - 1
    chosen = pull & (slot < K) & real[:, None]
    used = tl.where(real, tl.minimum(tl.sum(a, 1), K), 0)
    total = tl.sum(tl.where(chosen, sc, 0.0), 1)
    safe_total = tl.where(total > 0.0, total, 1.0)
    norm_w = tl.where(total[:, None] > 0.0, tl.div_rn(sc, safe_total[:, None]) * SCALE, 0.0)
    smask = live[:, None] & chosen
    tl.store(Ids + rows[:, None] * K + slot, cand, mask=smask)
    tl.store(W + rows[:, None] * K + slot, norm_w, mask=smask)

    if STRICT:
        need_fb = live & real & (used == 0)
        if tl.sum(need_fb.to(tl.int32), 0) > 0:
            cols = tl.arange(0, BLOCK)
            in_set = (((tl.gather(core, cols // 32, 0) >> (cols % 32)) & 1) != 0) & (cols < E)
            lg = tl.load(
                Logits + rows[:, None] * stride_l + cols[None, :],
                mask=need_fb[:, None] & (cols[None, :] < E),
                other=0.0,
            ).to(tl.float32)
            row_sc = tl.div_rn(1.0, 1.0 + libdevice.exp(-lg))
            if HAS_BIAS:
                b = tl.load(Bias + cols, mask=cols < E, other=0.0).to(tl.float32)
                row_keys = row_sc + b[None, :]
            else:
                row_keys = row_sc
            row_keys = tl.where(row_keys != row_keys, float("inf"), row_keys)
            masked_keys = tl.where(in_set[None, :], row_keys, float("-inf"))
            best_v = tl.max(masked_keys, 1)
            fb_id = tl.min(tl.where(masked_keys == best_v[:, None], cols[None, :], E), 1)
            fb_mask = need_fb & (fb_id < E)
            tl.store(Ids + rows * K, fb_id, mask=fb_mask)
            tl.store(W + rows * K, tl.full([RB], SCALE, dtype=tl.float32), mask=fb_mask)
            used = tl.where(fb_mask, 1, used)

    q = tl.arange(0, KP)[None, :]
    hole = live[:, None] & (q >= used[:, None]) & (q < K)
    if REPEAT:
        first = tl.where(real, tl.load(Cand + rows * CP, mask=live, other=0), tl.load(Cand))
        e = tl.arange(0, NW * 32)
        in_set = ((tl.gather(core, e // 32, 0) >> (e % 32)) & 1) != 0
        rank = tl.cumsum(in_set.to(tl.int32), 0) - 1
        m = tl.arange(0, 2 * KP)
        pick = in_set[None, :] & (rank[None, :] == m[:, None])
        members = tl.sum(tl.where(pick, e[None, :], 0), 1)
        found = tl.sum(pick.to(tl.int32), 1) > 0
        named = tl.where(chosen, cand, -1)
        dup = tl.sum((named[:, None, :] == members[None, :, None]).to(tl.int32), 2) > 0
        spare = found[None, :] & ~dup
        nth = tl.cumsum(spare.to(tl.int32), 1) - 1
        h = q - used[:, None]
        take = spare[:, None, :] & (nth[:, None, :] == h[:, :, None])
        distinct = tl.sum(tl.where(take, members[None, None, :], 0), 2)
        fill_id = tl.where(tl.sum(take.to(tl.int32), 2) > 0, distinct, first[:, None])
    else:
        fill_id = tl.full([RB, KP], NONE, tl.int32)
    tl.store(Ids + rows[:, None] * K + q, fill_id, mask=hole)
    tl.store(W + rows[:, None] * K + q, tl.zeros([RB, KP], dtype=tl.float32), mask=hole)


_BUDGET_WS_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_BUDGET_WS_RETIRED: list[tuple[torch.Tensor, torch.Tensor]] = []


def _budget_scratch(dev: torch.device, r: int, cp: int, nw: int, block: int):
    i32_need = r * cp + 2 * r * nw + nw
    f32_need = r * cp + r * block + block
    dev_idx = dev.index
    cached = _BUDGET_WS_CACHE.get(dev_idx)
    if cached is not None and cached[0].numel() >= i32_need and cached[1].numel() >= f32_need:
        i32_buf, f32_buf = cached
    elif torch.cuda.is_current_stream_capturing():
        i32_buf = torch.empty((i32_need,), dtype=torch.int32, device=dev)
        f32_buf = torch.empty((f32_need,), dtype=torch.float32, device=dev)
    else:
        if cached is not None:
            _BUDGET_WS_RETIRED.append(cached)  # a captured graph may still reference the old scratch
        i32_cap = max(i32_need, 128 * (cp + 2 * 32) + 32)
        f32_cap = max(f32_need, 128 * (cp + 1024) + 1024)
        i32_buf = torch.empty((i32_cap,), dtype=torch.int32, device=dev)
        f32_buf = torch.empty((f32_cap,), dtype=torch.float32, device=dev)
        _BUDGET_WS_CACHE[dev_idx] = (i32_buf, f32_buf)

    cand = i32_buf[: r * cp].view(r, cp)
    off_i = r * cp
    bits = i32_buf[off_i : off_i + r * nw].view(r, nw)
    off_i += r * nw
    top1_bits = i32_buf[off_i : off_i + r * nw].view(r, nw)
    off_i += r * nw
    chosen = i32_buf[off_i : off_i + nw]

    sc = f32_buf[: r * cp].view(r, cp)
    off_f = r * cp
    dense = f32_buf[off_f : off_f + r * block].view(r, block)
    off_f += r * block
    score = f32_buf[off_f : off_f + block]
    return cand, sc, bits, top1_bits, dense, score, chosen


def sigmoid_score_route_budget(
    logits: torch.Tensor,
    router_biases: torch.Tensor | None,
    k: int,
    keep: int,
    budget: int,
    *,
    routed_scale: float = 3.16,
    slots: torch.Tensor | None = None,
    steps: int = 1,
    repeat: bool = False,
    per_request: int = 0,
    min_cap: int = 0,
    strict: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Budgeted expert sharing for sigmoid + score-space bias routing (`routed_scale=3.16`)."""
    r, e = logits.shape
    dev = logits.device
    ids = torch.empty((r, k), dtype=torch.int32, device=dev)
    w = torch.empty((r, k), dtype=torch.float32, device=dev)
    if r == 0:
        return ids, w

    if (
        logits.is_cuda
        and logits.stride(-1) == 1
        and logits.dtype in (torch.float32, torch.bfloat16)
        and r <= 128
        and e <= 1024
        and k <= min(_ROUTE_CANDIDATES, e)
        and keep >= 0
        and (
            router_biases is None
            or (
                router_biases.is_cuda
                and router_biases.is_contiguous()
                and router_biases.dtype in (torch.float32, torch.bfloat16)
            )
        )
        and (slots is None or (slots.is_cuda and slots.is_contiguous() and slots.dtype == torch.int32))
    ):
        _module().sigmoid_score_route_budget_cuda(
            logits, router_biases, slots, ids, w,
            k, keep, budget, float(routed_scale), steps, repeat, per_request, min_cap, strict,
        )
        return ids, w

    block = triton.next_power_of_2(e)
    cp = triton.next_power_of_2(_ROUTE_CANDIDATES)
    nw = block // 32
    cand, sc, bits, top1_bits, dense, score, chosen = _budget_scratch(dev, r, cp, nw, block)
    sl = cand if slots is None else slots
    bias_arg = router_biases if router_biases is not None else logits
    common = dict(C=_ROUTE_CANDIDATES, CP=cp, STEPS=steps, HAS_SLOTS=slots is not None)
    _route_score_rank_kernel[(r,)](
        logits, bias_arg, sl, cand, sc, bits, top1_bits, dense,
        logits.stride(0), E=e, BLOCK=block, KEEP=keep, HAS_BIAS=router_biases is not None,
        K=k, num_warps=4, **common,
    )
    _budget_score_sum_kernel[(block // 32,)](dense, score, r, BLOCK=block, EB=32, RB=16, num_warps=1)
    rb = min(64, max(16, triton.next_power_of_2(r)))
    _budget_select_set_kernel[(nw,)](
        score, bits, top1_bits, sl, chosen, r, budget, per_request, min_cap,
        E=e, BLOCK=block, NW=nw, RB=rb, STEPS=steps, HAS_SLOTS=slots is not None, STRICT=strict, num_warps=4,
    )
    _route_score_pick_kernel[(triton.cdiv(r, rb),)](
        logits, bias_arg, sl, cand, sc, chosen, ids, w, r, logits.stride(0), SCALE=float(routed_scale),
        E=e, BLOCK=block, K=k, NW=nw, RB=rb, KP=max(2, triton.next_power_of_2(k)),
        NONE=e, HAS_BIAS=router_biases is not None, REPEAT=repeat, STRICT=strict, num_warps=4, **common,
    )
    return ids, w


# ------------------------------------------------------------------ K9: Grouped MXFP4 Prefill (tl.dot_scaled)


class _MoePlan(NamedTuple):
    starts: torch.Tensor
    token: torch.Tensor
    where: torch.Tensor
    tiles: torch.Tensor


@triton.jit
def _repeated_slot(Ids, at, ids, pairs, TOPK: tl.constexpr):
    repeat = at < 0
    for i in tl.static_range(1, TOPK):
        earlier = tl.load(Ids + at - i, ((at % TOPK) >= i) & (at < pairs), other=-1).to(tl.int32)
        repeat = repeat | (earlier == ids)
    return repeat


@triton.jit(do_not_specialize=["pairs"])
def _place_pairs_kernel(
    Ids, Starts, Blocks, Token, Where, pairs,
    E: tl.constexpr, TOPK: tl.constexpr, BM: tl.constexpr,
    CHUNK: tl.constexpr, REPEATS: tl.constexpr,
):
    expert = tl.program_id(0)
    lanes = tl.arange(0, CHUNK)
    counts = tl.zeros((E,), tl.int32)
    for start in range(0, pairs, CHUNK):
        at = start + lanes
        ids = tl.load(Ids + at, at < pairs, other=-1).to(tl.int32)
        live = (at < pairs) & (ids >= 0) & (ids < E)
        if REPEATS:
            live = live & ~_repeated_slot(Ids, at, ids, pairs, TOPK)
        counts += tl.histogram(tl.where(live, ids, 0), E, mask=live)
    experts = tl.arange(0, E)
    first = tl.sum(tl.where(experts < expert, counts, 0), 0)
    placed = first
    for start in range(0, pairs, CHUNK):
        at = start + lanes
        ids = tl.load(Ids + at, at < pairs, other=-1).to(tl.int32)
        mine = (ids == expert) & (at < pairs)
        if REPEATS:
            mine = mine & ~_repeated_slot(Ids, at, ids, pairs, TOPK)
        dest = placed + tl.cumsum(mine.to(tl.int32), 0) - 1
        tl.store(Token + dest, at // TOPK, mine)
        tl.store(Where + at, dest.to(tl.int64), mine)
        placed += tl.sum(mine.to(tl.int32), 0)
    if expert == 0:
        ends = tl.cumsum(counts, 0)
        tl.store(Starts + experts + 1, ends)
        tl.store(Starts + experts, 0, experts == 0)
        blocks = (counts + BM - 1) // BM
        tl.store(Blocks + experts, tl.cumsum(blocks, 0))


@triton.jit
def _build_tiles_kernel(Starts, Blocks, Tiles, num_tiles, E: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr):
    tile = tl.program_id(0) * BT + tl.arange(0, BT)
    tmask = tile < num_tiles
    # Binary search / chunked scan over E experts (64 at a time -> 8 iterations for E=512, zero register spills)
    owner = tl.zeros((BT,), dtype=tl.int32)
    for e0 in tl.static_range(0, E, 64):
        es = e0 + tl.arange(0, 64)
        last = tl.load(Blocks + es, mask=es < E, other=2147483647)
        owner += tl.sum((last[None, :] <= tile[:, None]).to(tl.int32), 1)
    valid = tmask & (owner < E)
    safe_owner = tl.minimum(owner, E - 1)
    prev_blocks = tl.load(Blocks + safe_owner - 1, mask=valid & (safe_owner > 0), other=0)
    start_row = tl.load(Starts + safe_owner, mask=valid, other=0)
    row = start_row + (tile - prev_blocks) * BM
    tl.store(Tiles + tile * 2, tl.where(valid, owner, -1), mask=tmask)
    tl.store(Tiles + tile * 2 + 1, row, mask=tmask)


def _place_pairs(ids: torch.Tensor, experts: int, repeats: bool = False) -> _MoePlan:
    t, topk = ids.shape
    pairs = t * topk
    tiles = triton.cdiv(pairs, _TILE_ROWS) + experts
    starts = torch.empty(experts + 1, dtype=torch.int32, device=ids.device)
    blocks = torch.empty(experts, dtype=torch.int32, device=ids.device)
    token = torch.empty(pairs, dtype=torch.int32, device=ids.device)
    where = torch.full((pairs,), -1, dtype=torch.int64, device=ids.device)
    table = torch.empty((tiles, 2), dtype=torch.int32, device=ids.device)
    _place_pairs_kernel[(experts,)](
        ids, starts, blocks, token, where, pairs,
        E=experts, TOPK=topk, BM=_TILE_ROWS, CHUNK=2048,
        REPEATS=repeats, num_warps=8,
    )
    _build_tiles_kernel[(triton.cdiv(tiles, 64),)](
        starts, blocks, table, tiles, E=experts, BM=_TILE_ROWS, BT=64, num_warps=4,
    )
    return _MoePlan(starts, token, where, table)


@triton.jit
def _grouped_mxfp4_up_kernel(
    A, AS, W, WS, Tiles, Starts, Token, HQ, HS,
    N: tl.constexpr, K: tl.constexpr,
    CLAMP_SCALE: tl.constexpr, INV_CLAMP_SCALE: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SCALES_SWIZZLED: tl.constexpr = False,
):
    tile = tl.program_id(0)
    column = tl.program_id(1)
    expert = tl.load(Tiles + tile * 2)
    if expert < 0:
        return
    first = tl.load(Tiles + tile * 2 + 1)
    rows = first + tl.arange(0, BM)
    valid = rows < tl.load(Starts + expert + 1)
    source = tl.load(Token + rows, valid, other=0).to(tl.int64)

    out = column * BN + tl.arange(0, BN)
    cols = expert.to(tl.int64) * N + out
    nmask = out < N
    acc = tl.zeros((BM, BN), tl.float32)

    for k in range(tl.cdiv(K, BK)):
        ks = k * BK + tl.arange(0, BK)
        packed = k * (BK // 2) + tl.arange(0, BK // 2)
        groups = k * (BK // 32) + tl.arange(0, BK // 32)
        km = ks < K
        pm = packed < (K // 2)
        gm = groups < (K // 32)
        a = tl.load(A + source[:, None] * K + ks[None, :], valid[:, None] & km[None, :], other=0.0)
        a_s = tl.load(AS + source[:, None] * (K // 32) + groups[None, :], valid[:, None] & gm[None, :], other=127)
        w = tl.load(W + cols[None, :] * (K // 2) + packed[:, None], nmask[None, :] & pm[:, None], other=0)
        if SCALES_SWIZZLED:
            g_tot = K // 32
            tile_idx = (expert.to(tl.int64) * (N // 128) + (out[:, None] // 128)) * (g_tot // 4) + (groups[None, :] // 4)
            ws_off = tile_idx * 512 + (out[:, None] & 31) * 16 + ((out[:, None] >> 5) & 3) * 4 + (groups[None, :] & 3)
            w_s = tl.load(WS + ws_off, nmask[:, None] & gm[None, :], other=127)
        else:
            w_s = tl.load(WS + cols[:, None] * (K // 32) + groups[None, :], nmask[:, None] & gm[None, :], other=127)
        acc = tl.dot_scaled(a, a_s, "e4m3", w, w_s, "e2m1", acc)

    # Fused clamped_relu2(16.0) + inline MXFP8 quantize (BN=64 or 128 -> BN//32 groups of 32 along N)
    clamped = (CLAMP_SCALE * libdevice.tanh(acc * INV_CLAMP_SCALE)).to(tl.bfloat16).to(tl.float32)
    r = tl.maximum(0.0, clamped)
    act = (r * r).to(tl.bfloat16).to(tl.float32)

    act_g = tl.reshape(act, (BM, BN // 32, 32))
    raw = tl.max(tl.abs(act_g), 2) * (1.0 / 448.0)
    bits = raw.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e8m0 = tl.where(raw == 0.0, 0, tl.minimum(exp + round_up.to(tl.int32), 254))
    inv = tl.where(e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True))
    hq = tl.minimum(tl.maximum(act_g * inv[:, :, None], -448.0), 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    hq = tl.reshape(hq, (BM, BN))

    tl.store(HQ + rows[:, None].to(tl.int64) * N + out[None, :], hq, valid[:, None] & nmask[None, :])
    g_out = column * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(HS + rows[:, None].to(tl.int64) * (N // 32) + g_out[None, :], e8m0.to(tl.uint8),
             valid[:, None] & (g_out[None, :] < (N // 32)))


@triton.jit
def _grouped_mxfp4_down_kernel(
    A, AS, W, WS, Tiles, Starts, Y,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SCALES_SWIZZLED: tl.constexpr = False,
):
    column = tl.program_id(0)
    tile = tl.program_id(1)
    expert = tl.load(Tiles + tile * 2)
    if expert < 0:
        return
    first = tl.load(Tiles + tile * 2 + 1)
    rows = first + tl.arange(0, BM)
    valid = rows < tl.load(Starts + expert + 1)

    out = column * BN + tl.arange(0, BN)
    cols = expert.to(tl.int64) * N + out
    nmask = out < N
    acc = tl.zeros((BM, BN), tl.float32)

    for k in range(tl.cdiv(K, BK)):
        ks = k * BK + tl.arange(0, BK)
        packed = k * (BK // 2) + tl.arange(0, BK // 2)
        groups = k * (BK // 32) + tl.arange(0, BK // 32)
        km = ks < K
        pm = packed < (K // 2)
        gm = groups < (K // 32)
        a = tl.load(A + rows[:, None].to(tl.int64) * K + ks[None, :], valid[:, None] & km[None, :], other=0.0)
        a_s = tl.load(AS + rows[:, None].to(tl.int64) * (K // 32) + groups[None, :], valid[:, None] & gm[None, :], other=127)
        w = tl.load(W + cols[None, :] * (K // 2) + packed[:, None], nmask[None, :] & pm[:, None], other=0)
        if SCALES_SWIZZLED:
            g_tot = K // 32
            tile_idx = (expert.to(tl.int64) * (N // 128) + (out[:, None] // 128)) * (g_tot // 4) + (groups[None, :] // 4)
            ws_off = tile_idx * 512 + (out[:, None] & 31) * 16 + ((out[:, None] >> 5) & 3) * 4 + (groups[None, :] & 3)
            w_s = tl.load(WS + ws_off, nmask[:, None] & gm[None, :], other=127)
        else:
            w_s = tl.load(WS + cols[:, None] * (K // 32) + groups[None, :], nmask[:, None] & gm[None, :], other=127)
        acc = tl.dot_scaled(a, a_s, "e4m3", w, w_s, "e2m1", acc)

    tl.store(Y + rows[:, None].to(tl.int64) * N + out[None, :], acc.to(tl.bfloat16), valid[:, None] & nmask[None, :])


@triton.jit
def _combine_sorted_kernel(
    Y_sorted, Where, Weights, Out,
    M, K: tl.constexpr, TOPK: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = (row < M) & (cols < K)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        dst = tl.load(Where + row * TOPK + k, mask=row < M, other=-1)
        if dst >= 0:
            wt = tl.load(Weights + row * TOPK + k)
            yk = tl.load(Y_sorted + dst.to(tl.int64) * K + cols, mask=mask, other=0.0).to(tl.float32)
            acc = tl.fma(wt, yk, acc)
    tl.store(Out + row * K + cols, acc.to(tl.bfloat16), mask=mask)


def swizzle_scales_inplace(s: torch.Tensor) -> torch.Tensor:
    """Swizzle `[E, N, G]` uint8 E8M0 block scales to SM120 128x4 layout in-place (<= 2 MB transient)."""
    if s.numel() == 0:
        return s
    if s.is_contiguous():
        _module().swizzle_sfb_128x4_inplace_cuda(s)
        return s
    swz = _module().swizzle_sfb_128x4_cuda(s.contiguous())
    s.copy_(swz)
    return s


def mxfp4_moe(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    *,
    clamp_scale: float = 16.0,
    max_experts: int | None = None,
    repeats: bool = False,
    scales_swizzled: bool = False,
    allow_sm121: bool = True,
) -> torch.Tensor:
    """Non-gated MXFP4 routed experts (`w1 -> clamped_relu2(16.0) -> w2`) with deterministic weighted combine.

    - `x`: `[M, K]` BF16
    - `ids`: `[M, topk]` int32 (`< 0` or `>= E` skipped)
    - `weights`: `[M, topk]` FP32
    - `w1`: `[E, I, K // 2]` uint8, `s1`: `[E, I, K // 32]` uint8 E8M0
    - `w2`: `[E, K, I // 2]` uint8, `s2`: `[E, K, I // 32]` uint8 E8M0
    Returns `[M, K]` BF16.
    """
    m, k = x.shape
    e, inter, _ = w1.shape
    topk = ids.shape[1]
    if m == 0:
        return torch.empty((0, k), dtype=x.dtype, device=x.device)

    ids_i32 = ids.to(torch.int32).contiguous() if ids.dtype != torch.int32 or not ids.is_contiguous() else ids
    wts_f32 = weights.float().contiguous() if weights.dtype != torch.float32 or not weights.is_contiguous() else weights

    # Small-M native CUDA path (decode/verify): SM121 W4A8 Tensor Core MMA (or scalar fallback).
    if m <= 64 and m * topk <= 1024 and e <= 1024:
        mx = max_experts if max_experts is not None else min(e, m * topk)
        return _module().mxfp4_moe_small(
            x.contiguous(), ids_i32, wts_f32, w1, s1, w2, s2, float(clamp_scale), mx, scales_swizzled
        )

    # Large-M prefill fast path via FlashInfer SM120/SM121 grouped MXFP8xMXFP4 Tensor Core GEMM
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and not repeats
        and e > 1
        and k % 128 == 0
        and inter % 128 == 0
        and _has_module("flashinfer.gemm", "group_gemm_mxfp4_nt_groupwise")
    ):
        from flashinfer.gemm import group_gemm_mxfp4_nt_groupwise

        mod = _module()
        m_indptr, sf_offsets, tok_idx, row_exp, row_loc, where, p_pad, sf_rows = mod.mxfp4_plan_padded4(ids_i32, e)
        if p_pad == 0:
            return torch.zeros((m, k), dtype=x.dtype, device=x.device)
        tn_up = 64 if m < 512 else 128
        tn_dn = 32 if m <= 2048 else 64
        aq, a_sf = mod.grouped_quant_mxfp8_cuda(
            x.contiguous(), tok_idx, row_exp, row_loc, sf_offsets, sf_rows, False, float(clamp_scale), m_indptr,
        )
        s1_sw = s1.contiguous() if scales_swizzled else mod.swizzle_sfb_128x4_cuda(s1.contiguous())
        use_fused_up = False
        if allow_sm121 and _has_module("hibana.kernels.cute.mxfp4_moe_sm121", "grouped_mxfp4_up_fused_quant_sm121"):
            from hibana.kernels.cute.mxfp4_moe_sm121 import (
                grouped_mxfp4_up_fused_quant_sm121,
                is_compiled as _cute_up_is_compiled,
                is_supported as _cute_up_is_supported,
                select_tile_config as _cute_up_tile_cfg,
            )
            if _cute_up_is_supported(x.device, e, inter, k):
                tm_cu, tn_cu, ab_cu = _cute_up_tile_cfg(m)
                if not torch.cuda.is_current_stream_capturing() or _cute_up_is_compiled(
                    x.device, e, inter, k, tm_cu, tn_cu, ab_cu
                ):
                    hq, h_sf = grouped_mxfp4_up_fused_quant_sm121(
                        aq, w1, a_sf, s1_sw, m_indptr, sf_offsets, float(clamp_scale),
                        tile_m=tm_cu, tile_n=tn_cu, ab_stage=ab_cu,
                    )
                    use_fused_up = True
        if not use_fused_up:
            h = group_gemm_mxfp4_nt_groupwise(
                aq, w1, a_sf, s1_sw, m_indptr,
                tile_m=128, tile_n=tn_up, tile_k=128, swap_ab=True, out_dtype=torch.bfloat16,
            )
            hq, h_sf = mod.grouped_quant_mxfp8_cuda(
                h, tok_idx, row_exp, row_loc, sf_offsets, sf_rows, True, float(clamp_scale), m_indptr,
            )
        s2_sw = s2.contiguous() if scales_swizzled else mod.swizzle_sfb_128x4_cuda(s2.contiguous())
        y_sorted = group_gemm_mxfp4_nt_groupwise(
            hq, w2, h_sf, s2_sw, m_indptr,
            tile_m=128, tile_n=tn_dn, tile_k=128, swap_ab=True, out_dtype=torch.bfloat16,
        )
        return mod.mxfp4_combine_sorted_cuda(y_sorted, where.view(m, topk), wts_f32, k)

    # Large-M prefill: grouped Triton tl.dot_scaled (MXFP8 activations x MXFP4 weights)
    if k < 128 or inter < 128:
        # Fallback for tiny unit-test dimensions below tl.dot_scaled minimums
        return _module().mxfp4_moe_small(
            x.contiguous(), ids_i32, wts_f32, w1, s1, w2, s2, float(clamp_scale), min(e, m * topk), scales_swizzled
        )

    x_q, x_s = quantize_mxfp8(x.contiguous(), swizzled=False)
    plan = _place_pairs(ids_i32, e, repeats=repeats)
    pairs = plan.token.shape[0]
    hq = torch.empty((pairs, inter), dtype=torch.float8_e4m3fn, device=x.device)
    hs = torch.empty((pairs, inter // 32), dtype=torch.uint8, device=x.device)
    y_sorted = torch.empty((pairs, k), dtype=torch.bfloat16, device=x.device)

    bn_up = 128 if inter % 128 == 0 else 64
    bk_up = min(256, max(128, triton.next_power_of_2(k)))
    _grouped_mxfp4_up_kernel[(plan.tiles.shape[0], triton.cdiv(inter, bn_up))](
        x_q, x_s, w1, s1, plan.tiles, plan.starts, plan.token, hq, hs,
        N=inter, K=k, CLAMP_SCALE=float(clamp_scale), INV_CLAMP_SCALE=1.0 / float(clamp_scale),
        BM=_TILE_ROWS, BN=bn_up, BK=bk_up, SCALES_SWIZZLED=scales_swizzled, num_warps=4, num_stages=2,
    )

    bn_dn = 128 if k % 128 == 0 else 64
    bk_dn = min(256, max(128, triton.next_power_of_2(inter)))
    _grouped_mxfp4_down_kernel[(triton.cdiv(k, bn_dn), plan.tiles.shape[0])](
        hq, hs, w2, s2, plan.tiles, plan.starts, y_sorted,
        N=k, K=inter, BM=_TILE_ROWS, BN=bn_dn, BK=bk_dn, SCALES_SWIZZLED=scales_swizzled, num_warps=4, num_stages=2,
    )

    out = torch.empty((m, k), dtype=x.dtype, device=x.device)
    blk = min(1024, triton.next_power_of_2(k))
    _combine_sorted_kernel[(m, triton.cdiv(k, blk))](
        y_sorted, plan.where, wts_f32, out, m, K=k, TOPK=topk, BLOCK=blk, num_warps=4,
    )
    return out
