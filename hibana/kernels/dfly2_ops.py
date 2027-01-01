"""Python wrappers for native GB10 (SM 12.0/12.1) DFly2 CUDA kernels (`csrc/dfly2_ops.cu`)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from hibana.kernels import w3
from hibana.kernels.builds import load_cuda_extension

_SRC = Path(__file__).resolve().parent / "csrc" / "dfly2_ops.cu"
_TOPK_WORKSPACE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


@functools.cache
def _module():
    return load_cuda_extension("hibana_dfly2_ops", _SRC)


def _contig_bf16(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.bfloat16:
        t = t.to(torch.bfloat16)
    return t.contiguous() if (t.stride(-1) != 1 or (t.data_ptr() & 15) != 0 or (t.stride(-2) & 7) != 0) else t


def _as_contig(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return t if (t.dtype == dtype and t.is_contiguous()) else t.to(dtype).contiguous()


def _resolve_lm_head(lm_head) -> tuple[torch.Tensor, torch.Tensor | None]:
    w = lm_head.weight
    scale = getattr(lm_head, "weight_scale", getattr(lm_head, "scale", None))
    if scale is not None and scale.dtype == torch.uint8 and scale.ndim == 2 and scale.shape == (w.shape[0], w.shape[1] // 32):
        return w, scale.contiguous()
    return w, None


def can_indexed_kxk(x: torch.Tensor, lm_head) -> bool:
    if not x.is_cuda:
        return False
    w = getattr(lm_head, "weight", None)
    if w is None or not w.is_cuda or w.ndim != 2 or w.stride(1) != 1:
        return False
    d = x.shape[-1]
    if w.shape[1] != d or d % 64 != 0:
        return False
    if w.dtype == torch.bfloat16:
        return (w.data_ptr() & 15) == 0 and (w.stride(0) & 7) == 0
    if w.dtype == torch.float8_e4m3fn:
        scale = getattr(lm_head, "weight_scale", getattr(lm_head, "scale", None))
        return (
            scale is not None and scale.dtype == torch.uint8 and scale.ndim == 2
            and scale.shape == (w.shape[0], d // 32)
            and (w.data_ptr() & 15) == 0 and (w.stride(0) & 15) == 0
        )
    return False


def indexed_kxk_step1(x: torch.Tensor, cand: torch.Tensor, lm_head) -> torch.Tensor:
    w, ws = _resolve_lm_head(lm_head)
    return _module().indexed_kxk_step1(_contig_bf16(x), cand.contiguous(), w, ws)


def indexed_kxk_batched(x: torch.Tensor, cand: torch.Tensor, lm_head) -> torch.Tensor:
    w, ws = _resolve_lm_head(lm_head)
    return _module().indexed_kxk_batched(_as_contig(x, torch.bfloat16), cand.contiguous(), w, ws)


def _check_inplace_bf16(t: torch.Tensor, name: str) -> torch.Tensor:
    if t.dtype != torch.bfloat16 or t.stride(-1) != 1 or (t.data_ptr() & 15) != 0 or (t.stride(-2) & 7) != 0:
        raise ValueError(f"{name} must be 16-byte aligned BF16 with contiguous last dim for in-place update")
    return t


def residual_add_rmsnorm(
    x: torch.Tensor | None, residual: torch.Tensor, weight: torch.Tensor,
    eps: float = 1e-5, *, quant: bool = False, swizzle: bool = False,
):
    r_in = _check_inplace_bf16(residual, "residual") if x is not None else _contig_bf16(residual)
    res = _module().residual_add_rmsnorm(
        _contig_bf16(x) if x is not None else None, r_in,
        _as_contig(weight, torch.bfloat16), float(eps), bool(quant), bool(swizzle),
    )
    return (res[0], res[1]) if quant else res[0]


def residual_add_rmsnorm_w3(
    x: torch.Tensor | None, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    r_in = _check_inplace_bf16(residual, "residual") if x is not None else _contig_bf16(residual)
    res = _module().residual_add_rmsnorm_w3(
        _contig_bf16(x) if x is not None else None, r_in,
        _as_contig(weight, torch.bfloat16), float(eps),
    )
    return res[0], res[1]


def silu_and_mul_mxfp8(gate_up: torch.Tensor, *, swizzle: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    res = _module().silu_and_mul_mxfp8(_contig_bf16(gate_up), bool(swizzle))
    return res[0], res[1]


def silu_and_mul_w3(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    res = _module().silu_and_mul_w3(_contig_bf16(gate_up))
    return res[0], res[1]


def can_embed_rmsnorm(ids: torch.Tensor, embed: torch.Tensor) -> bool:
    return (
        ids.is_cuda and embed.is_cuda and embed.ndim == 2 and embed.dtype == torch.bfloat16
        and embed.stride(1) == 1 and (embed.data_ptr() & 15) == 0 and (embed.stride(0) & 7) == 0
        and embed.shape[1] % 32 == 0
    )


def embed_rmsnorm(
    ids: torch.Tensor, embed: torch.Tensor, weight: torch.Tensor,
    eps: float = 1e-5, *, quant: bool = False, swizzle: bool = False,
):
    res = _module().embed_rmsnorm(
        _as_contig(ids.reshape(-1), torch.int64), embed, _as_contig(weight, torch.bfloat16),
        float(eps), bool(quant), bool(swizzle),
    )
    return (res[0], res[1]) if quant else res[0]


def hc_add_silu_mul(
    e_proj: torch.Tensor, h_proj: torch.Tensor, r_per_b: int, k_group: int,
    *, step0_single: bool = True, quant: bool = False, swizzle: bool = False,
):
    res = _module().hc_add_silu_mul(
        _contig_bf16(e_proj), _as_contig(h_proj, torch.bfloat16),
        int(r_per_b), int(k_group), bool(step0_single), bool(quant), bool(swizzle),
    )
    return (res[0], res[1]) if quant else res[0]


def hc_add_residual(
    delta: torch.Tensor, h_base: torch.Tensor, r_per_b: int, k_group: int, *, step0_single: bool = True,
) -> torch.Tensor:
    d_in = _contig_bf16(delta)
    _module().hc_add_residual(d_in, _as_contig(h_base, torch.bfloat16), int(r_per_b), int(k_group), bool(step0_single))
    return d_in


def build_dfly_reuse_topk(
    out: torch.Tensor, target_topk: torch.Tensor, req_slots: torch.Tensor,
    query_pages: torch.Tensor, active: torch.Tensor, target_topk_width: int, query_width: int,
) -> None:
    qp = query_pages if (query_pages.dtype == torch.int32 and query_pages.stride(-1) == 1) else query_pages.to(torch.int32).contiguous()
    _module().build_dfly_reuse_topk(
        out, target_topk, _as_contig(req_slots, torch.int32), qp, _as_contig(active, torch.bool),
        int(target_topk_width), int(query_width),
    )


def kxk_chain_walk(
    tok0: torch.Tensor, cand_next: torch.Tensor, l1: torch.Tensor, lr: torch.Tensor | None, *, need_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    res = _module().kxk_chain_walk(
        _as_contig(tok0, torch.int64), _as_contig(cand_next, torch.int64), _as_contig(l1, torch.float32),
        None if lr is None else _as_contig(lr, torch.float32), bool(need_indices),
    )
    return (res[0], res[1]) if len(res) == 2 else (res[0], None)


def final_norm_and_hc_quant(
    x: torch.Tensor, residual: torch.Tensor, final_w: torch.Tensor, hc_w: torch.Tensor,
    batch: int, q_width: int, slot_offset: int, num_steps: int,
    eps_final: float = 1e-5, eps_hc: float = 1e-5, *, quant: bool = True, swizzle: bool = False,
):
    res = _module().final_norm_and_hc_quant(
        _contig_bf16(x), _contig_bf16(residual), _as_contig(final_w, torch.bfloat16), _as_contig(hc_w, torch.bfloat16),
        int(batch), int(q_width), int(slot_offset), int(num_steps),
        float(eps_final), float(eps_hc), bool(quant), bool(swizzle),
    )
    return (res[0], res[1], res[2]) if quant else (res[0], res[1])


def pack_hc0_and_quant_w3(delta0: torch.Tensor, h_steps: torch.Tensor, *, return_c0: bool = False):
    res = _module().pack_hc0_and_quant_w3(_contig_bf16(delta0), _as_contig(h_steps, torch.bfloat16), bool(return_c0))
    return (res[0], res[1], res[2]) if return_c0 else (res[0], res[1])


def prep_fusion_in(
    anchor_tokens: torch.Tensor, req_slots: torch.Tensor, embed: torch.Tensor, last_hidden: torch.Tensor,
    enorm: torch.Tensor, hnorm: torch.Tensor, eps: float = 1e-5, *, quant: bool = True, swizzle: bool = False,
):
    res = _module().prep_fusion_in(
        _as_contig(anchor_tokens, torch.int64), _as_contig(req_slots, torch.int32), embed, _contig_bf16(last_hidden),
        _as_contig(enorm, torch.bfloat16), _as_contig(hnorm, torch.bfloat16), float(eps), bool(quant), bool(swizzle),
    )
    return (res[0], res[1], res[2]) if quant else (res[0], res[1])


def build_fused_blocks(
    anchor_embed: torch.Tensor, fused: torch.Tensor, gate: torch.Tensor,
    embed: torch.Tensor, mask_token_id: int, q_width: int,
) -> torch.Tensor:
    return _module().build_fused_blocks(
        _contig_bf16(anchor_embed), _contig_bf16(fused), _as_contig(gate, torch.bfloat16),
        embed, int(mask_token_id), int(q_width),
    )


def _topk_workspace(device: torch.device, need_work: int, need_partial: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    work, partial, g_thresh = _TOPK_WORKSPACE.get(device, (None, None, None))
    if work is None or work.numel() < need_work or partial is None or partial.numel() < need_partial:
        w_buf = torch.empty(max(need_work, 4 << 20), dtype=torch.int32, device=device)
        p_buf = torch.empty(max(need_partial, 1 << 20), dtype=torch.int64, device=device)
        g_buf = torch.zeros(w3.MAX_ROWS, dtype=torch.int32, device=device)
        if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            _TOPK_WORKSPACE[device] = (w_buf, p_buf, g_buf)
        return w_buf, p_buf, g_buf
    return work, partial, g_thresh


def w3_linear_topk(
    x: torch.Tensor, weight: w3.W3Weight, r: int, x_scale: torch.Tensor | None = None,
    *, row_map: torch.Tensor | None = None, return_values: bool = False,
):
    """Fused 3-bit / 2-bit LM-head GEMM + exact BF16 online top-R (`1 <= r <= 64`, `1 <= M <= 128`)."""
    m, k = x.shape
    n = weight.out_features
    if not (1 <= m <= w3.MAX_ROWS and k == weight.in_features and 1 <= r <= 64 and n >= r):
        raise ValueError(f"w3_linear_topk: unsupported shape M={m}, K={k}, N={n}, R={r}")
    if x.dtype == torch.float8_e4m3fn:
        if x_scale is None or x_scale.shape != (m, k // w3.GROUP):
            raise ValueError("w3_linear_topk: FP8 activations require [M, K/32] x_scale")
        x_q, scale = x.contiguous(), x_scale.contiguous()
    else:
        x_q, scale = w3.quant_groups(x)

    if m <= 16:
        cfg, sp = 0, 128
    elif m <= 32:
        cfg, sp = (2144, 96) if weight.bits == 2 else (0, 96)
    elif m <= 48:
        cfg, sp = (3144 if weight.bits == 2 else 3143), 96
    elif m <= 64:
        cfg, sp = 4143, 96
    else:
        cfg, sp = (8144 if weight.bits == 2 else 8143), 48

    total_cb = n // 128
    sp = max(max(1, (total_cb + 510) // 511), min(sp, total_cb))
    bm = (((m + 15) // 16) * 16) if cfg == 0 else (16 * (cfg // 1000))
    tiles = 1 if cfg == 0 else -(-m // bm)
    work_buf, partial, g_thresh = _topk_workspace(x.device, sp * tiles * bm * 256, m * sp * r)
    rm = row_map.contiguous() if row_map is not None else None
    res = _module().w3_gemm_topk(
        x_q, scale, weight.planes, weight.scales, weight.row_scale, weight.lut,
        int(r), cfg, sp, work_buf, partial, g_thresh, rm, bool(return_values),
    )
    return (res[0], res[1]) if return_values else res[0]
