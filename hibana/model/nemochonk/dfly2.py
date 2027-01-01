"""DFly2 draft model for NemoChonk-Nano-95B-A7B-Preview.

4-layer NoPE Sparse MQA draft model reusing target FP8 528B KV storage and
top-k indexer selections at `target_kv_layers` / `target_index_layer`, with
MTP input fusion, parallel KxK vocab-only hidden correction, and optional
per-position confidence head.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from hibana.kernels.mxfp8 import Mxfp8Linear, e8m0_to_f32
from hibana.kernels.sparse_mqa import sparse_mqa_decode_fp8, write_fp8_kv_cache
from hibana.model.flashnext.linear import TrunkLinear
from hibana.model.nemochonk.wide_residual import rms_norm
from hibana.proposers.draft_head import TargetHead
from hibana.target import Target


def build_dfly_reuse_topk(
    out: torch.Tensor,
    target_topk: torch.Tensor,
    req_slots: torch.Tensor,
    query_pages: torch.Tensor,
    active: torch.Tensor,
    target_topk_width: int,
    query_width: int,
) -> None:
    """Fill `out[layer, b * query_width + q_off, :out_width]` from `target_topk[layer, req_slots[b]]` + causal query pages."""
    batch = active.shape[0]
    if batch == 0:
        return
    if out.is_cuda and query_width <= 32:
        from hibana.kernels.dfly2_ops import build_dfly_reuse_topk as _cuda_build
        _cuda_build(out, target_topk, req_slots, query_pages, active, target_topk_width, query_width)
        return
    out.fill_(-1)
    for b in range(batch):
        if not bool(active[b]):
            continue
        slot = int(req_slots[b].item())
        for layer in range(out.shape[0]):
            hist = target_topk[layer, slot, :target_topk_width]
            for q_off in range(query_width):
                row = b * query_width + q_off
                out[layer, row, :target_topk_width] = torch.where(hist >= 0, hist, -1)
                q_slice = query_pages[b, :q_off + 1]
                out[layer, row, target_topk_width:target_topk_width + q_off + 1] = torch.where(q_slice >= 0, q_slice, -1)


def _normalize_layer_list(value, num_layers: int, name: str) -> tuple[int, ...]:
    if isinstance(value, int) and not isinstance(value, bool):
        return (value,) * num_layers
    if isinstance(value, (list, tuple)) and len(value) == num_layers and all(type(i) is int for i in value):
        return tuple(value)
    raise ValueError(f"DFly2 {name} must name {num_layers} integer target layers, got {value!r}")


def validate_dfly2_config(cfg: Mapping, target: Target) -> dict:
    """Validate a DFly2 checkpoint `config.json` against a NemoChonk target and return normalized fields."""
    if cfg.get("model_type") != "dfly2":
        raise ValueError(f"DFly2 requires model_type='dfly2', got {cfg.get('model_type')!r}")
    if "DFly2DraftModel" not in (cfg.get("architectures") or []):
        raise ValueError(f"DFly2 requires architectures containing 'DFly2DraftModel', got {cfg.get('architectures')!r}")
    for key, expected, label in (
        ("tie_word_embeddings", False, "untied embeddings"),
        ("draft_mlp_type", "dense", "dense FFNs"),
        ("attention_type", "mistral5_mqa", "attention_type='mistral5_mqa'"),
        ("hidden_act", "silu", "hidden_act='silu'"),
        ("enable_logit_correction", False, "enable_logit_correction=False"),
        ("markov_rank", 0, "markov_rank=0"),
    ):
        if cfg.get(key, expected) != expected:
            raise ValueError(f"DFly2 requires {label}, got {key}={cfg.get(key)!r}")
    fusion = cfg.get("mtp_fusion", "slot0")
    if fusion not in ("slot0", "slot1", "broadcast", "fuse012"):
        raise ValueError(f"unsupported DFly2 mtp_fusion={fusion!r}")

    num_layers = cfg.get("num_hidden_layers")
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError(f"DFly2 requires positive num_hidden_layers, got {num_layers!r}")
    for field, expected in (
        ("vocab_size", target.vocab_size), ("hidden_size", target.hidden_size),
        ("num_attention_heads", target.num_attention_heads), ("num_key_value_heads", target.num_kv_heads),
        ("head_dim", target.head_dim),
    ):
        if cfg.get(field) != expected:
            raise ValueError(f"DFly2 {field}={cfg.get(field)!r} disagrees with {target.name} ({expected!r})")
    if target.num_kv_heads != 1 or target.head_dim != 256:
        raise ValueError("NemoChonk DFly2 requires MQA (num_kv_heads=1, head_dim=256)")
    for field, expected in (
        ("draft_vocab_size", target.vocab_size), ("target_hidden_size", target.hidden_size),
        ("target_num_hidden_layers", target.num_layers),
    ):
        if cfg.get(field) not in (None, expected):
            raise ValueError(f"DFly2 {field}={cfg.get(field)!r} disagrees with target ({expected!r})")

    mask_token_id = cfg.get("mask_token_id")
    if type(mask_token_id) is not int or not 0 <= mask_token_id < target.vocab_size:
        raise ValueError(f"DFly2 mask_token_id={mask_token_id!r} is outside [0, {target.vocab_size})")
    target_topk = cfg.get("target_index_topk", target.indexer_budget)
    if type(target_topk) is not int or target_topk <= 0 or target_topk != target.indexer_budget:
        raise ValueError(f"DFly2 target_index_topk={target_topk!r} disagrees with target ({target.indexer_budget})")

    kv_layers = _normalize_layer_list(cfg.get("target_kv_layers"), num_layers, "target_kv_layers")
    index_layers = _normalize_layer_list(cfg.get("target_index_layer"), num_layers, "target_index_layer")
    if len(set(kv_layers)) != num_layers:
        raise ValueError(f"DFly2 requires distinct target_kv_layers, got {kv_layers!r}")
    for name, selected in (("target_kv_layers", kv_layers), ("target_index_layer", index_layers)):
        for lid in selected:
            if not 0 <= lid < target.num_layers or target.layer_types[lid] != "full_attention":
                raise ValueError(f"DFly2 {name} layer {lid} must be a full_attention layer of {target.name}")
    target_layer_ids = cfg.get("target_layer_ids")
    if target_layer_ids is not None and list(target_layer_ids) != [lid - 1 for lid in kv_layers]:
        raise ValueError("DFly2 target_layer_ids must equal [L - 1 for L in target_kv_layers]")

    enable_hc = bool(cfg.get("enable_hidden_correction", True))
    hc_inter = cfg.get("hidden_correction_intermediate_size") or target.hidden_size
    if enable_hc and (type(hc_inter) is not int or hc_inter <= 0):
        raise ValueError(f"DFly2 hidden_correction_intermediate_size must be positive, got {hc_inter!r}")

    return {
        "hidden_size": target.hidden_size, "intermediate_size": int(cfg["intermediate_size"]),
        "num_hidden_layers": num_layers, "num_attention_heads": target.num_attention_heads,
        "num_key_value_heads": target.num_kv_heads, "head_dim": target.head_dim,
        "vocab_size": target.vocab_size, "rms_norm_eps": float(cfg.get("rms_norm_eps", target.rms_norm_eps)),
        "mask_token_id": mask_token_id, "target_kv_layers": kv_layers,
        "target_index_layer": index_layers, "target_index_topk": target_topk,
        "mtp_fusion": fusion, "sample_from_anchor": bool(cfg.get("sample_from_anchor", False)),
        "enable_hidden_correction": enable_hc, "hidden_correction_intermediate_size": hc_inter,
        "enable_confidence_head": bool(cfg.get("enable_confidence_head", False)),
    }


def _w3_chunked(x: torch.Tensor, w3_weight, x_scale: torch.Tensor | None = None) -> torch.Tensor:
    from hibana.kernels import w3
    m = x.shape[0]
    if m <= w3.MAX_ROWS:
        return w3.w3_linear(x if x_scale is not None else x.contiguous(), w3_weight, x_scale=x_scale)
    out = torch.empty((m, w3_weight.out_features), dtype=torch.bfloat16, device=x.device)
    for s in range(0, m, w3.MAX_ROWS):
        e = min(m, s + w3.MAX_ROWS)
        xs = None if x_scale is None else x_scale[s:e]
        w3.w3_linear(x[s:e] if xs is not None else x[s:e].contiguous(), w3_weight, x_scale=xs, out=out[s:e])
    return out


@dataclass
class DFly2AttnSide:
    """Per-forward attention side inputs for `NemoChonkDFly2Model.forward_backbone`."""

    write_pages: torch.Tensor
    kv_pool: object
    selecting: bool
    kv_indices: torch.Tensor | None = None
    kv_indptr: torch.Tensor | None = None
    row_seq: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    reuse_topk: torch.Tensor | None = None
    splits: int | None = None
    splitk_workspace: tuple[torch.Tensor, torch.Tensor] | None = None


class _DraftLinear(nn.Module):
    """BF16, MXFP8, or 3-bit W3 projection matching `F.linear(x, weight)`."""

    def __init__(self, weight: torch.Tensor, precision: str = "bf16"):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.mxfp8: Mxfp8Linear | None = None
        self.w3_weight = None
        self.weight: nn.Parameter | None = None
        if precision == "w3":
            if not weight.is_cuda or self.out_features % 128 != 0 or self.in_features % 128 != 0:
                raise ValueError("W3 DFly2 draft precision requires CUDA and out_features/in_features % 128 == 0")
            from hibana.kernels import w3
            self.w3_weight = w3.pack(weight, "lloyd", fit_scales=True)
        elif precision == "fp8":
            if not weight.is_cuda or self.in_features % 32 != 0:
                raise ValueError("FP8 DFly2 draft precision requires CUDA and in_features % 32 == 0")
            self.mxfp8 = Mxfp8Linear.from_bf16(weight)
        else:
            self.weight = nn.Parameter(weight.contiguous(), requires_grad=False)

    @property
    def bytes(self) -> int:
        if self.w3_weight is not None:
            return self.w3_weight.bytes
        if self.mxfp8 is not None:
            return self.mxfp8.bytes
        assert self.weight is not None
        return self.weight.numel() * self.weight.element_size()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w3_weight is not None:
            return _w3_chunked(x.reshape(-1, self.in_features), self.w3_weight).view(*x.shape[:-1], self.out_features)
        if self.mxfp8 is not None:
            return self.mxfp8(x)
        assert self.weight is not None
        return F.linear(x, self.weight)

    def forward_quantized(self, x_q: torch.Tensor, x_s: torch.Tensor) -> torch.Tensor:
        assert self.mxfp8 is not None
        return self.mxfp8.forward_quantized(x_q, x_s)

    def forward_w3_quantized(self, x_q: torch.Tensor, x_s: torch.Tensor) -> torch.Tensor:
        assert self.w3_weight is not None
        return _w3_chunked(x_q, self.w3_weight, x_s)


class DFly2Fusion(nn.Module):
    """MTP input fusion matching upstream `Mistral5DFlyFusion`."""

    def __init__(self, eps: float, mode: str, eh_weight: torch.Tensor, enorm: torch.Tensor,
                 hnorm: torch.Tensor, gate: torch.Tensor, mask_gate: torch.Tensor | None = None,
                 gate1: torch.Tensor | None = None, gate2: torch.Tensor | None = None, precision: str = "bf16"):
        super().__init__()
        self.mode, self.eps = mode, eps
        self.enorm = nn.Parameter(enorm.contiguous(), requires_grad=False)
        self.hnorm = nn.Parameter(hnorm.contiguous(), requires_grad=False)
        self.eh_proj = _DraftLinear(eh_weight, precision=precision)
        self.gate = nn.Parameter(gate.contiguous(), requires_grad=False)
        self.mask_gate = nn.Parameter(mask_gate.contiguous(), requires_grad=False) if mask_gate is not None else None
        self.gate1 = nn.Parameter(gate1.contiguous(), requires_grad=False) if gate1 is not None else None
        self.gate2 = nn.Parameter(gate2.contiguous(), requires_grad=False) if gate2 is not None else None

    @property
    def bytes(self) -> int:
        extra = sum(p.numel() * p.element_size() for p in (self.enorm, self.hnorm, self.gate, self.mask_gate, self.gate1, self.gate2) if p is not None)
        return self.eh_proj.bytes + extra

    def forward(self, blocks: torch.Tensor, target_hidden: torch.Tensor) -> torch.Tensor:
        anchors = blocks[:, 0]
        th = target_hidden.to(anchors.dtype)
        if anchors.is_cuda and anchors.shape[-1] % 32 == 0:
            from hibana.kernels.dfly2_ops import residual_add_rmsnorm
            if self.eh_proj.mxfp8 is not None and anchors.shape[0] <= 64:
                qa, sa = residual_add_rmsnorm(None, anchors, self.enorm, self.eps, quant=True, swizzle=False)
                qh, sh = residual_add_rmsnorm(None, th, self.hnorm, self.eps, quant=True, swizzle=False)
                fused = self.eh_proj.forward_quantized(torch.cat((qa, qh), dim=-1), torch.cat((sa, sh), dim=-1))
            else:
                a_n = residual_add_rmsnorm(None, anchors, self.enorm, self.eps, quant=False)
                h_n = residual_add_rmsnorm(None, th, self.hnorm, self.eps, quant=False)
                fused = self.eh_proj(torch.cat((a_n, h_n), dim=-1))
        else:
            cat = torch.cat((rms_norm(anchors, self.enorm, eps=self.eps), rms_norm(th, self.hnorm, eps=self.eps)), dim=-1)
            fused = self.eh_proj(cat)
        if self.mode == "slot0":
            blocks[:, 0] = anchors + self.gate.to(fused.dtype) * fused
        elif self.mode == "slot1" and blocks.shape[1] > 1:
            blocks[:, 1] = blocks[:, 1] + self.gate.to(fused.dtype) * fused
        elif self.mode == "broadcast":
            blocks[:, 0] = anchors + self.gate.to(fused.dtype) * fused
            if self.mask_gate is not None and blocks.shape[1] > 1:
                blocks[:, 1:] = blocks[:, 1:] + self.mask_gate.to(fused.dtype) * fused.unsqueeze(1)
        elif self.mode == "fuse012":
            blocks[:, 0] = anchors + self.gate.to(fused.dtype) * fused
            if self.gate1 is not None and blocks.shape[1] > 1:
                blocks[:, 1] = blocks[:, 1] + self.gate1.to(fused.dtype) * fused
            if self.gate2 is not None and blocks.shape[1] > 2:
                blocks[:, 2] = blocks[:, 2] + self.gate2.to(fused.dtype) * fused
        return blocks


class DFly2HiddenCorrection(nn.Module):
    """Split `W_h`/`W_e` SwiGLU hidden-state correction head conditioned on previous token embedding."""

    def __init__(self, eps: float, hidden_norm: torch.Tensor, embed_norm: torch.Tensor,
                 gate_proj: torch.Tensor, up_proj: torch.Tensor, down_proj: torch.Tensor, precision: str = "bf16"):
        super().__init__()
        self.eps = eps
        self.intermediate = gate_proj.shape[0]
        self.hidden_size = d = hidden_norm.shape[0]
        self.hidden_norm = nn.Parameter(hidden_norm.contiguous(), requires_grad=False)
        self.embed_norm = nn.Parameter(embed_norm.contiguous(), requires_grad=False)
        self.w_h = _DraftLinear(torch.cat([gate_proj[:, :d], up_proj[:, :d]], dim=0), precision=precision)
        self.w_e = _DraftLinear(torch.cat([gate_proj[:, d:], up_proj[:, d:]], dim=0), precision=precision)
        self.down_proj = _DraftLinear(down_proj, precision=precision)

    @property
    def bytes(self) -> int:
        return (self.w_h.bytes + self.w_e.bytes + self.down_proj.bytes
                + (self.hidden_norm.numel() + self.embed_norm.numel()) * self.hidden_norm.element_size())

    def _norm_proj(self, x: torch.Tensor, norm_w: torch.Tensor, lin: _DraftLinear) -> torch.Tensor:
        flat = x.reshape(-1, self.hidden_size)
        if flat.is_cuda and self.hidden_size % 32 == 0:
            from hibana.kernels.dfly2_ops import residual_add_rmsnorm
            if lin.mxfp8 is not None:
                q, s = residual_add_rmsnorm(None, flat, norm_w, self.eps, quant=True, swizzle=(flat.shape[0] > 64))
                return lin.forward_quantized(q, s)
            return lin(residual_add_rmsnorm(None, flat, norm_w, self.eps, quant=False))
        return lin(rms_norm(flat, norm_w, eps=self.eps))

    def project_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        return self._norm_proj(hidden, self.hidden_norm, self.w_h).view(*hidden.shape[:-1], 2 * self.intermediate)

    def _project_embed_ids(self, ids: torch.Tensor, embed_tokens: torch.Tensor) -> torch.Tensor:
        flat_ids = ids.reshape(-1)
        if flat_ids.is_cuda:
            from hibana.kernels.dfly2_ops import can_embed_rmsnorm, embed_rmsnorm
            if can_embed_rmsnorm(flat_ids, embed_tokens):
                if self.w_e.mxfp8 is not None:
                    q, s = embed_rmsnorm(flat_ids, embed_tokens, self.embed_norm, self.eps, quant=True, swizzle=(flat_ids.shape[0] > 64))
                    return self.w_e.forward_quantized(q, s)
                return self.w_e(embed_rmsnorm(flat_ids, embed_tokens, self.embed_norm, self.eps, quant=False))
        return self._norm_proj(F.embedding(flat_ids.clamp_min(0), embed_tokens), self.embed_norm, self.w_e)

    def _swiglu_down(self, e_proj: torch.Tensor, h_proj: torch.Tensor, r_per_b: int, k_group: int, step0_single: bool) -> torch.Tensor:
        if e_proj.is_cuda and self.intermediate % 32 == 0:
            from hibana.kernels.dfly2_ops import hc_add_silu_mul
            if self.down_proj.mxfp8 is not None:
                q, s = hc_add_silu_mul(e_proj, h_proj, r_per_b, k_group, step0_single=step0_single, quant=True, swizzle=(e_proj.shape[0] > 64))
                return self.down_proj.forward_quantized(q, s)
            return self.down_proj(hc_add_silu_mul(e_proj, h_proj, r_per_b, k_group, step0_single=step0_single, quant=False))
        batch, n_m1, _ = h_proj.shape
        if step0_single:
            h_rep = (
                h_proj[:, 0:1] if n_m1 == 1
                else torch.cat((h_proj[:, 0:1], h_proj[:, 1:].unsqueeze(2).expand(batch, n_m1 - 1, k_group, -1).reshape(batch, -1, 2 * self.intermediate)), dim=1)
            ).reshape(-1, 2 * self.intermediate)
        else:
            h_rep = h_proj.unsqueeze(2).expand(batch, n_m1, k_group, -1).reshape(-1, 2 * self.intermediate)
        gu = h_rep + e_proj
        return self.down_proj(F.silu(gu[..., :self.intermediate]) * gu[..., self.intermediate:])

    def finish_step0_delta(self, h_proj0: torch.Tensor, anchor_embed: torch.Tensor) -> torch.Tensor:
        return self._swiglu_down(self._norm_proj(anchor_embed, self.embed_norm, self.w_e), h_proj0.unsqueeze(1), 1, 1, False)

    def finish_step0(self, hidden0: torch.Tensor, h_proj0: torch.Tensor, anchor_embed: torch.Tensor) -> torch.Tensor:
        return hidden0 + self.finish_step0_delta(h_proj0, anchor_embed)

    def finish_batch_ids(
        self, h_base: torch.Tensor, h_proj: torch.Tensor, prev_ids: torch.Tensor,
        embed_tokens: torch.Tensor, r_per_b: int, k_group: int, *, step0_single: bool,
    ) -> torch.Tensor:
        delta = self._swiglu_down(self._project_embed_ids(prev_ids, embed_tokens), h_proj, r_per_b, k_group, step0_single)
        if delta.is_cuda and self.hidden_size % 8 == 0:
            from hibana.kernels.dfly2_ops import hc_add_residual
            return hc_add_residual(delta, h_base, r_per_b, k_group, step0_single=step0_single)
        batch, n_m1, _ = h_base.shape
        if step0_single:
            hb_rep = (
                h_base[:, 0:1] if n_m1 == 1
                else torch.cat((h_base[:, 0:1], h_base[:, 1:].unsqueeze(2).expand(batch, n_m1 - 1, k_group, -1).reshape(batch, -1, self.hidden_size)), dim=1)
            ).reshape(-1, self.hidden_size)
        else:
            hb_rep = h_base.unsqueeze(2).expand(batch, n_m1, k_group, -1).reshape(-1, self.hidden_size)
        return hb_rep + delta

    def forward(self, hidden: torch.Tensor, previous_embed: torch.Tensor) -> torch.Tensor:
        h_proj = self.project_hidden(hidden)
        gu = h_proj + self._norm_proj(previous_embed, self.embed_norm, self.w_e).view_as(h_proj)
        return hidden + self.down_proj(F.silu(gu[..., :self.intermediate]) * gu[..., self.intermediate:])


class DFly2DecoderLayer(nn.Module):
    """DFly2 NoPE Sparse MQA decoder block sharing a target FP8 528B KV cache layer."""

    def __init__(
        self, layer_idx: int, target_kv_layer: int, num_heads: int, num_kv_heads: int, head_dim: int, eps: float,
        input_layernorm: torch.Tensor, post_attention_layernorm: torch.Tensor,
        q_proj: torch.Tensor, k_proj: torch.Tensor, v_proj: torch.Tensor, o_proj: torch.Tensor,
        gate_proj: torch.Tensor, up_proj: torch.Tensor, down_proj: torch.Tensor, precision: str = "bf16",
    ):
        super().__init__()
        self.layer_idx, self.target_kv_layer = layer_idx, target_kv_layer
        self.num_heads, self.num_kv_heads, self.head_dim = num_heads, num_kv_heads, head_dim
        self.q_dim, self.kv_dim = num_heads * head_dim, num_kv_heads * head_dim
        self.sm_scale, self.eps, self.intermediate = head_dim ** -0.5, eps, gate_proj.shape[0]
        self.input_layernorm = nn.Parameter(input_layernorm.contiguous(), requires_grad=False)
        self.post_attention_layernorm = nn.Parameter(post_attention_layernorm.contiguous(), requires_grad=False)
        attn_prec = "fp8" if precision == "w3" else precision
        self.qkv_proj = _DraftLinear(torch.cat([q_proj, k_proj, v_proj], dim=0), precision=attn_prec)
        self.o_proj = _DraftLinear(o_proj, precision=attn_prec)
        self.gate_up_proj = _DraftLinear(torch.cat([gate_proj, up_proj], dim=0), precision=precision)
        self.down_proj = _DraftLinear(down_proj, precision=precision)

    @property
    def bytes(self) -> int:
        norms = (self.input_layernorm.numel() + self.post_attention_layernorm.numel()) * self.input_layernorm.element_size()
        return norms + self.qkv_proj.bytes + self.o_proj.bytes + self.gate_up_proj.bytes + self.down_proj.bytes

    def _attention(self, qkv: torch.Tensor, side: DFly2AttnSide) -> torch.Tensor:
        t = qkv.shape[0]
        if t == 0:
            return torch.empty((0, self.o_proj.out_features), dtype=qkv.dtype, device=qkv.device)
        q = qkv[:, :self.q_dim].view(t, self.num_heads, self.head_dim)
        k = qkv[:, self.q_dim:self.q_dim + self.kv_dim].view(t, self.num_kv_heads, self.head_dim)
        v = qkv[:, self.q_dim + self.kv_dim:].view(t, self.num_kv_heads, self.head_dim)
        kv_cache = side.kv_pool.k[self.target_kv_layer]
        if qkv.is_cuda:
            write_fp8_kv_cache(k.squeeze(1), v.squeeze(1), kv_cache, side.write_pages)
            if side.selecting:
                assert side.reuse_topk is not None
                attn_out = sparse_mqa_decode_fp8(
                    q, kv_cache, topk_indices=side.reuse_topk[self.layer_idx], topk_kind="pages",
                    sm_scale=self.sm_scale, splits=side.splits, workspace=side.splitk_workspace,
                )
            else:
                attn_out = sparse_mqa_decode_fp8(
                    q, kv_cache, topk_indices=None, kv_indices=side.kv_indices, kv_indptr=side.kv_indptr,
                    row_seq=side.row_seq, positions=side.positions, sm_scale=self.sm_scale,
                    splits=side.splits, workspace=side.splitk_workspace,
                )
        else:
            attn_out = _cpu_sparse_mqa(q, k.squeeze(1), v.squeeze(1), kv_cache, side.kv_pool.v[self.target_kv_layer], side, self.layer_idx, self.sm_scale)
        return self.o_proj(attn_out.reshape(t, self.q_dim))

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor | None, side: DFly2AttnSide) -> tuple[torch.Tensor, torch.Tensor]:
        m, d = hidden_states.shape
        if hidden_states.is_cuda and d % 32 == 0 and self.intermediate % 32 == 0:
            from hibana.kernels.dfly2_ops import residual_add_rmsnorm, residual_add_rmsnorm_w3, silu_and_mul_mxfp8, silu_and_mul_w3
            swz = m > 64
            add_in, residual = (None, hidden_states) if residual is None else (hidden_states, residual)
            if self.qkv_proj.mxfp8 is not None:
                hq, hs = residual_add_rmsnorm(add_in, residual, self.input_layernorm, self.eps, quant=True, swizzle=swz)
                attn_out = self._attention(self.qkv_proj.forward_quantized(hq, hs), side)
                if self.gate_up_proj.w3_weight is not None:
                    hq_w3, hs_w3 = residual_add_rmsnorm_w3(attn_out, residual, self.post_attention_layernorm, self.eps)
                    aq_w3, as_w3 = silu_and_mul_w3(self.gate_up_proj.forward_w3_quantized(hq_w3, hs_w3))
                    return self.down_proj.forward_w3_quantized(aq_w3, as_w3), residual
                hq, hs = residual_add_rmsnorm(attn_out, residual, self.post_attention_layernorm, self.eps, quant=True, swizzle=swz)
                aq, as_ = silu_and_mul_mxfp8(self.gate_up_proj.forward_quantized(hq, hs), swizzle=swz)
                return self.down_proj.forward_quantized(aq, as_), residual
            h = residual_add_rmsnorm(add_in, residual, self.input_layernorm, self.eps, quant=False)
            h = residual_add_rmsnorm(self._attention(self.qkv_proj(h), side), residual, self.post_attention_layernorm, self.eps, quant=False)
            gu = self.gate_up_proj(h)
            return self.down_proj(F.silu(gu[:, :self.intermediate]) * gu[:, self.intermediate:]), residual

        residual = hidden_states if residual is None else (residual + hidden_states)
        residual = residual + self._attention(self.qkv_proj(rms_norm(residual, self.input_layernorm, eps=self.eps)), side)
        gu = self.gate_up_proj(rms_norm(residual, self.post_attention_layernorm, eps=self.eps))
        return self.down_proj(F.silu(gu[:, :self.intermediate]) * gu[:, self.intermediate:]), residual


def _cpu_sparse_mqa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor | None,
    side: DFly2AttnSide, layer_idx: int, sm_scale: float,
) -> torch.Tensor:
    """Reference CPU attention for unit tests using BF16/FP32 K/V pools."""
    t, heads, dim = q.shape
    for i in range(t):
        slot = int(side.write_pages[i].item())
        if slot >= 0:
            k_cache[slot, 0, 0] = k[i].to(k_cache.dtype)
            if v_cache is not None:
                v_cache[slot, 0, 0] = v[i].to(v_cache.dtype)
    out = torch.zeros((t, heads, dim), dtype=q.dtype, device=q.device)
    for i in range(t):
        if side.selecting:
            assert side.reuse_topk is not None
            idx = side.reuse_topk[layer_idx, i]
            pages = idx[idx >= 0].long()
        else:
            assert side.row_seq is not None and side.kv_indptr is not None and side.kv_indices is not None and side.positions is not None
            pos = int(side.positions[i].item())
            if pos < 0:
                continue
            seq = int(side.row_seq[i].item())
            start = int(side.kv_indptr[seq].item())
            eff = min(pos + 1, int(side.kv_indptr[seq + 1].item()) - start)
            pages = side.kv_indices[start:start + eff].long()
            pages = pages[pages >= 0]
        if pages.numel() == 0:
            continue
        ks = k_cache[pages, 0, 0].float()
        vs = v_cache[pages, 0, 0].float() if v_cache is not None else ks
        out[i] = torch.matmul(torch.softmax(torch.matmul(q[i].float(), ks.t()) * sm_scale, dim=-1), vs).to(q.dtype)
    return out


class NemoChonkDFly2Model(nn.Module):
    """Standalone HF DFly2 draft model bound to a loaded NemoChonk target."""

    DRAFT_HEADS = True

    def __init__(
        self, snapshot: Path | str | Mapping[str, torch.Tensor], target_model,
        device: torch.device | str | None = None, *, cfg: Mapping | None = None, precision: str = "bf16",
    ):
        super().__init__()
        if precision not in ("bf16", "fp8", "w3"):
            raise ValueError(f"DFly2 draft precision must be 'bf16', 'fp8', or 'w3', got {precision!r}")
        self.model = target_model
        self.target = getattr(target_model, "full_target", target_model.target)
        self.device = torch.device(device if device is not None else getattr(target_model, "device", "cuda"))
        self.precision = precision
        self.source: str | None = None

        if isinstance(snapshot, Mapping):
            assert cfg is not None, "in-memory DFly2 weights require cfg"
            raw_cfg, all_names, get_w, sf = dict(cfg), set(snapshot.keys()), snapshot.__getitem__, None
        else:
            snap_dir = Path(snapshot)
            self.source = str(snap_dir)
            raw_cfg = json.loads((snap_dir / "config.json").read_text()) if cfg is None else dict(cfg)
            sf = safe_open(str(snap_dir / "model.safetensors"), framework="pt", device="cpu")
            all_names, get_w = set(sf.keys()), sf.get_tensor

        try:
            c = validate_dfly2_config(raw_cfg, self.target)
            self.cfg = c
            self.hidden_size, self.intermediate_size, self.num_layers = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"]
            self.num_heads, self.num_kv_heads, self.head_dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
            self.vocab_size, self.eps, self.mask_token_id = c["vocab_size"], c["rms_norm_eps"], c["mask_token_id"]
            self.target_kv_layers: tuple[int, ...] = c["target_kv_layers"]
            self.target_index_layer: tuple[int, ...] = c["target_index_layer"]
            self.target_index_topk: int = c["target_index_topk"]
            self.sample_from_anchor: bool = c["sample_from_anchor"]
            self.slot_offset = 0 if self.sample_from_anchor else 1

            # Share target tok_embeddings whenever absent or bitwise identical (saves 1.61 GiB on GB10).
            target_embed = getattr(target_model, "tok_embeddings", getattr(target_model, "embed", None))
            self.own_embed_tokens = False
            if "embed_tokens.weight" in all_names:
                ew = get_w("embed_tokens.weight").to(dtype=torch.bfloat16)
                if target_embed is not None and _embeddings_equal(ew, target_embed):
                    self.embed_tokens = target_embed
                else:
                    self.embed_tokens = nn.Parameter(ew.to(self.device), requires_grad=False)
                    self.own_embed_tokens = True
                del ew
            elif target_embed is not None:
                self.embed_tokens = target_embed
            else:
                raise ValueError("DFly2 checkpoint has no embed_tokens.weight and target has no tok_embeddings")

            def load_t(name: str) -> torch.Tensor:
                if name not in all_names:
                    raise ValueError(f"missing required DFly2 weight {name!r}")
                return get_w(name).to(device=self.device, dtype=torch.bfloat16)

            lm_head = getattr(target_model, "lm_head", None)
            if lm_head is None:
                out_w = getattr(target_model, "output_weight", None)
                if out_w is None:
                    raise ValueError("target model must provide `lm_head` or `output_weight`")
                lm_head = TrunkLinear(out_w)
            self.lm_head = lm_head
            self.draft_head = TargetHead(self.logits)

            non_mlp = "fp8" if precision == "w3" else precision
            fm = c["mtp_fusion"]
            self.mtp_fusion = DFly2Fusion(
                self.eps, fm, load_t("mtp_fusion.eh_proj.weight"), load_t("mtp_fusion.enorm.weight"),
                load_t("mtp_fusion.hnorm.weight"), load_t("mtp_fusion.gate"),
                mask_gate=load_t("mtp_fusion.mask_gate") if fm == "broadcast" and "mtp_fusion.mask_gate" in all_names else None,
                gate1=load_t("mtp_fusion.gate1") if fm == "fuse012" and "mtp_fusion.gate1" in all_names else None,
                gate2=load_t("mtp_fusion.gate2") if fm == "fuse012" and "mtp_fusion.gate2" in all_names else None,
                precision=non_mlp,
            )
            self.layers = nn.ModuleList([
                DFly2DecoderLayer(
                    i, self.target_kv_layers[i], self.num_heads, self.num_kv_heads, self.head_dim, self.eps,
                    load_t(f"layers.{i}.input_layernorm.weight"), load_t(f"layers.{i}.post_attention_layernorm.weight"),
                    load_t(f"layers.{i}.self_attn.q_proj.weight"), load_t(f"layers.{i}.self_attn.k_proj.weight"),
                    load_t(f"layers.{i}.self_attn.v_proj.weight"), load_t(f"layers.{i}.self_attn.o_proj.weight"),
                    load_t(f"layers.{i}.mlp.gate_proj.weight"), load_t(f"layers.{i}.mlp.up_proj.weight"),
                    load_t(f"layers.{i}.mlp.down_proj.weight"), precision=precision,
                )
                for i in range(self.num_layers)
            ])
            self.norm = nn.Parameter(load_t("final_norm.weight" if "final_norm.weight" in all_names else "norm.weight"), requires_grad=False)
            self.hidden_correction: DFly2HiddenCorrection | None = None
            if c["enable_hidden_correction"]:
                self.hidden_correction = DFly2HiddenCorrection(
                    self.eps, load_t("hidden_correction.hidden_norm.weight"), load_t("hidden_correction.embed_norm.weight"),
                    load_t("hidden_correction.gate_proj.weight"), load_t("hidden_correction.up_proj.weight"),
                    load_t("hidden_correction.down_proj.weight"), precision=non_mlp,
                )
            self.confidence_weight: nn.Parameter | None = None
            self.confidence_bias: nn.Parameter | None = None
            if c["enable_confidence_head"] and "confidence_head.proj.weight" in all_names:
                self.confidence_weight = nn.Parameter(load_t("confidence_head.proj.weight"), requires_grad=False)
                self.confidence_bias = nn.Parameter(load_t("confidence_head.proj.bias"), requires_grad=False)
        finally:
            if sf is not None:
                sf.__exit__(None, None, None)
        self.eval()

    def set_draft_head(self, ids: torch.Tensor | None, fmt: str = "fp8", rescore: int = 0) -> None:
        from hibana.proposers.draft_head import ShortlistHead
        self.draft_head = ShortlistHead(self.lm_head, ids, fmt, rescore)

    @property
    def bytes(self) -> int:
        total = self.mtp_fusion.bytes + sum(layer.bytes for layer in self.layers) + self.norm.numel() * self.norm.element_size()
        if self.own_embed_tokens:
            total += self.embed_tokens.numel() * self.embed_tokens.element_size()
        if self.hidden_correction is not None:
            total += self.hidden_correction.bytes
        for p in (self.confidence_weight, self.confidence_bias):
            if p is not None:
                total += p.numel() * p.element_size()
        return total + self.draft_head.bytes

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids.clamp_min(0), self.embed_tokens)

    @torch.inference_mode()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        flat = hidden.reshape(-1, self.hidden_size)
        lm_head_w3 = getattr(self.model, "lm_head_w3", None)
        if lm_head_w3 is not None and flat.is_cuda:
            from hibana.kernels import w3
            if w3.enabled():
                x = flat.to(torch.bfloat16) if flat.dtype != torch.bfloat16 else flat
                return _w3_chunked(x, lm_head_w3).view(*hidden.shape[:-1], self.vocab_size)
        if hasattr(self.model, "head_logits"):
            out = self.model.head_logits(flat)
        elif isinstance(self.lm_head, Mxfp8Linear):
            out = self.lm_head(flat, out_dtype=torch.float32)
        elif flat.is_cuda:
            x = flat.to(self.lm_head.weight.dtype) if flat.dtype != self.lm_head.weight.dtype else flat
            out = torch.mm(x, self.lm_head.weight.t(), out_dtype=torch.float32)
        else:
            out = torch.mm(flat.float(), self.lm_head.weight.float().t())
        return out.view(*hidden.shape[:-1], self.vocab_size)

    def _gather_lm_head_f32(self, cand_ids: torch.Tensor) -> torch.Tensor:
        w = self.lm_head.weight
        gathered = w[cand_ids].float()
        scale = getattr(self.lm_head, "weight_scale", getattr(self.lm_head, "scale", None))
        if scale is not None:
            if scale.dtype == torch.uint8 and scale.ndim == 2 and scale.shape == (w.shape[0], self.hidden_size // 32):
                s = e8m0_to_f32(scale[cand_ids])
                gathered = (gathered.view(*cand_ids.shape, self.hidden_size // 32, 32) * s[..., None]).reshape(*cand_ids.shape, self.hidden_size)
            else:
                gathered = gathered * scale.float().reshape(())
        return gathered

    def _indexed_step1(self, x: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            from hibana.kernels.dfly2_ops import can_indexed_kxk, indexed_kxk_step1
            if can_indexed_kxk(x, self.lm_head):
                return indexed_kxk_step1(x, cand, self.lm_head)
        return torch.bmm(x.float().unsqueeze(1), self._gather_lm_head_f32(cand).transpose(1, 2)).squeeze(1)

    def _indexed_batched(self, x: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            from hibana.kernels.dfly2_ops import can_indexed_kxk, indexed_kxk_batched
            if can_indexed_kxk(x, self.lm_head):
                return indexed_kxk_batched(x, cand, self.lm_head)
        return torch.bmm(x.float(), self._gather_lm_head_f32(cand).transpose(1, 2))

    def compute_confidence(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self.confidence_weight is not None and self.confidence_bias is not None
        return torch.sigmoid(F.linear(hidden.to(self.confidence_weight.dtype), self.confidence_weight, self.confidence_bias).squeeze(-1).float())

    @torch.inference_mode()
    def forward_backbone(self, input_ids: torch.Tensor, target_hidden: torch.Tensor, side: DFly2AttnSide) -> tuple[torch.Tensor, torch.Tensor]:
        batch, q_width = input_ids.shape
        blocks = self.embed_input_ids(input_ids)
        anchor_embed = blocks[:, 0].clone()
        x = self.mtp_fusion(blocks, target_hidden).reshape(batch * q_width, self.hidden_size)
        residual: torch.Tensor | None = None
        for layer in self.layers:
            x, residual = layer(x, residual, side)
        assert residual is not None
        if x.is_cuda and self.hidden_size % 32 == 0:
            from hibana.kernels.dfly2_ops import residual_add_rmsnorm
            hidden = residual_add_rmsnorm(x, residual, self.norm, self.eps, quant=False).view(batch, q_width, self.hidden_size)
        else:
            hidden = rms_norm(residual + x, self.norm, eps=self.eps).view(batch, q_width, self.hidden_size)
        return hidden, anchor_embed

    def can_forward_backbone_fused(self, anchor_tokens: torch.Tensor, last_hidden: torch.Tensor) -> bool:
        return (
            anchor_tokens.is_cuda and last_hidden.is_cuda and self.hidden_size % 32 == 0
            and self.mtp_fusion.mode == "slot0" and self.hidden_correction is not None
            and self.embed_tokens.dtype == torch.bfloat16
            and (self.embed_tokens.data_ptr() & 15) == 0 and (self.embed_tokens.stride(0) & 7) == 0
        )

    @torch.inference_mode()
    def forward_backbone_fused(
        self, anchor_tokens: torch.Tensor, req_slots: torch.Tensor, last_hidden: torch.Tensor,
        side: DFly2AttnSide, num_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from hibana.kernels.dfly2_ops import build_fused_blocks, final_norm_and_hc_quant, prep_fusion_in
        batch = anchor_tokens.shape[0]
        q_width = num_steps if self.sample_from_anchor else num_steps + 1
        mf = self.mtp_fusion
        if mf.eh_proj.mxfp8 is not None:
            anchor_embed, fq, fs = prep_fusion_in(
                anchor_tokens, req_slots, self.embed_tokens, last_hidden,
                mf.enorm, mf.hnorm, eps=mf.eps, quant=True, swizzle=(batch > 64),
            )
            fused = mf.eh_proj.forward_quantized(fq, fs)
        else:
            anchor_embed, f_cat = prep_fusion_in(
                anchor_tokens, req_slots, self.embed_tokens, last_hidden, mf.enorm, mf.hnorm, eps=mf.eps, quant=False,
            )
            fused = mf.eh_proj(f_cat)
        x = build_fused_blocks(anchor_embed, fused, mf.gate, self.embed_tokens, self.mask_token_id, q_width)
        residual: torch.Tensor | None = None
        for layer in self.layers:
            x, residual = layer(x, residual, side)
        assert residual is not None and self.hidden_correction is not None
        hc = self.hidden_correction
        if hc.w_h.mxfp8 is not None:
            h_steps, hq, hs = final_norm_and_hc_quant(
                x, residual, self.norm, hc.hidden_norm, batch, q_width, self.slot_offset, num_steps,
                eps_final=self.eps, eps_hc=hc.eps, quant=True, swizzle=(batch * num_steps > 64),
            )
            h_proj_all = hc.w_h.forward_quantized(hq, hs).view(batch, num_steps, 2 * hc.intermediate)
        else:
            h_steps, hc_in = final_norm_and_hc_quant(
                x, residual, self.norm, hc.hidden_norm, batch, q_width, self.slot_offset, num_steps,
                eps_final=self.eps, eps_hc=hc.eps, quant=False,
            )
            h_proj_all = hc.w_h(hc_in).view(batch, num_steps, 2 * hc.intermediate)
        return h_steps, h_proj_all, anchor_embed

    def _resolve_fused_w3_head(self, h_steps: torch.Tensor, batch: int, num_steps: int):
        if not (h_steps.is_cuda and self.hidden_size % 32 == 0):
            return None
        from hibana.kernels import w3
        if (batch * num_steps) > w3.MAX_ROWS:
            return None
        if isinstance(self.draft_head, TargetHead):
            lm_head_w3 = getattr(self.model, "lm_head_w3", None)
            return (lm_head_w3, 0, None) if (lm_head_w3 is not None and w3.enabled()) else None
        w3_w = getattr(self.draft_head, "w3", None)
        if w3_w is not None and getattr(self.draft_head, "real_rows", None) is None:
            return w3_w, int(getattr(self.draft_head, "rescore", 0)), getattr(self.draft_head, "ids", None)
        return None

    def _project_candidates(
        self, h_steps: torch.Tensor, h_proj_all: torch.Tensor | None, anchor_embed: torch.Tensor,
        k: int, *, need_vals0: bool, need_c0: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Project `[c0, h_steps[:, 1:]]` through the draft head, rescoring step 0 when configured.

        Returns `(cand0_or_tok0, cand_next [B, N-1, k], vals0 [B, k] | None, c0 [B, D] | None)`.
        When `need_vals0=False`, first element is `tok0 [B]`; when `need_vals0=True`, it is `cand0 [B, k]`.
        """
        batch, num_steps, d = h_steps.shape
        hc = self.hidden_correction
        fused_head = self._resolve_fused_w3_head(h_steps, batch, num_steps) if hc is not None else None
        if fused_head is not None:
            assert h_proj_all is not None
            head_w3, rescore, row_map = fused_head
            from hibana.kernels.dfly2_ops import pack_hc0_and_quant_w3, w3_linear_topk
            r_head = min(max(k, rescore), self.vocab_size)
            want_c0 = need_c0 or rescore > 1
            delta0 = hc.finish_step0_delta(h_proj_all[:, 0], anchor_embed)
            if want_c0:
                pq, ps, c0 = pack_hc0_and_quant_w3(delta0, h_steps, return_c0=True)
            else:
                pq, ps = pack_hc0_and_quant_w3(delta0, h_steps, return_c0=False)
                c0 = None
            if 1 <= r_head <= 64:
                if rescore > 1:
                    assert c0 is not None
                    cand_raw = w3_linear_topk(pq, head_w3, r_head, x_scale=ps, row_map=row_map).view(batch, num_steps, r_head)
                    cand0_raw = cand_raw[:, 0, :r_head if need_vals0 else rescore]
                    exact0 = self._indexed_step1(c0, cand0_raw)
                    if need_vals0:
                        vals0, ord0 = exact0.topk(k, dim=-1)
                        return cand0_raw.gather(1, ord0), cand_raw[:, 1:, :k], vals0, c0
                    return cand0_raw.gather(1, exact0.argmax(-1, keepdim=True)).squeeze(1), cand_raw[:, 1:, :k], None, c0
                if need_vals0:
                    cand_all, vals_all = w3_linear_topk(pq, head_w3, k, x_scale=ps, row_map=row_map, return_values=True)
                    cand_all = cand_all.view(batch, num_steps, k)
                    return cand_all[:, 0], cand_all[:, 1:], vals_all.view(batch, num_steps, k)[:, 0], c0
                cand_all = w3_linear_topk(pq, head_w3, k, x_scale=ps, row_map=row_map).view(batch, num_steps, k)
                return cand_all[:, 0, 0], cand_all[:, 1:], None, c0

            logits = _w3_chunked(pq, head_w3, ps).view(batch, num_steps, -1)
            if rescore > 1:
                assert c0 is not None
                cand0 = logits[:, 0].topk(r_head if need_vals0 else rescore, dim=-1).indices
                if row_map is not None:
                    cand0 = row_map[cand0]
                exact0 = self._indexed_step1(c0, cand0)
                cand_next = logits[:, 1:].topk(k, dim=-1).indices
                if row_map is not None:
                    cand_next = row_map[cand_next]
                if need_vals0:
                    vals0, ord0 = exact0.topk(k, dim=-1)
                    return cand0.gather(1, ord0), cand_next, vals0, c0
                tok0 = cand0.gather(1, exact0.argmax(-1, keepdim=True)).squeeze(1)
                return tok0, cand_next, None, c0
            vals_all, cand_all = logits.topk(k, dim=-1)
            if row_map is not None:
                cand_all = row_map[cand_all]
            return (cand_all[:, 0], cand_all[:, 1:], vals_all[:, 0].float(), c0) if need_vals0 else (cand_all[:, 0, 0], cand_all[:, 1:], None, c0)

        c0 = hc.finish_step0(h_steps[:, 0], h_proj_all[:, 0], anchor_embed) if (hc is not None and h_proj_all is not None) else h_steps[:, 0]
        packed_h = torch.cat((c0.unsqueeze(1), h_steps[:, 1:]), dim=1).reshape(batch * num_steps, d)
        cand_all, vals_all = self.draft_head.candidates(packed_h, k)
        cand_all = cand_all.view(batch, num_steps, k)
        if need_vals0:
            return cand_all[:, 0], cand_all[:, 1:], vals_all.view(batch, num_steps, k)[:, 0], c0
        return cand_all[:, 0, 0], cand_all[:, 1:], None, c0

    @torch.inference_mode()
    def select_greedy_kxk(
        self, hidden: torch.Tensor | None, anchor_embed: torch.Tensor, num_steps: int, hc_topk: int,
        *, with_confidence: bool = False, batch_arange: torch.Tensor | None = None,
        precomputed: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hc = self.hidden_correction
        want_conf = with_confidence and self.confidence_weight is not None
        if hc is None:
            assert hidden is not None
            batch, _, d = hidden.shape
            h_slice = hidden[:, self.slot_offset:self.slot_offset + num_steps]
            toks = self.draft_head.argmax(h_slice.reshape(batch * num_steps, d)).view(batch, num_steps)
            return toks, (self.compute_confidence(h_slice.reshape(batch * num_steps, d)).view(batch, num_steps) if want_conf else None)

        if precomputed is not None:
            h_steps, h_proj_all = precomputed
        else:
            assert hidden is not None
            h_steps = hidden[:, self.slot_offset:self.slot_offset + num_steps].contiguous()
            h_proj_all = hc.project_hidden(h_steps)
        batch, _, d = h_steps.shape

        if num_steps == 1:
            c0 = hc.finish_step0(h_steps[:, 0], h_proj_all[:, 0], anchor_embed)
            return self.draft_head.argmax(c0).unsqueeze(1), (self.compute_confidence(c0).unsqueeze(1) if want_conf else None)

        k = min(hc_topk, self.vocab_size)
        tok0, cand_next, _, c0 = self._project_candidates(h_steps, h_proj_all, anchor_embed, k, need_vals0=False, need_c0=want_conf)
        prev_ids = tok0.unsqueeze(1) if num_steps == 2 else torch.cat((tok0.unsqueeze(1), cand_next[:, :-1].reshape(batch, (num_steps - 2) * k)), dim=1)
        r_per_b = 1 + (num_steps - 2) * k
        corr_all = hc.finish_batch_ids(h_steps[:, 1:], h_proj_all[:, 1:], prev_ids.reshape(-1), self.embed_tokens, r_per_b, k, step0_single=True).view(batch, r_per_b, d)
        corr_step1 = corr_all[:, 0:1]
        corr_rest = corr_all[:, 1:].view(batch, num_steps - 2, k, d) if num_steps > 2 else None

        l1 = self._indexed_step1(corr_step1.squeeze(1), cand_next[:, 0])
        lr = (
            self._indexed_batched(corr_rest.reshape(batch * (num_steps - 2), k, d), cand_next[:, 1:].reshape(batch * (num_steps - 2), k)).view(batch, num_steps - 2, k, k)
            if corr_rest is not None else None
        )

        if l1.is_cuda:
            from hibana.kernels.dfly2_ops import kxk_chain_walk
            out_toks_t, chosen_idx = kxk_chain_walk(tok0, cand_next, l1, lr, need_indices=want_conf)
            conf = None
            if want_conf:
                assert c0 is not None
                if corr_rest is not None:
                    assert chosen_idx is not None
                    b_idx = batch_arange[:batch] if batch_arange is not None else torch.arange(batch, dtype=torch.int64, device=h_steps.device)
                    picked = corr_rest[b_idx.unsqueeze(1), torch.arange(num_steps - 2, dtype=torch.int64, device=h_steps.device).unsqueeze(0), chosen_idx]
                    all_h = torch.cat((c0.unsqueeze(1), corr_step1, picked), dim=1)
                else:
                    all_h = torch.cat((c0.unsqueeze(1), corr_step1), dim=1)
                conf = self.compute_confidence(all_h.reshape(batch * num_steps, d)).view(batch, num_steps)
            return out_toks_t, conf

        idx = l1.argmax(dim=-1)
        out_toks = [tok0, cand_next[:, 0].gather(1, idx.unsqueeze(1)).squeeze(1)]
        chosen_h = [c0, corr_step1.squeeze(1)] if want_conf else None
        if corr_rest is not None:
            assert lr is not None
            b_idx = batch_arange[:batch] if batch_arange is not None else torch.arange(batch, dtype=torch.int64, device=h_steps.device)
            for s in range(num_steps - 2):
                if chosen_h is not None:
                    chosen_h.append(corr_rest[b_idx, s, idx])
                idx = lr[b_idx, s, idx].argmax(dim=-1)
                out_toks.append(cand_next[:, s + 1].gather(1, idx.unsqueeze(1)).squeeze(1))
        conf = self.compute_confidence(torch.stack(chosen_h, dim=1).reshape(batch * num_steps, d)).view(batch, num_steps) if chosen_h is not None else None
        return torch.stack(out_toks, dim=1), conf

    @torch.inference_mode()
    def select_lattice(
        self, hidden: torch.Tensor | None, anchor_embed: torch.Tensor, num_steps: int, width: int,
        *, precomputed: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = min(width, self.vocab_size)
        hc = self.hidden_correction
        if precomputed is not None:
            h_steps, h_proj_all = precomputed
        else:
            assert hidden is not None
            h_steps = hidden[:, self.slot_offset:self.slot_offset + num_steps].contiguous()
            h_proj_all = hc.project_hidden(h_steps) if hc is not None else None
        batch, _, d = h_steps.shape

        if num_steps == 1:
            c0 = hc.finish_step0(h_steps[:, 0], h_proj_all[:, 0], anchor_embed) if (hc is not None and h_proj_all is not None) else h_steps[:, 0]
            cand0, vals0 = self.draft_head.candidates(c0, w)
            return cand0.unsqueeze(1), vals0.unsqueeze(1).unsqueeze(2).expand(batch, 1, w, w).contiguous()

        cand0, cand_next, vals0, _ = self._project_candidates(h_steps, h_proj_all, anchor_embed, w, need_vals0=True, need_c0=False)
        assert vals0 is not None
        cand_all = torch.cat((cand0.unsqueeze(1), cand_next), dim=1)
        if hc is not None:
            assert h_proj_all is not None
            corr = hc.finish_batch_ids(
                h_steps[:, 1:], h_proj_all[:, 1:], cand_all[:, :-1].reshape(-1),
                self.embed_tokens, (num_steps - 1) * w, w, step0_single=False,
            ).view(batch, num_steps - 1, w, d)
        else:
            corr = h_steps[:, 1:].unsqueeze(2).expand(batch, num_steps - 1, w, d).contiguous()

        logits_rest = self._indexed_batched(
            corr.reshape(batch * (num_steps - 1), w, d), cand_next.reshape(batch * (num_steps - 1), w),
        ).view(batch, num_steps - 1, w, w)
        scores = torch.empty((batch, num_steps, w, w), dtype=torch.float32, device=h_steps.device)
        scores[:, 0] = vals0.unsqueeze(1)
        scores[:, 1:] = logits_rest
        return cand_all, scores

    @torch.inference_mode()
    def select_sequential(
        self, hidden: torch.Tensor, anchor_embed: torch.Tensor, num_steps: int, *, with_confidence: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Exact sequential hidden correction (reference / `hc_topk=0`)."""
        hc = self.hidden_correction
        want_conf = with_confidence and self.confidence_weight is not None
        out_toks: list[torch.Tensor] = []
        confs: list[torch.Tensor] = []
        prev: torch.Tensor | None = None
        for step in range(num_steps):
            h_s = hidden[:, self.slot_offset + step]
            if hc is not None:
                prev_emb = anchor_embed if step == 0 else self.embed_input_ids(prev)  # type: ignore[arg-type]
                h_s = hc(h_s, prev_emb)
            prev = self.draft_head.argmax(h_s)
            out_toks.append(prev)
            if want_conf:
                confs.append(self.compute_confidence(h_s))
        return torch.stack(out_toks, dim=1), (torch.stack(confs, dim=1) if want_conf else None)


def _embeddings_equal(cpu_tensor: torch.Tensor, target_embed: torch.Tensor, chunk_rows: int = 32768) -> bool:
    if cpu_tensor.shape != target_embed.shape or cpu_tensor.dtype != target_embed.dtype:
        return False
    dev = target_embed.device
    for start in range(0, cpu_tensor.shape[0], chunk_rows):
        end = min(cpu_tensor.shape[0], start + chunk_rows)
        if not torch.equal(cpu_tensor[start:end].to(dev), target_embed[start:end]):
            return False
    return True
