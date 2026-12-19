"""Native GB10 kernels for NemoChonk Gated Delta Product (GDP, num_householder=3).

Provides:
- K2: `gdp_decode_prep` — fused causal conv1d (k=4, SiLU) + w_decay_beta GEMV for decode/verify
- K3: `gdp_decode`, `gdp_verify`, `gdp_commit`, and `AcceptedState` (bit-exact verify->commit replay)
- K5: `rms_norm_gated` — grouped RMSNormGated (group_size=64, norm_before_gate=False, SiLU)
"""
from __future__ import annotations

import functools
from pathlib import Path

import torch

from hibana.kernels.builds import load_cuda_extension

_SRC = Path(__file__).resolve().parent / "csrc" / "gdp.cu"


def _as_i32(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.int32 and t.is_contiguous() else t.to(torch.int32).contiguous()


@functools.cache
def _module():
    return load_cuda_extension("hibana_gdp", _SRC)


def gdp_decode_prep(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    slots: torch.Tensor,
    hidden: torch.Tensor | None = None,
    w_decay_beta: torch.Tensor | None = None,
    *,
    num_heads: int = 24,
    num_householder: int = 3,
    cu_seqlens: torch.Tensor | None = None,
    conv_windows: torch.Tensor | None = None,
    steps: int = 1,
    inplace_conv: bool = False,
    db_in: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused width-4 SiLU causal conv1d update + `hidden @ w_decay_beta.T` (or precomputed `db_in`) for decode & verify.

    Returns `(qkv_conv, decay, beta_logits)`:
    - `qkv_conv`: `[T, conv_dim]` BF16
    - `decay`: `[T, num_heads]` BF16
    - `beta_logits`: `[T, num_heads, num_householder]` BF16
    """
    qkv_conv, db = _module().gdp_decode_prep(
        x,
        conv_state,
        conv_weight,
        _as_i32(slots),
        hidden,
        w_decay_beta,
        cu_seqlens,
        conv_windows,
        steps,
        inplace_conv,
        db_in,
    )
    t = qkv_conv.shape[0]
    decay = db[:, :num_heads]
    beta_logits = db[:, num_heads:].view(t, num_heads, num_householder)
    return qkv_conv, decay, beta_logits


def gdp_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place U=3 Householder GDP decode over FP32 `state [slots, HV, 64, 128]`.

    `q`: `[T, H, 128]`, `k`: `[T, H, 3, 128]`, `v`: `[T, HV, 3, 64]`,
    `decay`: `[T, HV]`, `beta_logits`: `[T, HV, 3]`. Returns `[T, HV, 64]` BF16.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    n_seqs = (cu_seqlens.shape[0] - 1) if cu_seqlens is not None else state_indices.numel()
    idx = _as_i32(state_indices)
    return _module().gdp_recurrence(
        q, k, v, decay, beta_logits, A_log, dt_bias, float(scale),
        state, idx, cu_seqlens, n_seqs, True,
        None, None, None, None, None, None, None,
    )


def gdp_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    *,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    intermediate_states_buffer: torch.Tensor | None = None,
    intermediate_state_indices: torch.Tensor | None = None,
    cache_ring: bool = False,
    ring_uses_scratch: bool = False,
    replayssm_rawk: torch.Tensor | None = None,
    replayssm_rawv: torch.Tensor | None = None,
    replayssm_g: torch.Tensor | None = None,
    replayssm_beta: torch.Tensor | None = None,
    **_unused,
) -> torch.Tensor:
    """Speculative verify U=3 GDP recurrence (leaves `initial_state_source` untouched).

    Records raw inputs into the replay ring when `cache_ring=True` (or into `intermediate_states_buffer`)
    so `gdp_commit` replays the accepted prefix bit-for-bit. Returns `[T, HV, 64]` BF16.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    n_seqs = (cu_seqlens.shape[0] - 1) if cu_seqlens is not None else initial_state_indices.numel()
    idx = _as_i32(initial_state_indices)
    ring_idx = (
        _as_i32(intermediate_state_indices if intermediate_state_indices is not None else torch.arange(n_seqs, dtype=torch.int32, device=q.device))
        if cache_ring
        else None
    )
    return _module().gdp_recurrence(
        q, k, v, decay, beta_logits, A_log, dt_bias, float(scale),
        initial_state_source, idx, cu_seqlens, n_seqs, False,
        intermediate_states_buffer,
        intermediate_state_indices if intermediate_states_buffer is not None else None,
        replayssm_rawk if cache_ring else None,
        replayssm_rawv if cache_ring else None,
        replayssm_g if cache_ring else None,
        replayssm_beta if cache_ring else None,
        ring_idx,
    )


def gdp_commit(
    state: torch.Tensor,
    raw_k: torch.Tensor,
    raw_v: torch.Tensor,
    gates: torch.Tensor,
    betas: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    out: torch.Tensor | None = None,
) -> None:
    """Replay the first `counts[r]` tokens of row `r` over `state[:, slots[r]]`, bit-identical to `gdp_verify`."""
    _module().gdp_commit(state, raw_k, raw_v, gates, betas, _as_i32(slots), _as_i32(counts), state if out is None else out)


class AcceptedState:
    """Bounded verify replay ring for U=3 GDP, compatible with `hibana/engine/spec.py`."""

    def __init__(self, pool, batch: int, steps: int, key_heads: int, num_householder: int = 3):
        layers, _, hv, v, k = pool.ssm_all.shape
        device = pool.ssm_all.device
        self.batch = batch
        self.steps = steps
        self.num_householder = num_householder
        self.raw_k = torch.empty((layers, batch, key_heads, steps, num_householder, k), dtype=torch.bfloat16, device=device)
        self.raw_v = torch.empty((layers, batch, hv, steps, num_householder, v), dtype=torch.bfloat16, device=device)
        self.gates = torch.empty((layers, batch, hv, steps), dtype=torch.float32, device=device)
        self.betas = torch.empty((layers, batch, hv, steps, num_householder), dtype=torch.float32, device=device)
        self.layer_inputs = {
            lid: dict(
                cache_ring=True,
                ring_uses_scratch=True,
                replayssm_rawk=self.raw_k[j],
                replayssm_rawv=self.raw_v[j],
                replayssm_g=self.gates[j],
                replayssm_beta=self.betas[j],
            )
            for j, lid in enumerate(pool.layer_ids)
        }

    @property
    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.raw_k, self.raw_v, self.gates, self.betas))

    def run(self, pool, slots: torch.Tensor, counts: torch.Tensor) -> None:
        gdp_commit(pool.ssm_all, self.raw_k, self.raw_v, self.gates, self.betas, slots, counts)


def rms_norm_gated(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    group_size: int = 64,
    eps: float = 1e-5,
    norm_before_gate: bool = False,
) -> torch.Tensor:
    """Grouped RMSNormGated: `norm(x * silu(z))` when `norm_before_gate=False`, else `norm(x) * silu(z)`."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    z2 = z.reshape(-1, shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    if z2.stride(-1) != 1:
        z2 = z2.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    return _module().rms_norm_gated(x2, z2, w, group_size, float(eps), norm_before_gate).reshape(shape)
