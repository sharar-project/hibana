"""Fused CUDA kernel for speculative decoding relaxed-acceptance matching (`csrc/accept_match.cu`)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from hibana.kernels.builds import load_cuda_extension

_SRC = Path(__file__).resolve().parent / "csrc" / "accept_match.cu"


@functools.cache
def _module():
    return load_cuda_extension("hibana_accept_match", _SRC)


def relaxed_accept_match(
    y: torch.Tensor,
    z: torch.Tensor,
    logits: torch.Tensor,
    relax: torch.Tensor,
) -> torch.Tensor:
    """Fused exact-or-relaxed token match `[b, k]` bool, bit-identical to PyTorch `accept_block`."""
    return _module().relaxed_accept_match(y, z, logits, relax)
