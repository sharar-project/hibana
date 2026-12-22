"""Q8G32_asym / Q8G64_sym / Q8G32_sym decode/verify GEMV & staged SM121 BF16 TC-GEMM (M <= 48)."""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from hibana.kernels.builds import load_cuda_extension

_SRC = Path(__file__).resolve().parent / "csrc" / "q8g32_asym.cu"
GROUP = 32
MAX_ROWS = 48


@functools.cache
def _module():
    return load_cuda_extension("hibana_q8g32_asym", _SRC)


@dataclass
class Q8G32Asym:
    q: torch.Tensor   # uint8 (asym) or int8 (sym) [N, K]
    sz: torch.Tensor  # float16 [N, K // 32, 2] (asym) or [N, K // grp] (sym)
    in_features: int
    sym_group: int = 0  # 0 = asym32, 32 = sym32, 64 = sym64

    @property
    def out_features(self) -> int:
        return self.q.shape[0]

    @property
    def bytes(self) -> int:
        return self.q.numel() + self.sz.numel() * 2


def pack(weight: torch.Tensor) -> Q8G32Asym:
    n, k = weight.shape
    mode = os.environ.get("HIBANA_Q8_MODE", "asym32").strip().lower()
    if mode in ("sym64", "sym32") and k % (64 if mode == "sym64" else 32) == 0:
        grp = 64 if mode == "sym64" else 32
        if not weight.is_cuda or weight.dtype != torch.bfloat16:
            raise ValueError("Q8 sym requires CUDA BF16 [N, K]")
        q, sc = _module().pack_q8_sym(weight.contiguous(), grp)
        return Q8G32Asym(q, sc, k, sym_group=grp)
    if not weight.is_cuda or weight.dtype != torch.bfloat16 or k % GROUP != 0:
        raise ValueError("Q8G32Asym requires CUDA BF16 [N, K] with K % 32 == 0")
    q, sz = _module().pack_q8g32_asym(weight.contiguous())
    return Q8G32Asym(q, sz, k, sym_group=0)


def linear(x: torch.Tensor, q8: Q8G32Asym, *, out_fp32: bool = False, out: torch.Tensor | None = None) -> torch.Tensor:
    if q8.sym_group:
        return _module().q8_sym_linear(x.contiguous(), q8.q, q8.sz, q8.sym_group, bool(out_fp32), out)
    return _module().q8g32_asym_linear(x.contiguous(), q8.q, q8.sz, bool(out_fp32), out)
