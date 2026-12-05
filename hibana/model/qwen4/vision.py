# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B's image input: the Qwen3-VL vision tower of `model/qwen_vision.py` in its reference's exact BF16
arithmetic (bitwise against transformers' `Qwen4ExpVisionModel` on the pinned checkpoint).

The checkpoint's tower has the Qwen3.8 tower's shape (27 blocks of width 1152, a 48 x 48 position table, a 2 x 2
merger) and shares `qwen_vision`'s preprocessing, grid and encoder protocol, but `QwenVision`'s arithmetic is the FP32
reference's: FP32 rotary frequencies, the patch embedding's temporal kernel folded into one linear. Served in BF16 the
reference rounds elsewhere, and there the differences grow through the 27 blocks: on six test images `QwenVision`
reaches a cosine of only 0.48 to it (0.58 in absolute value). This module keeps the reference's rounding: the Conv3d
patch embedding over the frame in both temporal slices, the position table's four taps summed in FP32 with a true
tensor division, rotary angles in FP32 from the reference's BF16 frequency buffer (BF16 angles cost a cosine of 0.36
on a 1520 x 400 image), and the merger's erf GELU. Patches stay in spatial-merge-block order (`qwen_vision.preprocess`).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hibana.model import qwen_vision

PATCH, MERGE, TEMPORAL = qwen_vision.PATCH, qwen_vision.MERGE, qwen_vision.TEMPORAL
WIDTH, HEADS, LAYERS, HEAD_DIM, LN_EPS, ROPE_THETA = qwen_vision.WIDTH, qwen_vision.HEADS, qwen_vision.LAYERS, qwen_vision.HEAD_DIM, qwen_vision.LN_EPS, qwen_vision.ROPE_THETA
POS_SIDE = qwen_vision.POS_SIDE
PREFIX = qwen_vision.PREFIX
VISION_BYTES = qwen_vision.VISION_BYTES  # 857 MiB as loaded: the load's headroom, as the Qwen3.8 tower's
WORKSPACE_PER_PATCH = 48_000  # one encode's device memory beyond its output: 38 KB measured on GB10 at the cap, with headroom


class Qwen4Vision(qwen_vision.QwenVision):
    """`qwen_vision.QwenVision`'s interface (engine/contracts.VisionEncoder), the reference's arithmetic."""

    def __init__(self, w, device: torch.device, max_pixels: int = qwen_vision.MAX_PIXELS):
        super().__init__(w, device, max_pixels)
        self.identity = self.identity.rstrip(b"\n") + b", reference bf16 tower (qwen4)\n"
        def get(name: str) -> torch.Tensor:
            return w.get(f"{PREFIX}.{name}").to(device)

        conv = get("patch_embed.proj.weight")  # the reference's Conv3d [1152, 3, 2, 16, 16], kept as it is
        if conv.shape != (WIDTH, 3, TEMPORAL, PATCH, PATCH):
            raise ValueError(f"unexpected patch embedding {tuple(conv.shape)}")
        self.conv, self.conv_b = conv, get("patch_embed.proj.bias")
        self.pos = get("pos_embed.weight").reshape(POS_SIDE, POS_SIDE, WIDTH).float()
        # The reference's rotary buffer is cast to BF16 with the model and read in FP32: BF16-rounded frequencies, FP32 angles
        self.workspace_bytes = (max_pixels // PATCH**2) * WORKSPACE_PER_PATCH  # the eager blocks' FP32 temporaries
        self.inv_freq = (1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM // 2, 2, dtype=torch.float32, device=device)
                                              / (HEAD_DIM // 2)))).to(torch.bfloat16).float()

    @property
    def bytes(self) -> int:
        tensors = [self.conv, self.conv_b, self.pos, *self.merger, *(t for b in self.blocks for t in b)]
        return sum(t.numel() * t.element_size() for t in tensors)

    def _positions(self, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        """The position table at each patch's (row, col): bilinear, corners aligned, four taps summed in FP32 with a
        true tensor division (a Python-int divisor multiplies by the FP32 reciprocal and rounds twice)."""
        side = POS_SIDE

        def taps(idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            src = (idx.float() * (side - 1)) / torch.tensor(max(int(idx.max()), 1), device=idx.device)  # size - 1 (1 for a one-patch axis)
            floor = src.floor().long()
            return (torch.stack([floor, (floor + 1).clamp(max=side - 1)], dim=1),
                    torch.stack([1 - (src - floor), (src - floor).clamp(max=1.0)], dim=1))

        ht, hw = taps(rows)
        wt, ww = taps(cols)
        idx = (ht[:, :, None] * side + wt[:, None, :]).reshape(-1, 4)
        weights = (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)
        table = self.pos.flatten(0, 1)
        out = table[idx[:, 0]] * weights[:, :1]  # tap by tap: a [n, 4, 1152] FP32 product took 1.2 GiB at the cap
        for k in range(1, 4):
            out += table[idx[:, k]] * weights[:, k:k + 1]
        return out.to(torch.bfloat16)

    def _cos_sin(self, rows: torch.Tensor, cols: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Axial rotary tables [n, head_dim] in FP32: 18 row frequencies then 18 column frequencies, the whole head."""
        freqs = (torch.stack([rows, cols], dim=-1)[..., None].float() * self.inv_freq).flatten(1)  # [n, 36]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    @staticmethod
    def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """[1, heads, n, d]: FP32 products under FP32 tables, BF16 result, half-turned pairs over the whole head; 8,192
        patches at a time (the FP32 temporaries of a whole 65,536-patch image took 1.5 GiB)."""
        n = x.shape[2]
        out = torch.empty_like(x)
        half = x.shape[-1] // 2
        for a in range(0, n, 8192):
            b = min(a + 8192, n)
            f = x[..., a:b, :].float()
            rot = torch.cat((-f[..., half:], f[..., :half]), dim=-1)
            out[..., a:b, :] = (f * cos[None, None, a:b] + rot * sin[None, None, a:b]).to(x.dtype)
        return out

    @staticmethod
    def _blocks(patches: torch.Tensor, conv, conv_b, pos: torch.Tensor, cos, sin, blocks, device):
        """The patch embedding and the 27 blocks over `patches` [n, 3, 2, 16, 16] BF16, under the position table `pos`
        and the rotary tables -> [n, 1152]."""
        h = F.conv3d(patches.to(device), conv, conv_b).reshape(-1, WIDTH) + pos
        n, d = h.shape[0], HEAD_DIM
        for n1w, n1b, qkv_w, qkv_b, proj_w, proj_b, n2w, n2b, fc1_w, fc1_b, fc2_w, fc2_b in blocks:
            qkv = F.linear(F.layer_norm(h, (WIDTH,), n1w, n1b, LN_EPS), qkv_w, qkv_b).view(n, 3, HEADS, d)
            q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in qkv.permute(1, 0, 2, 3).unbind(0))
            q, k = Qwen4Vision._rope(q, cos, sin), Qwen4Vision._rope(k, cos, sin)
            a = F.scaled_dot_product_attention(q, k, v)
            h = h + F.linear(a[0].transpose(0, 1).reshape(n, WIDTH), proj_w, proj_b)
            h = h + F.linear(F.gelu(F.linear(F.layer_norm(h, (WIDTH,), n2w, n2b, LN_EPS), fc1_w, fc1_b),
                                    approximate="tanh"), fc2_w, fc2_b)
        return h

    def _merge(self, h: torch.Tensor) -> torch.Tensor:
        """LayerNorm(1152) a patch -> each 2 x 2 block's 4608 -> fc1 -> erf GELU -> fc2."""
        n = F.layer_norm(h, (WIDTH,), self.merger[0], self.merger[1], LN_EPS).view(-1, WIDTH * MERGE * MERGE)
        return F.linear(F.gelu(F.linear(n, self.merger[2], self.merger[3])), self.merger[4], self.merger[5])

    @staticmethod
    def _patches(patches: torch.Tensor) -> torch.Tensor:
        """One frame's patches [n, 3 * 16 * 16] (block order) -> the Conv3d's [n, 3, 2, 16, 16]: the frame in both
        temporal slices, as its processor fills them."""
        frame = patches.view(-1, 3, PATCH, PATCH)
        return torch.stack((frame, frame), dim=2).contiguous()

    @torch.inference_mode()
    def encode(self, pixels) -> torch.Tensor:
        """`preprocess`'s (patches, rows, cols) -> [rows * cols / 4, hidden] BF16 embeddings in block order."""
        patches, gh, gw = pixels
        n = patches.shape[0]
        rows, cols = self._block_coords(gh, gw)
        h = self._blocks(self._patches(patches).to(self.device, torch.bfloat16), self.conv, self.conv_b,
                         self._positions(rows, cols), *self._cos_sin(rows, cols), self.blocks, self.device)
        return self._merge(h)


def load(w, device: torch.device, cfg: dict, max_pixels: int, log=print) -> Qwen4Vision:
    """`qwen_vision.load`: the checkpoint's vision config against the tower's constants, then the tower."""
    v = cfg.get("vision_config") or {}
    expected = {"depth": (v.get("depth"), LAYERS), "hidden_size": (v.get("hidden_size"), WIDTH),
                "num_heads": (v.get("num_heads"), HEADS), "intermediate_size": (v.get("intermediate_size"), qwen_vision.MLP),
                "patch_size": (v.get("patch_size"), PATCH), "spatial_merge_size": (v.get("spatial_merge_size"), MERGE),
                "temporal_patch_size": (v.get("temporal_patch_size"), TEMPORAL),
                "num_position_embeddings": (v.get("num_position_embeddings"), POS_SIDE ** 2),
                "deepstack_visual_indexes": (v.get("deepstack_visual_indexes"), []),
                "image_token_id": (cfg.get("image_token_id"), qwen_vision.IMAGE_TOKEN),
                "vision_start_token_id": (cfg.get("vision_start_token_id"), qwen_vision.IMAGE_START),
                "vision_end_token_id": (cfg.get("vision_end_token_id"), qwen_vision.IMAGE_END)}
    wrong = {k: got for k, (got, want) in expected.items() if got != want}
    if wrong:
        raise ValueError(f"unexpected vision config: {wrong}")
    vision = Qwen4Vision(w, device, max_pixels)
    if vision.hidden != cfg["text_config"]["hidden_size"]:
        raise ValueError(f"the merger makes {vision.hidden}-wide embeddings for a {cfg['text_config']['hidden_size']}-wide model")
    if log:
        log(f"  vision: Qwen ViT and merger, the reference's BF16 arithmetic ({vision.bytes / 2**30:.2f} GiB), "
            f"images up to {max_pixels:,} pixels")
    return vision
