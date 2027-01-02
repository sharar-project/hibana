# SPDX-License-Identifier: Apache-2.0
"""Inkling-2-Mini's image input: the checkpoint's vision tower (`model.visual.*`, 0.59 GiB of BF16), a 23-block ViT of
width 1024 (20-pixel patches, a class token, a learned 32 x 32 position table resampled to each image, axial rotary
attention, LayerScale) and a merger turning each 2 x 2 block of patches into one embedding of the language model's
width; in its reference's BF16 arithmetic, bitwise against transformers' `Inkling2VisionModel`.

Images are not resized: one image token is a 40 x 40 pixel square of the native image, padded at the right and bottom
with -1 (on the 0-255 scale) to a whole square, as the checkpoint's `Inkling2ImageProcessor` does. What is refused
(a 400 at the API): an image over `HIBANA_VISION_MAX_PIXELS` (at most 16,777,216, the largest image the checkpoint
documents), and one too elongated for it, more image tokens than the workspace one encode reserves (a strip). The
checkpoint's 40 to 4,096 pixels per dimension is a recommendation that is not enforced: smaller images serve. Image
tokens are not rotated by position in the language model (`mrope` is False), and the checkpoint's chat template writes
the image's start and end itself (`<|content_image|>...<|end_message|>`), so `image_start` and `image_end` are None.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

PREFIX = "model.visual"
PATCH, MERGE = 20, 2
FACTOR = PATCH * MERGE  # the side, in pixels, of one image token
WIDTH, HEADS, LAYERS, MLP = 1024, 16, 23, 4096
HEAD_DIM = WIDTH // HEADS
POS_SIDE = 32
ROPE_THETA = 10_000.0
LN_EPS = 1e-5
PROJECTION, TEXT_WIDTH = 4096, 2304
VISION_BYTES = 636_512_256  # the BF16 tower and merger as loaded (0.59 GiB): the load's headroom
WORKSPACE_PER_TOKEN = 180_000  # one encode's device memory beyond its output: 156 KB measured on GB10, with headroom
MIN_PIXELS, MAX_PIXELS = 1, 16_777_216  # HIBANA_VISION_MAX_PIXELS's range; 4096 x 4096 is the largest image the checkpoint documents
TEMPORAL = 2  # temporal_patch_size in the config: the patch embedding is a Linear on one frame, so it never spans frames
IMAGE_TOKEN, IMAGE_START, IMAGE_END = 200054, None, None
MARKER = "<|unused_200054|>"  # the image part's own token; the template writes its start and end around it


def max_tokens(max_pixels: int = MAX_PIXELS) -> int:
    """The image tokens up to which one encode's workspace is reserved (`InklingVision.workspace_bytes`): the pixel
    cap's square's side of squares and two more per side. It covers the cap's square (4096 x 4096 is 10,609 tokens under
    the default cap's 10,816) and images several times more elongated (16384 x 1024 is 10,660); a strip is more, a
    16,777,216 x 1 image 419,431."""
    return (math.isqrt(max_pixels) // FACTOR + 2) ** 2


def grid(width: int, height: int, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """(rows, cols) of image tokens a `width` x `height` image becomes: its sides rounded up to 40-pixel squares;
    ValueError over the pixel cap, or with more image tokens than the workspace reserved under it (a strip)."""
    if width < 1 or height < 1:
        raise ValueError(f"an image of {width} x {height} pixels has no pixels")
    if width * height > max_pixels:
        raise ValueError(f"a {width} x {height} image is over the {max_pixels:,}-pixel cap of HIBANA_VISION_MAX_PIXELS")
    rows, cols = math.ceil(height / FACTOR), math.ceil(width / FACTOR)
    if rows * cols > max_tokens(max_pixels):
        raise ValueError(f"a {width} x {height} image is {rows * cols:,} image tokens, over the "
                         f"{max_tokens(max_pixels):,} an image may take under this pixel cap: it is too elongated")
    return rows, cols


def tokens(width: int, height: int, max_pixels: int = MAX_PIXELS) -> int:
    """The image tokens of a `width` x `height` image."""
    rows, cols = grid(width, height, max_pixels)
    return rows * cols


def preprocess(rgb: np.ndarray, max_pixels: int = MAX_PIXELS) -> tuple[torch.Tensor, int, int]:
    """An RGB [H, W, 3] uint8 image -> (squares [n, 40, 40, 3] FP32 in raster order, rows, cols), on the CPU: the image
    padded right and bottom with -1 on the 0-255 scale, then `(x - 127.5) / 127.5` in FP32, the processor's fused
    rescale and normalize with mean = std = 0.5."""
    height, width = rgb.shape[:2]
    rows, cols = grid(width, height, max_pixels)
    padded = torch.full((3, rows * FACTOR, cols * FACTOR), -1.0)
    padded[:, :height, :width] = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float()
    x = (padded - 127.5) / 127.5
    x = x.reshape(3, rows, FACTOR, cols, FACTOR).permute(1, 3, 2, 4, 0)  # [rows, cols, 40, 40, 3]
    return x.flatten(0, 1), rows, cols


def _patch_coords(n: int, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(row, col) of each of the `n` = rows * cols * 4 patches in 2 x 2-block order."""
    within = torch.arange(n)
    blocks_w = cols // MERGE
    row = (within // (MERGE * MERGE * blocks_w)) * MERGE + (within // MERGE) % MERGE
    col = ((within // (MERGE * MERGE)) % blocks_w) * MERGE + within % MERGE
    return row, col


def _axis_taps(index: torch.Tensor, size: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear taps into a `POS_SIDE` table and their weights for `index` on an axis of length `size`, half-pixel
    centres and edges clamped (`F.interpolate(align_corners=False)`), the reference's arithmetic in FP32."""
    src = (index.to(torch.float32) + 0.5) * POS_SIDE / size - 0.5
    floor = torch.floor(src)
    offsets = torch.arange(2)
    taps = (floor.long()[:, None] + offsets).clamp(0, POS_SIDE - 1)
    distance = (src[:, None] - floor[:, None] - offsets).abs()
    return taps, (1 - distance).clamp(min=0)


def _cos_sin(position_ids: torch.Tensor, inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Axial rotary tables [N, head_dim] FP32: the column then the row frequencies, each repeated for one
    interleaved channel pair (`Inkling2VisionRotaryEmbedding`)."""
    freqs = position_ids[..., None].float() * inv_freq.to(position_ids.device, torch.float)
    cos, sin = freqs.cos(), freqs.sin()
    return (torch.cat([cos[:, 1], cos[:, 0]], dim=-1).repeat_interleave(2, dim=-1),
            torch.cat([sin[:, 1], sin[:, 0]], dim=-1).repeat_interleave(2, dim=-1))


def rotate_pairwise(x: torch.Tensor) -> torch.Tensor:
    """Each interleaved channel pair `(x1, x2)` as `(-x2, x1)`."""
    x = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


def _rotary(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor,
            sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """q, k [N, heads, head_dim] rotated by [N, head_dim] tables in FP32, back in their dtype."""
    dtype = q.dtype
    q, k, cos, sin = q.float(), k.float(), cos.unsqueeze(-2), sin.unsqueeze(-2)
    return ((q * cos) + (rotate_pairwise(q) * sin)).to(dtype), ((k * cos) + (rotate_pairwise(k) * sin)).to(dtype)


class InklingVision:
    """The tower and merger on the device (engine/contracts.VisionEncoder), the reference's BF16 arithmetic."""

    image_token, image_start, image_end, marker, mrope = IMAGE_TOKEN, IMAGE_START, IMAGE_END, MARKER, False

    def __init__(self, w, device: torch.device, max_pixels: int = MAX_PIXELS):
        def get(name: str) -> torch.Tensor:
            return w.get(f"{PREFIX}.{name}").to(device)

        if not MIN_PIXELS <= max_pixels <= MAX_PIXELS:  # as the Qwen tower does
            raise ValueError(f"the pixel cap must be in [{MIN_PIXELS:,}, {MAX_PIXELS:,}]")
        self.device, self.max_pixels = device, max_pixels
        # part of every image's digest: a prefix encoded under other preprocessing is never resumed
        self.identity = (f"inkling2 vit: native 40x40 squares padded with -1, (x - 127.5) / 127.5 fp32, pixels up to "
                         f"{max_pixels}, 2x2-block patch order\n").encode()
        self.patch_w = get("backbone.embeddings.patch_embedding.weight")  # Linear 1200 -> 1024, no bias
        if self.patch_w.shape != (WIDTH, 3 * PATCH * PATCH):  # a Linear on one frame's square: `temporal_patch_size` never enters it
            raise ValueError(f"unexpected patch embedding {tuple(self.patch_w.shape)}")
        self.pos = get("backbone.embeddings.position_embedding").view(POS_SIDE * POS_SIDE, WIDTH)
        self.cls = get("backbone.embeddings.class_embedding") + get("backbone.embeddings.cls_position_embedding")
        self.ln_w, self.ln_b = get("backbone.ln_pre.weight"), get("backbone.ln_pre.bias")
        self.layers = []
        for i in range(LAYERS):
            p = f"backbone.layers.{i}"
            self.layers.append((get(f"{p}.ln_1.weight"), get(f"{p}.ln_1.bias"),
                                get(f"{p}.self_attn.q_proj.weight"), get(f"{p}.self_attn.q_proj.bias"),
                                get(f"{p}.self_attn.k_proj.weight"), get(f"{p}.self_attn.k_proj.bias"),
                                get(f"{p}.self_attn.v_proj.weight"), get(f"{p}.self_attn.v_proj.bias"),
                                get(f"{p}.self_attn.out_proj.weight"), get(f"{p}.self_attn.out_proj.bias"),
                                get(f"{p}.ls_1.gamma"), get(f"{p}.ln_2.weight"), get(f"{p}.ln_2.bias"),
                                get(f"{p}.mlp.c_fc.weight"), get(f"{p}.mlp.c_fc.bias"),
                                get(f"{p}.mlp.c_proj.weight"), get(f"{p}.mlp.c_proj.bias"), get(f"{p}.ls_2.gamma")))
        self.proj_in, self.proj_out = get("proj_in.weight"), get("proj_out.weight")
        if self.proj_out.shape != (TEXT_WIDTH, PROJECTION):
            raise ValueError(f"the merger makes {self.proj_out.shape[0]}-wide embeddings, not {TEXT_WIDTH}")
        # the rotary frequencies as the reference computes them, in FP32 on the CPU
        self.inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM // 2, 2, dtype=torch.float) / (HEAD_DIM // 2)))
        self.inv_freq = self.inv_freq.to(torch.bfloat16).float()  # the reference's BF16 buffer, read in FP32
        self.hidden = TEXT_WIDTH
        # the cap's largest image: a side of isqrt(cap) pixels rounds up to squares, and a long thin image to a few more
        # (the `max_tokens` an image may have, which `grid` refuses beyond)
        self.max_tokens = max_tokens(max_pixels)
        self.workspace_bytes = self.max_tokens * WORKSPACE_PER_TOKEN

    @property
    def bytes(self) -> int:
        tensors = [self.patch_w, self.pos, self.cls, self.ln_w, self.ln_b, self.proj_in, self.proj_out,
                   *(t for layer in self.layers for t in layer)]
        return sum(t.numel() * t.element_size() for t in tensors)

    def grid(self, width: int, height: int) -> tuple[int, int]:
        """(rows, cols) of embeddings a `width` x `height` image becomes."""
        return grid(width, height, self.max_pixels)

    def tokens(self, width: int, height: int) -> int:
        """The embeddings of a `width` x `height` image; ValueError over the pixel cap (`vision_max_pixels` at load), or
        with more image tokens than the workspace reserved under it."""
        return tokens(width, height, self.max_pixels)

    def preprocess(self, rgb: np.ndarray) -> tuple[torch.Tensor, int, int]:
        return preprocess(rgb, self.max_pixels)

    def _positions(self, rows: int, cols: int) -> torch.Tensor:
        """The position table resampled to the grid's patches (bilinear, half-pixel centres, edges clamped): the four
        taps' products summed in FP32, then BF16, as the reference does."""
        gh, gw = rows * MERGE, cols * MERGE  # the patch grid: the position table resamples to the patches
        n = gh * gw
        row, col = _patch_coords(n, gh, gw)
        h_taps, h_w = _axis_taps(row, torch.full((n,), gh))
        w_taps, w_w = _axis_taps(col, torch.full((n,), gw))
        indices = (h_taps[:, :, None] * POS_SIDE + w_taps[:, None, :]).reshape(n, 4).to(self.device)
        weights = (h_w[:, :, None] * w_w[:, None, :]).reshape(n, 4).to(self.device)
        return (self.pos[indices] * weights[:, :, None]).sum(1).to(torch.bfloat16)

    @torch.inference_mode()
    def encode(self, pixels) -> torch.Tensor:
        """`preprocess`'s (squares, rows, cols) -> [rows * cols, hidden] BF16 embeddings in raster order: the class
        token in front of the patches, 23 blocks of pre-LayerNorm attention and MLP with LayerScale, the class token
        dropped, and the merger on each 2 x 2 block."""
        squares, rows, cols = pixels
        n = squares.shape[0]
        patches = (squares.to(self.device, torch.bfloat16).reshape(-1, MERGE, PATCH, MERGE, PATCH, 3).transpose(2, 3)
                   .reshape(n * MERGE * MERGE, -1))
        hidden = torch.empty(n * 4 + 1, WIDTH, dtype=torch.bfloat16, device=self.device)
        hidden[0] = self.cls
        hidden[1:] = F.linear(patches, self.patch_w) + self._positions(rows, cols)
        hidden = F.layer_norm(hidden, (WIDTH,), self.ln_w, self.ln_b, LN_EPS)
        patch_rows, patch_cols = _patch_coords(n * MERGE * MERGE, rows * MERGE, cols * MERGE)
        position_ids = torch.zeros(hidden.shape[0], 2, dtype=torch.long)
        position_ids[1:, 0], position_ids[1:, 1] = patch_rows + 1, patch_cols + 1
        cos, sin = _cos_sin(position_ids.to(self.device), self.inv_freq)
        length = hidden.shape[0]
        for (ln1w, ln1b, qw, qb, kw, kb, vw, vb, ow, ob, l1, ln2w, ln2b, f1w, f1b, f2w, f2b, l2) in self.layers:
            x = F.layer_norm(hidden, (WIDTH,), ln1w, ln1b, LN_EPS)
            q = F.linear(x, qw, qb).view(length, HEADS, HEAD_DIM)
            k = F.linear(x, kw, kb).view(length, HEADS, HEAD_DIM)
            v = F.linear(x, vw, vb).view(length, HEADS, HEAD_DIM)
            q, k = _rotary(q, k, cos, sin)
            a = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                               v.transpose(0, 1)[None])
            hidden = hidden + l1 * F.linear(a[0].transpose(0, 1).reshape(length, WIDTH), ow, ob)
            m = F.linear(F.gelu(F.linear(F.layer_norm(hidden, (WIDTH,), ln2w, ln2b, LN_EPS), f1w, f1b)), f2w, f2b)
            hidden = hidden + l2 * m
        return F.linear(F.gelu(F.linear(hidden[1:].reshape(n, WIDTH * MERGE * MERGE), self.proj_in)), self.proj_out)


def load(w, device: torch.device, cfg: dict, max_pixels: int, log=print) -> InklingVision:
    """The tower and merger of an Inkling-2 checkpoint, its config checked against this module's constants."""
    v = cfg.get("vision_config") or {}
    expected = {"num_hidden_layers": (v.get("num_hidden_layers"), LAYERS), "hidden_size": (v.get("hidden_size"), WIDTH),
                "num_attention_heads": (v.get("num_attention_heads"), HEADS),
                "mlp_ratio": (v.get("mlp_ratio"), MLP / WIDTH),
                "native_patch_size": (v.get("native_patch_size"), PATCH),
                "temporal_patch_size": (v.get("temporal_patch_size"), TEMPORAL),
                "adapter_merge_size": (v.get("adapter_merge_size"), MERGE),
                "posemb_grid_size": (v.get("posemb_grid_size"), POS_SIDE),
                "layer_norm_eps": (v.get("layer_norm_eps"), LN_EPS),
                "projection_hidden_dim": (v.get("projection_hidden_dim"), PROJECTION),
                "projector_bias": (v.get("projector_bias"), False),
                "text_hidden_size": (v.get("text_hidden_size"), TEXT_WIDTH)}
    wrong = {k: got for k, (got, want) in expected.items() if got != want}
    if wrong:
        raise ValueError(f"unexpected vision config: {wrong}")
    vision = InklingVision(w, device, max_pixels)
    if log:
        log(f"  vision: Inkling ViT and merger ({vision.bytes / 2**30:.2f} GiB), images up to {max_pixels:,} pixels "
        f"and {vision.max_tokens:,} image tokens")
    return vision
