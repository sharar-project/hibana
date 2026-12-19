# SPDX-License-Identifier: Apache-2.0
"""Calibrate NemoChonk-Nano-95B's 28 Shortcut Latent MXFP4 MoE layers (512 experts/layer) to W3.

Dequantizes each layer's OCP MXFP4 experts (`w1 [512, 4096, 384]`, `w2 [512, 768, 2048]` + UE8M0
scales), selects the lower-error codebook (`lloyd` vs `zero8` for sparse down projections), fits
per-group clipping scales on the 21-point `w3_moe.RATIOS` grid (`w3_moe.quantize`), packs to W3
(`layers.{i}.experts.w1`, `layers.{i}.experts.w2`), and merges with a calibrated trunk W3 checkpoint
(`--source`) into a unified full-model W3 checkpoint directory.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def dequant_mxfp4(packed: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """OCP MXFP4 (`[E, N, K/2]` uint8 low-nibble-first + `[E, N, K/32]` uint8 UE8M0) -> `[E, N, K]` fp32."""
    e, n, half_k = packed.shape
    lo = lut[(packed & 0x0F).to(torch.int64)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(e, n, half_k // 16, 32)
    sc = (scales.to(torch.int32) << 23).view(torch.float32)  # [E, N, K/32]
    return (vals * sc.unsqueeze(-1)).reshape(e, n, half_k * 2)


@torch.no_grad()
def fit_layer_matrix(
    packed: torch.Tensor,
    scales: torch.Tensor,
    lut: torch.Tensor,
    codebooks: list[str],
    chunk: int = 32,
) -> tuple[object, str, float]:
    """Fit `[E, N, K/2]` MXFP4 expert weights to stacked W3Weight `[E*N, K]`, picking best codebook."""
    from hibana.kernels import w3, w3_moe

    e, r, half_k = packed.shape
    k = half_k * 2

    # Fast codebook selection on a 16-expert strided probe slice
    best_cb = codebooks[0]
    if len(codebooks) > 1:
        probe_idx = torch.linspace(0, e - 1, min(16, e), dtype=torch.long)
        wp = dequant_mxfp4(packed[probe_idx].to(lut.device), scales[probe_idx].to(lut.device), lut).reshape(-1, k)
        best_err = float("inf")
        for cb in codebooks:
            codes, sc, rs = w3_moe.quantize(wp, cb)
            m = w3.pack_codes(codes, sc, rs, cb, rows_per_chunk=r)
            err = (w3.dequantize(m) - wp).square().sum().item()
            if err < best_err:
                best_err, best_cb = err, cb
            del codes, sc, rs, m
        del wp

    levels = w3._codebook(best_cb)
    planes_l, scales_l, rs_l = [], [], []
    num = den = 0.0
    for lo in range(0, e, chunk):
        hi = min(e, lo + chunk)
        w = dequant_mxfp4(packed[lo:hi].to(lut.device), scales[lo:hi].to(lut.device), lut).reshape((hi - lo) * r, k)
        codes, sc, rs = w3_moe.quantize(w, levels)
        m = w3.pack_codes(codes, sc, rs, levels, rows_per_chunk=r)
        if lo == 0:  # sample weight rel error on first chunk (fast & representative)
            num += (w3.dequantize(m) - w).square().sum().item()
            den += w.square().sum().item()
        planes_l.append(m.planes.cpu())
        scales_l.append(m.scales.cpu())
        rs_l.append(m.row_scale.cpu())
        del w, codes, sc, rs, m

    stacked = w3.W3Weight(
        torch.cat(planes_l, dim=0),
        torch.cat(scales_l, dim=0),
        torch.cat(rs_l, dim=0),
        e * r,
        k,
        levels,
        w3.lut_of(levels),
    )
    rel_err = (num / max(den, 1e-12)) ** 0.5
    return stacked, best_cb, rel_err


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, required=True, help="Calibrated trunk W3 checkpoint directory")
    ap.add_argument("--output", type=Path, required=True, help="Unified output W3 checkpoint directory")
    ap.add_argument("--chunk", type=int, default=32, help="Experts per GPU batch")
    ap.add_argument("--w1-codebooks", default="lloyd", help="Comma-separated candidate codebooks for w1")
    ap.add_argument("--w2-codebooks", default="lloyd,zero8", help="Comma-separated candidate codebooks for w2")
    args = ap.parse_args()

    from hibana import target as targets
    from hibana.model.nemochonk.config import (
        MOE_INTERMEDIATE_SIZE,
        MOE_LATENT_SIZE,
        NUM_EXPERTS,
        SUBLAYER_BLOCKS,
    )
    from hibana.weights.mistral import MistralWeights
    from hibana.weights.w3_checkpoint import FORMAT_VERSION, CalibratedWeights, save_weight

    t = targets.get("nemochonk")
    source = CalibratedWeights(args.source, revision=t.model_revision)
    if (args.output / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite existing {args.output / 'manifest.json'}")
    args.output.mkdir(parents=True, exist_ok=True)

    # Link/copy trunk+LM entries from source checkpoint
    manifest = dict(source.manifest)
    manifest["weights"] = {}
    manifest["reports"] = dict(source.manifest.get("reports", {}))
    manifest["experts_method"] = "mxfp4_scale_grid"
    for name, entry in source.weights.items():
        src = args.source / entry["file"]
        dst = args.output / entry["file"]
        if not dst.exists():
            try:
                dst.hardlink_to(src)
            except OSError:
                shutil.copyfile(src, dst)
        manifest["weights"][name] = entry

    snap = t.snapshot_dir()
    mw = MistralWeights(snap)
    all_names = mw.names()

    # Group expert shard keys by decoder block index (28 MoE blocks)
    block_keys: dict[int, list[str]] = {}
    for n in all_names:
        if n.startswith("layers.") and ".experts." in n:
            sub_idx = int(n.split(".")[1])
            blk_idx = SUBLAYER_BLOCKS[sub_idx]
            block_keys.setdefault(blk_idx, []).append(n)

    dev = torch.device("cuda")
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=dev)
    w1_cbs = [c.strip() for c in args.w1_codebooks.split(",") if c.strip()]
    w2_cbs = [c.strip() for c in args.w2_codebooks.split(",") if c.strip()]

    t0 = time.perf_counter()
    print(f"Calibrating {len(block_keys)} NemoChonk MoE layers ({NUM_EXPERTS} experts/layer) -> {args.output}", flush=True)

    for idx, blk_idx in enumerate(sorted(block_keys)):
        tl = time.perf_counter()
        keys = block_keys[blk_idx]
        w1 = torch.empty((NUM_EXPERTS, MOE_INTERMEDIATE_SIZE, MOE_LATENT_SIZE // 2), dtype=torch.uint8)
        s1 = torch.empty((NUM_EXPERTS, MOE_INTERMEDIATE_SIZE, MOE_LATENT_SIZE // 32), dtype=torch.uint8)
        w2 = torch.empty((NUM_EXPERTS, MOE_LATENT_SIZE, MOE_INTERMEDIATE_SIZE // 2), dtype=torch.uint8)
        s2 = torch.empty((NUM_EXPERTS, MOE_LATENT_SIZE, MOE_INTERMEDIATE_SIZE // 32), dtype=torch.uint8)
        for name, tensor in mw.iter_tensors(keys):
            # layers.{sub}.experts.{e}.{w1|w2}.{weight|weight_scale}
            parts = name.split(".")
            e, mat, part = int(parts[3]), parts[4], parts[5]
            if mat == "w1" and part == "weight":
                w1[e].copy_(tensor.to(torch.uint8))
            elif mat == "w1" and part == "weight_scale":
                s1[e].copy_(tensor.view(torch.uint8))
            elif mat == "w2" and part == "weight":
                w2[e].copy_(tensor.to(torch.uint8))
            elif mat == "w2" and part == "weight_scale":
                s2[e].copy_(tensor.view(torch.uint8))

        m1, cb1, err1 = fit_layer_matrix(w1, s1, lut, w1_cbs, chunk=args.chunk)
        n1 = f"layers.{blk_idx}.experts.w1"
        manifest["weights"][n1] = save_weight(args.output / f"{n1}.safetensors", m1)
        del w1, s1, m1

        m2, cb2, err2 = fit_layer_matrix(w2, s2, lut, w2_cbs, chunk=args.chunk)
        n2 = f"layers.{blk_idx}.experts.w2"
        manifest["weights"][n2] = save_weight(args.output / f"{n2}.safetensors", m2)
        del w2, s2, m2

        manifest["reports"][f"layers.{blk_idx}.experts"] = {
            "w1_cb": cb1, "w1_rel_err": round(err1, 5),
            "w2_cb": cb2, "w2_rel_err": round(err2, 5),
            "seconds": round(time.perf_counter() - tl, 1),
        }
        print(
            f"  [{idx + 1:2d}/{len(block_keys)}] layers.{blk_idx:2d}.experts | "
            f"w1({cb1}) err={err1:.4f}, w2({cb2}) err={err2:.4f} | {time.perf_counter() - tl:.1f}s (total {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    manifest["format"] = FORMAT_VERSION
    manifest["experts_seconds"] = round(time.perf_counter() - t0, 1)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    tot_gb = sum((args.output / e["file"]).stat().st_size for e in manifest["weights"].values()) / (1024**3)
    print(f"\nDONE! Full W3 checkpoint ({len(manifest['weights'])} entries, {tot_gb:.2f} GiB) in {manifest['experts_seconds']}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
