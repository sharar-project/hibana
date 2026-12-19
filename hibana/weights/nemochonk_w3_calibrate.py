# SPDX-License-Identifier: Apache-2.0
"""GPTQ 3-bit decode calibration for NemoChonk-Nano-95B trunk & LM head projections.

Fits all 201 decode-hot aligned `[N, K]` matrices (`N % 128 == 0`, `K % 128 == 0`) using
activation covariances `H = sum(x^T x)` collected on the exact serving path from on-policy
samples (e.g. `shadowpa0327/NemoChonk-Nano-QAD-SelfOutputs`):
  - 32 GDP layers: `layers.{i}.mixer.qkvz` [18432, 3072], `layers.{i}.mixer.out` [3072, 1536]
  - 8 Sparse MQA layers: `layers.{i}.mixer.wqkv` [4608, 3072], `layers.{i}.mixer.wo` [3072, 4096]
  - 4 Dense Clamped-ReLU^2 FFNs: `layers.{i}.ffn.w1` [12288, 3072], `layers.{i}.ffn.w2` [3072, 12288]
  - 28 Shortcut MoE fixed: `layers.{i}.moe.routed_down` [768, 3072], `layers.{i}.moe.routed_up` [3072, 768],
                           `layers.{i}.shared_experts.w1` [4096, 3072], `layers.{i}.shared_experts.w2` [3072, 4096]
  - 1 LM head: `output` [262144, 3072]

Outputs a standard Hibana W3 checkpoint directory (`manifest.json` + `<name>.safetensors`).
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import re
import time
from pathlib import Path

import torch


def _add_cov(matrices: dict[str, torch.Tensor], rows: dict[str, int], probes: dict[str, list[torch.Tensor]],
             name: str, x: torch.Tensor, is_probe: bool) -> None:
    flat = x.reshape(-1, x.shape[-1])
    if flat.shape[0] == 0:
        return
    if is_probe:
        step = max(1, flat.shape[0] // 32)
        probes.setdefault(name, []).append(flat[::step][:32].to(torch.bfloat16).cpu())
        return
    f32 = flat.float()
    if name not in matrices:
        matrices[name] = torch.zeros((f32.shape[1], f32.shape[1]), dtype=torch.float32, device=f32.device)
        rows[name] = 0
    matrices[name].addmm_(f32.T, f32)
    rows[name] += int(f32.shape[0])


def _rel_errors_w3(weight: torch.Tensor, w3w, h: torch.Tensor, probe_t: torch.Tensor | None) -> dict:
    from hibana.kernels import w3
    n = weight.shape[0]
    p = probe_t.to(device=weight.device, dtype=torch.float32) if (probe_t is not None and probe_t.shape[0] > 0) else None
    w_sq = d_sq = num = den = p_num = p_den = 0.0
    for r in range(0, n, 16384):
        e = min(n, r + 16384)
        sub = w3.W3Weight(w3w.planes[r // 32 : e // 32], w3w.scales[r // 32 : e // 32], w3w.row_scale[r:e],
                          e - r, w3w.in_features, w3w.codebook, w3w.lut)
        ws = weight[r:e].float()
        ds = w3.dequantize(sub) - ws
        w_sq += float(ws.square().sum())
        d_sq += float(ds.square().sum())
        num += float(((ds @ h) * ds).sum())
        den += float(((ws @ h) * ws).sum())
        if p is not None:
            p_num += float((p @ ds.T).square().sum())
            p_den += float((p @ ws.T).square().sum())
    out = {"weight": round((d_sq / max(w_sq, 1e-12)) ** 0.5, 5), "output_cov": round(num / max(den, 1e-12), 5)}
    if p is not None:
        out["output_probe"] = round(p_num / max(p_den, 1e-12), 5)
    return out


def _collect_targets(model) -> list[tuple[str, Callable[[], torch.Tensor]]]:
    """Return `(name, get_weight_fn)` for all 201 aligned decode-hot NemoChonk trunk + LM matrices."""
    from hibana.model.nemochonk.attention import NemoChonkAttention
    from hibana.model.nemochonk.gdp import NemoChonkGdp

    items: list[tuple[str, Callable[[], torch.Tensor]]] = []
    for i, blk in enumerate(model.layers):
        if isinstance(blk.mixer, NemoChonkGdp):
            m = blk.mixer
            items.append((f"layers.{i}.mixer.qkvz", lambda m=m: torch.cat([m.qkv_weight.data, m.z_weight.data], dim=0)))
            items.append((f"layers.{i}.mixer.out", lambda m=m: m.out_weight.data))
        elif isinstance(blk.mixer, NemoChonkAttention):
            m = blk.mixer
            items.append((f"layers.{i}.mixer.wqkv", lambda m=m: m.wqkv.dequantize()))
            items.append((f"layers.{i}.mixer.wo", lambda m=m: m.wo.dequantize()))
        if blk.dense_ffn is not None:
            f = blk.dense_ffn
            items.append((f"layers.{i}.ffn.w1", lambda f=f: f.w1.dequantize()))
            items.append((f"layers.{i}.ffn.w2", lambda f=f: f.w2.dequantize()))
        if blk.shortcut_moe is not None:
            s = blk.shortcut_moe
            items.append((f"layers.{i}.moe.routed_down", lambda s=s: s.routed_expert_down_proj.data))
            items.append((f"layers.{i}.moe.routed_up", lambda s=s: s.routed_expert_up_proj.data))
            items.append((f"layers.{i}.shared_experts.w1", lambda s=s: s.shared_experts.w1.dequantize()))
            items.append((f"layers.{i}.shared_experts.w2", lambda s=s: s.shared_experts.w2.dequantize()))
    if model.output_weight is not None:
        items.append(("output", lambda: model.output_weight.data))
    elif model.lm_head is not None:
        items.append(("output", lambda: model.lm_head.dequantize()))
    return items


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", type=Path, required=True, help="JSON list of {'ids': [...]} calibration samples")
    ap.add_argument("--probes", type=Path, default=None, help="Optional JSON list of held-out probe samples")
    ap.add_argument("--output", type=Path, required=True, help="Output W3 checkpoint directory")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of calibration samples (0 = all)")
    ap.add_argument("--damping", type=float, default=0.01)
    ap.add_argument("--codebook", default="lloyd")
    ap.add_argument("--exclude", default="", help="Regex of projection names to skip")
    args = ap.parse_args()

    from hibana import target as targets
    from hibana.engine.config import current, install
    from hibana.engine.executor import Executor
    from hibana.engine.sampler import SamplingParams
    from hibana.kernels import w3
    from hibana.kernels.gdp import rms_norm_gated
    from hibana.kernels.mxfp8 import Mxfp8Linear, clamped_relu2
    from hibana.model.nemochonk.attention import NemoChonkAttention
    from hibana.model.nemochonk.gdp import NemoChonkGdp
    from hibana.model.nemochonk.moe import NemoChonkDenseFfn, NemoChonkShortcutMoe
    from hibana.weights.w3_calibration import quantize
    from hibana.weights.w3_checkpoint import FORMAT_VERSION, save_weight, sha256

    if (args.output / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite existing {args.output / 'manifest.json'}")
    args.output.mkdir(parents=True, exist_ok=True)

    cal_raw = json.loads(args.samples.read_text())
    if args.limit > 0:
        cal_raw = cal_raw[: args.limit]
    cal_seqs = [list(x["ids"]) if isinstance(x, dict) else list(x) for x in cal_raw]
    probe_seqs = []
    if args.probes is not None and args.probes.exists():
        probe_seqs = [list(x["ids"]) if isinstance(x, dict) else list(x) for x in json.loads(args.probes.read_text())]

    # Load NemoChonk with exact BF16 trunk & LM head (zero NF12/FP8 loss on source weights!)
    install(current().replace(
        target="nemochonk", nemochonk_trunk="bf16", nemochonk_lm_head="bf16",
        w3_decode=False, w3_checkpoint=None, ssd=False,
    ))
    t = targets.get("nemochonk")
    snap = t.snapshot_dir()
    t0 = time.perf_counter()
    model = targets.load_model(t, snap, log=print)
    ex = Executor(model, num_pages=4096, num_slots=2, max_batch=1, max_context=4096, use_cache=False, log=print)

    skip = re.compile(args.exclude) if args.exclude else None
    all_targets = [(n, fn) for n, fn in _collect_targets(model) if not (skip and skip.search(n))]
    want = {n for n, _ in all_targets}
    print(f"Calibrating {len(all_targets)} matrices on {len(cal_seqs)} samples ({sum(map(len, cal_seqs)):,} tok) + {len(probe_seqs)} held-out probes", flush=True)

    # Map module ids -> projection names for fast non-intrusive hooks
    gdp_map = {id(blk.mixer): i for i, blk in enumerate(model.layers) if isinstance(blk.mixer, NemoChonkGdp)}
    mxfp8_map: dict[int, str] = {}
    ffn_map: dict[int, str] = {}
    moe_map: dict[int, int] = {}
    for i, blk in enumerate(model.layers):
        if isinstance(blk.mixer, NemoChonkAttention):
            mxfp8_map[id(blk.mixer.wqkv)] = f"layers.{i}.mixer.wqkv"
            mxfp8_map[id(blk.mixer.wo)] = f"layers.{i}.mixer.wo"
        if blk.dense_ffn is not None:
            ffn_map[id(blk.dense_ffn)] = f"layers.{i}.ffn"
        if blk.shortcut_moe is not None:
            moe_map[id(blk.shortcut_moe)] = i
            ffn_map[id(blk.shortcut_moe.shared_experts)] = f"layers.{i}.shared_experts"

    matrices: dict[str, torch.Tensor] = {}
    rows: dict[str, int] = {}
    probes: dict[str, list[torch.Tensor]] = {}
    state = {"is_probe": False}

    # Disable block prequantize during capture so every projection sees exact BF16 inputs
    orig_mq = [blk._mixer_can_quantize for blk in model.layers]
    orig_fq = [blk._ffn_can_quantize for blk in model.layers]
    for blk in model.layers:
        blk._mixer_can_quantize = lambda _t: False
        blk._ffn_can_quantize = lambda _t: False

    orig_gdp_prefill = NemoChonkGdp.prefill
    orig_gdp_finish = NemoChonkGdp._finish
    orig_mxfp8_call = Mxfp8Linear.__call__
    orig_ffn_fwd = NemoChonkDenseFfn.forward
    orig_moe_lp = NemoChonkShortcutMoe._linear_proj

    def hooked_gdp_prefill(self_g, x, ctx=None, *, prequantized=None):
        li = gdp_map.get(id(self_g))
        if li is not None:
            nm = f"layers.{li}.mixer.qkvz"
            if nm in want:
                _add_cov(matrices, rows, probes, nm, x, state["is_probe"])
        return orig_gdp_prefill(self_g, x, ctx, prequantized=prequantized)

    def hooked_gdp_finish(self_g, core, z, t_len):
        li = gdp_map.get(id(self_g))
        if li is not None:
            nm = f"layers.{li}.mixer.out"
            if nm in want:
                gated = rms_norm_gated(core.reshape(t_len, self_g.output_dim), z, self_g.o_norm_weight,
                                       group_size=self_g.head_v_dim, eps=self_g.eps, norm_before_gate=False)
                _add_cov(matrices, rows, probes, nm, gated, state["is_probe"])
                return torch.nn.functional.linear(gated, self_g.out_weight)
        return orig_gdp_finish(self_g, core, z, t_len)

    def hooked_mxfp8_call(self_m, x, *a, **kw):
        nm = mxfp8_map.get(id(self_m))
        if nm is not None and nm in want:
            _add_cov(matrices, rows, probes, nm, x, state["is_probe"])
        return orig_mxfp8_call(self_m, x, *a, **kw)

    def hooked_ffn_fwd(self_f, x, prequantized=None):
        pref = ffn_map.get(id(self_f))
        if pref is not None and x is not None and x.shape[0] > 0:
            n1, n2 = f"{pref}.w1", f"{pref}.w2"
            if n1 in want:
                _add_cov(matrices, rows, probes, n1, x, state["is_probe"])
            h = self_f.w1(x)
            act = clamped_relu2(h, clamp_scale=self_f.clamp_scale)
            if n2 in want:
                _add_cov(matrices, rows, probes, n2, act, state["is_probe"])
            return self_f.w2(act)
        return orig_ffn_fwd(self_f, x, prequantized=prequantized)

    def hooked_moe_lp(self_s, x, fp8_lin, nf12_w, bf16_w, w3_w=None):
        li = moe_map.get(id(self_s))
        if li is not None and bf16_w is not None:
            if bf16_w is self_s.routed_expert_down_proj:
                nm = f"layers.{li}.moe.routed_down"
            elif bf16_w is self_s.routed_expert_up_proj:
                nm = f"layers.{li}.moe.routed_up"
            else:
                nm = None
            if nm is not None and nm in want:
                _add_cov(matrices, rows, probes, nm, x, state["is_probe"])
        return orig_moe_lp(self_s, x, fp8_lin, nf12_w, bf16_w, w3_w)

    NemoChonkGdp.prefill = hooked_gdp_prefill
    NemoChonkGdp._finish = hooked_gdp_finish
    Mxfp8Linear.__call__ = hooked_mxfp8_call
    NemoChonkDenseFfn.forward = hooked_ffn_fwd
    NemoChonkShortcutMoe._linear_proj = hooked_moe_lp

    t_cap = time.perf_counter()
    try:
        def run_seq(ids_list: list[int], is_probe: bool) -> None:
            state["is_probe"] = is_probe
            req = ex.admit(ids_list, SamplingParams(max_new_tokens=1, temperature=0.0))
            try:
                batch = ex._prepare_single_prefill(req, len(ids_list))
                out = model.forward(batch.ids, batch.context)
                if "output" in want:
                    _add_cov(matrices, rows, probes, "output", out["norm"], is_probe)
                ex._finish_single_prefill(batch, out)
            finally:
                ex.release(req)
                ex.flush_cache()

        for i, seq in enumerate(cal_seqs):
            run_seq(seq, is_probe=False)
            if (i + 1) % 32 == 0 or (i + 1) == len(cal_seqs):
                print(f"  captured cal {i + 1}/{len(cal_seqs)} ({time.perf_counter() - t_cap:.1f}s)", flush=True)
        for i, seq in enumerate(probe_seqs):
            run_seq(seq, is_probe=True)
        if probe_seqs:
            print(f"  captured {len(probe_seqs)} held-out probes ({time.perf_counter() - t_cap:.1f}s)", flush=True)
    finally:
        NemoChonkGdp.prefill = orig_gdp_prefill
        NemoChonkGdp._finish = orig_gdp_finish
        Mxfp8Linear.__call__ = orig_mxfp8_call
        NemoChonkDenseFfn.forward = orig_ffn_fwd
        NemoChonkShortcutMoe._linear_proj = orig_moe_lp
        for blk, mq, fq in zip(model.layers, orig_mq, orig_fq):
            blk._mixer_can_quantize = mq
            blk._ffn_can_quantize = fq

    torch.cuda.synchronize()
    cap_secs = time.perf_counter() - t_cap
    print(f"Capture done in {cap_secs:.1f}s ({len(matrices)} covariances). Starting GPTQ fit...", flush=True)

    # Free KV/state pools before GPTQ fit to maximize GPU memory headroom
    ex = None
    torch.cuda.empty_cache()

    manifest = {
        "format": FORMAT_VERSION,
        "target": t.name,
        "target_revision": t.model_revision,
        "source": f"{args.samples.name} (BF16 trunk + MXFP8 dequant)",
        "method": "gptq",
        "codebook": args.codebook,
        "inputs_sha256": sha256(args.samples),
        "samples": len(cal_seqs),
        "tokens": sum(map(len, cal_seqs)),
        "probe_samples": len(probe_seqs),
        "damping": args.damping,
        "exclude": args.exclude,
        "weights": {},
        "reports": {},
    }

    t_fit = time.perf_counter()
    gptq_errs, near_errs = [], []
    for j, (name, get_w) in enumerate(all_targets):
        if name not in matrices:
            print(f"  SKIP {name}: never called", flush=True)
            continue
        h = matrices.pop(name)
        p_list = probes.pop(name, [])
        p_t = torch.cat(p_list, dim=0) if p_list else None
        w = get_w().to(device="cuda", dtype=torch.bfloat16).contiguous()

        # GPTQ fit
        w3_gptq, rep = quantize(w, h, damping=args.damping, codebook=args.codebook, capture=True, rows_per_chunk=1024)
        # Diagnostics on every 10th matrix + output + dense_ffn (keeps fit fast while logging exact GPTQ vs nearest!)
        if name == "output" or ".ffn." in name or j % 10 == 0:
            g_err = _rel_errors_w3(w, w3_gptq, h, p_t)
            w3_near = w3.pack(w, args.codebook)
            n_err = _rel_errors_w3(w, w3_near, h, p_t)
            del w3_near
            rep["gptq_err"] = g_err
            rep["nearest_err"] = n_err
            if "output_probe" in g_err:
                gptq_errs.append(g_err["output_probe"])
                near_errs.append(n_err["output_probe"])
            print(
                f"  [{j+1:3d}/{len(all_targets)}] {name:34s} {tuple(w.shape)} | "
                f"cov_err: near={n_err['output_cov']:.4f} -> gptq={g_err['output_cov']:.4f} | "
                f"probe_err: near={n_err.get('output_probe', -1):.4f} -> gptq={g_err.get('output_probe', -1):.4f}",
                flush=True,
            )
        rep["rows"] = rows.get(name, 0)
        manifest["weights"][name] = save_weight(args.output / f"{name}.safetensors", w3_gptq)
        manifest["reports"][name] = rep
        del w, w3_gptq, h, p_t
        if (j + 1) % 25 == 0:
            print(f"  fitted {j + 1}/{len(all_targets)} ({time.perf_counter() - t_fit:.1f}s)", flush=True)

    manifest["capture_seconds"] = round(cap_secs, 1)
    manifest["fit_seconds"] = round(time.perf_counter() - t_fit, 1)
    manifest["total_seconds"] = round(time.perf_counter() - t0, 1)
    if gptq_errs:
        manifest["mean_probe_err_gptq"] = round(sum(gptq_errs) / len(gptq_errs), 5)
        manifest["mean_probe_err_nearest"] = round(sum(near_errs) / len(near_errs), 5)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    tot_gb = sum((args.output / f"{n}.safetensors").stat().st_size for n in manifest["weights"]) / (1024**3)
    print(
        f"\nDONE! Calibrated {len(manifest['weights'])} W3 matrices ({tot_gb:.2f} GiB) in {manifest['total_seconds']}s -> {args.output}",
        flush=True,
    )
    if gptq_errs:
        print(f"Mean held-out probe rel error: nearest={manifest['mean_probe_err_nearest']:.5f} -> GPTQ={manifest['mean_probe_err_gptq']:.5f}", flush=True)


if __name__ == "__main__":
    main()
