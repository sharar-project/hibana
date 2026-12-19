"""CPU-safe contracts, config/preflight, shard streaming, MoE budget guards, and wrapper compatibility for NemoChonk."""
from __future__ import annotations

import ast
import inspect
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from hibana.engine import config as engine_config
from hibana.engine.config import EngineConfig
from hibana.engine.context import ForwardContext
from hibana.launch import preflight, settings as launch
from hibana.model.nemochonk import config as nc_cfg, moe as moe_mod
from hibana.model.nemochonk.model import NemoChonk
from hibana.model.nemochonk.moe import NemoChonkShortcutMoe
from hibana.model.nemochonk.wide_residual import rms_norm
from hibana.target import NEMOCHONK
from hibana.weights import mistral as mistral_weights

REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_REF = ("vllm" + "-nemochonk-ref", "vllm" + "_nemochonk_ref")


def _synthetic_params() -> dict:
    return {
        "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1,
        "norm_eps": 1e-5, "vocab_size": 262144, "tied_embeddings": False, "max_position_embeddings": 1048576,
        "nope": "nope", "hybrid_layer_pattern": nc_cfg.HYBRID_LAYER_PATTERN, "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4,
                "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
        "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6, "fp8_indexer": True, "fp8_kv_cache": True},
        "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096,
                "num_shared_experts": 1, "expert_latent_dim": 768, "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "router_bias_space": "score"},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}},
        "mtp": {"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": True, "shortcut_moe": True},
    }


def test_zero_reference_repo_copies_or_vllm_imports():
    this_file = Path(__file__).resolve()
    ref_hits, vllm_hits = [], []
    for root_name in ("hibana", "tests", "profiling", "tools"):
        base = REPO_ROOT / root_name
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.suffix not in {".py", ".cu", ".cuh", ".cpp", ".h"} or p.resolve() == this_file:
                continue
            text = p.read_text(errors="replace")
            for needle in _FORBIDDEN_REF:
                if needle in text:
                    ref_hits.append(f"{p.relative_to(REPO_ROOT)}: {needle}")
            if root_name == "hibana" and p.suffix == ".py":
                for lineno, line in enumerate(text.splitlines(), 1):
                    if line.strip().startswith(("import vllm", "from vllm")):
                        vllm_hits.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not ref_hits and not vllm_hits, (ref_hits, vllm_hits)


def test_nemochonk_geometry_pattern_and_config_validation(tmp_path):
    mixers, ffns = nc_cfg.parse_hybrid_layer_pattern(nc_cfg.HYBRID_LAYER_PATTERN)
    sublayers = nc_cfg.blocks_of_sublayers(nc_cfg.HYBRID_LAYER_PATTERN)
    assert len(nc_cfg.HYBRID_LAYER_PATTERN) == nc_cfg.NUM_SUBLAYERS == len(sublayers) == 72
    assert len(mixers) == len(ffns) == NEMOCHONK.num_layers == nc_cfg.NUM_LAYERS == 40
    assert mixers.count("linear_attention") == 32 and mixers.count("full_attention") == 8
    assert [i for i, f in enumerate(ffns) if f == "dense"] == [0, 1, 38, 39]
    assert [i for i, f in enumerate(ffns) if f == "none"] == [2, 6, 11, 16, 21, 26, 31, 35]
    assert sublayers[:9] == (0, 0, 1, 1, 2, 3, 3, 4, 4)
    for fn, bad in ((nc_cfg.parse_hybrid_layer_pattern, "M--"), (nc_cfg.blocks_of_sublayers, "EM")):
        with pytest.raises(ValueError):
            fn(bad)

    assert (NEMOCHONK.name, NEMOCHONK.family) == ("nemochonk", "nemochonk")
    assert (NEMOCHONK.hidden_size, NEMOCHONK.intermediate_size, NEMOCHONK.vocab_size) == (3072, 12288, 262_144)
    assert (NEMOCHONK.num_attention_heads, NEMOCHONK.num_kv_heads, NEMOCHONK.head_dim) == (16, 1, 256)
    assert (NEMOCHONK.indexer_budget, NEMOCHONK.indexer_n_heads, NEMOCHONK.indexer_head_dim) == (2048, 4, 128)
    assert (NEMOCHONK.linear_num_key_heads, NEMOCHONK.linear_num_value_heads, NEMOCHONK.linear_key_head_dim,
            NEMOCHONK.linear_value_head_dim, NEMOCHONK.linear_conv_kernel, NEMOCHONK.linear_num_householder) == (24, 24, 128, 64, 4, 3)
    assert (NEMOCHONK.num_experts, NEMOCHONK.experts_per_token, NEMOCHONK.moe_intermediate_size,
            NEMOCHONK.moe_latent_size, NEMOCHONK.shared_expert_intermediate_size) == (512, 10, 4096, 768, 4096)
    assert NEMOCHONK.routed_scaling_factor == pytest.approx(nc_cfg.ROUTED_SCALING_FACTOR)
    assert nc_cfg.NUM_RESIDUAL_STREAMS == 3 and nc_cfg.ACTIVATION_TANH_CLAMP_SCALE == pytest.approx(16.0)

    (tmp_path / "params.json").write_text(json.dumps(_synthetic_params()))
    assert nc_cfg.check_config(NEMOCHONK, tmp_path)["dim"] == 3072
    bad = _synthetic_params()
    bad["gdp"]["num_householder"] = 1
    (tmp_path / "params.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="num_householder"):
        nc_cfg.check_config(NEMOCHONK, tmp_path)
    snap = Path.home() / ".cache" / "huggingface" / "hub" / nc_cfg.MODEL_CACHE_KEY / "snapshots" / nc_cfg.MODEL_REVISION
    if (snap / "params.json").is_file():
        real = nc_cfg.check_config(NEMOCHONK, snap)
        assert real["n_layers"] == 72 and real["moe"]["router_bias_space"] == "score"


def test_nemochonk_launch_settings_and_preflight(tmp_path, monkeypatch):
    base_cfg = EngineConfig()
    assert (base_cfg.nemochonk_lm_head, base_cfg.gdn_prefill, base_cfg.ssm_state, base_cfg.stable_numerics,
            base_cfg.moe_keep, base_cfg.moe_budget, base_cfg.cuda_arch) == ("bf16", "auto", "fp32", False, 0, 0, "12.1a")

    env = {"HOME": str(tmp_path), "HIBANA_CONFIG_FILE": str(tmp_path / "none.env")}
    exact, fast, tp_prof = (launch.resolve("nemochonk", p, env=env) for p in ("exact", "fast", "throughput"))
    assert (exact.port, exact.service, exact.proposer, exact.spec) == (30009, "hibana-nemochonk", "mtp", 3)
    assert (exact.get("HIBANA_DRAFT_HEAD"), exact.get("HIBANA_NEMOCHONK_LM_HEAD"),
            exact.get("HIBANA_NEMOCHONK_TRUNK"), exact.get("HIBANA_MOE_KEEP"), exact.get("HIBANA_MOE_BUDGET"),
            exact.get("HIBANA_ACCEPT_DEFAULT"), exact.get("HIBANA_ACCEPT_SOFT"), exact.get("HIBANA_DEVICE_ACCEPT")) == (
        "w3", "bf16", "nf12", "0", "0", "off", "0", "0")
    for p, max_b, depths in ((fast, "4", "2:5,4:4"), (tp_prof, "16", "2:5,4:4,8:4,16:3")):
        assert (p.spec, p.get("HIBANA_MAX_BATCH"), p.get("HIBANA_SPEC_DEPTHS"), p.get("HIBANA_SPEC_STEP_COST"),
                p.get("HIBANA_SPEC_ADAPTIVE_BATCH"),
                p.get("HIBANA_DRAFT_HEAD"), p.get("HIBANA_DRAFT_HEAD_RESCORE"), p.get("HIBANA_NEMOCHONK_LM_HEAD"),
                p.get("HIBANA_NEMOCHONK_TRUNK"), p.get("HIBANA_W3_DECODE"),
                p.get("HIBANA_DEVICE_ACCEPT"),
                p.get("HIBANA_MTP_SAMPLE"), p.get("HIBANA_ACCEPT_DEFAULT"), p.get("HIBANA_ACCEPT_SOFT"),
                p.get("HIBANA_ACCEPT_SOFT_GATE"), p.get("HIBANA_MOE_KEEP"), p.get("HIBANA_MOE_BUDGET")) == (
            6, max_b, depths, "0.10", "8", "w2", "16", "w3", "fp8", "1", "1", "1", "2:0.5", "0.25", "3:2.0", "6", "24:128")

    assert launch.resolve("nemochonk", "fast", env=env, overrides={"HIBANA_NEMOCHONK_LM_HEAD": "bf16"}).get("HIBANA_NEMOCHONK_LM_HEAD") == "bf16"
    assert launch.resolve("nemochonk", "fast", env=env, overrides={"HIBANA_NEMOCHONK_LM_HEAD": "fp8"}).get("HIBANA_NEMOCHONK_LM_HEAD") == "fp8"
    assert launch.resolve("nemochonk", "exact", env=env, overrides={"HIBANA_NEMOCHONK_TRUNK": "bf16"}).get("HIBANA_NEMOCHONK_TRUNK") == "bf16"
    assert EngineConfig.from_env(fast.engine_env(None)).draft_head == "w2"
    with pytest.raises(ValueError, match="packed KV"):
        NEMOCHONK.split_kv_bytes(element_bytes=2)
    for kw, msg in (({"overrides": {"HIBANA_KV_FORMAT": "nvfp4"}}, "FP8 KV cache only"), ({"tp": 2}, "one Spark"),
                    ({"overrides": {"HIBANA_SSM_STATE": "int8"}}, "HIBANA_SSM_STATE must be fp32"),
                    ({"overrides": {"HIBANA_NEMOCHONK_LM_HEAD": "int4"}}, "HIBANA_NEMOCHONK_LM_HEAD"),
                    ({"overrides": {"HIBANA_NEMOCHONK_TRUNK": "int4"}}, "HIBANA_NEMOCHONK_TRUNK")):
        with pytest.raises(ValueError, match=msg):
            launch.resolve("nemochonk", "fast", env=env, **kw)
    with pytest.raises(ValueError, match="HIBANA_NEMOCHONK_TRUNK"):
        EngineConfig.from_env({"HIBANA_NEMOCHONK_TRUNK": "int4"})

    snap = tmp_path / "hub" / nc_cfg.MODEL_CACHE_KEY / "snapshots" / nc_cfg.MODEL_REVISION
    snap.mkdir(parents=True)
    for fn, txt in (("params.json", "{}"), ("tekken.json", "{}"),
                    ("consolidated.safetensors.index.json", json.dumps({"weight_map": {"w": "shard1.safetensors"}}))):
        (snap / fn).write_text(txt)
    assert preflight.snapshot_dir(tmp_path, nc_cfg.MODEL_ID, nc_cfg.MODEL_REVISION) is None
    (snap / "shard1.safetensors").write_bytes(b"")
    assert preflight.snapshot_dir(tmp_path, nc_cfg.MODEL_ID, nc_cfg.MODEL_REVISION) == snap
    assert preflight.load_peak_kib("nemochonk") == nc_cfg.WEIGHT_LOAD_PEAK_BYTES // 1024
    monkeypatch.setattr(preflight.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(preflight.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(preflight.subprocess, "run", lambda *a, **kw: type("R", (), {"stdout": "NVIDIA GB10, 12.1, 580.1\n"})())
    monkeypatch.setattr(preflight.Path, "is_file", lambda p: True)
    monkeypatch.setattr(preflight, "meminfo", lambda: {"MemTotal": 125_000_000, "MemAvailable": 40 * 2**20})
    with pytest.raises(preflight.PreflightError, match="must be available"):
        preflight.check_host(floor_kib=6 * 2**20, peak_kib=preflight.load_peak_kib("nemochonk"))


def test_streaming_shard_loader_and_mxfp8_roundtrip(tmp_path, monkeypatch):
    s1, s2 = tmp_path / "consolidated-00001-of-00002.safetensors", tmp_path / "consolidated-00002-of-00002.safetensors"
    t1 = {"a.weight": torch.randn(4, 32, dtype=torch.bfloat16), "b.weight": torch.randn(2, 32, dtype=torch.bfloat16)}
    t2 = {"c.weight": torch.randn(4, 32, dtype=torch.bfloat16)}
    save_file(t1, str(s1)); save_file(t2, str(s2))
    (tmp_path / "params.json").write_text(json.dumps(_synthetic_params()))
    (tmp_path / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a.weight": s1.name, "b.weight": s1.name, "c.weight": s2.name}}))
    events = []
    monkeypatch.setattr(mistral_weights, "drop_page_cache", lambda p: events.append(("drop", Path(p).name)))
    w = mistral_weights.MistralWeights(tmp_path)
    loaded = {k: (events.append(("load", k)) or v) for k, v in w.iter_tensors()}
    assert w.shards() == [s1, s2] and set(loaded) == {"a.weight", "b.weight", "c.weight"}
    assert torch.equal(loaded["a.weight"], t1["a.weight"]) and torch.equal(loaded["c.weight"], t2["c.weight"])
    assert events.index(("load", "b.weight")) < events.index(("drop", s1.name)) < events.index(("load", "c.weight")) < events.index(("drop", s2.name))
    id0 = mistral_weights.snapshot_identity(tmp_path)
    (tmp_path / "params.json").write_text(json.dumps({**_synthetic_params(), "extra": 1}))
    assert mistral_weights.snapshot_identity(tmp_path) != id0

    torch.manual_seed(0)
    wt = torch.randn(16, 64, dtype=torch.bfloat16) * 0.5
    exps = torch.randint(-5, 4, (16, 2), dtype=torch.int32)
    qscale = torch.pow(2.0, exps.float())
    qw, e8 = mistral_weights.quantize_weight_to_mxfp8(wt, qscale)
    assert qw.dtype == torch.float8_e4m3fn and torch.equal(e8, (exps + 127).to(torch.uint8))
    deq = mistral_weights.dequantize_mxfp8_weight(qw, e8)
    assert torch.equal(deq, mistral_weights.dequantize_mxfp8_weight(qw, qscale))
    assert torch.allclose(deq, wt, atol=0.15, rtol=0.15)
    q_ext, _ = mistral_weights.quantize_weight_to_mxfp8(torch.tensor([[1000.0] * 32, [-1000.0] * 32], dtype=torch.bfloat16), torch.ones(2, 1))
    assert float(q_ext[0, 0]) == 448.0 and float(q_ext[1, 0]) == -448.0
    for bad_s, pat in ((torch.tensor([[1.5]]), "powers of 2"), (torch.tensor([[0.0]]), "E8M0")):
        with pytest.raises(ValueError, match=pat):
            mistral_weights.mxfp8_scale_exponents(bad_s)


def test_moe_budget_guarantee_router_guard_and_cpu_fallbacks(monkeypatch):
    def _mk(keep, budget, per_req):
        with engine_config.using(engine_config.current().replace(moe_keep=keep, moe_budget=budget, moe_budget_per_request=per_req)):
            return NemoChonkShortcutMoe(32, 64, 10, 64, 32, enable_budget=True)

    m = _mk(4, 48, 16)
    for rows, steps, want in ((1, 1, 4), (6, 6, 4), (24, 6, 4), (48, 6, 2), (80, 5, 2), (0, 1, 4)):
        assert m.guarantee(rows, steps) == want
    m6 = _mk(6, 128, 24)
    for rows, steps, want in ((7, 7, 6), (12, 6, 6), (20, 5, 6), (40, 5, 6), (64, 4, 4), (160, 4, 2)):
        assert m6.guarantee(rows, steps) == want
    assert (_mk(4, 48, 0).guarantee(6, 6), _mk(4, 48, 0).guarantee(48, 6), _mk(1, 48, 16).guarantee(48, 6), _mk(0, 48, 16).guarantee(24, 6)) == (4, 2, 1, 0)

    torch.manual_seed(0)
    for p in (m.gate_weight, m.routed_expert_down_proj, m.routed_expert_up_proj):
        p.data.copy_(torch.randn_like(p))
    x = torch.randn((24, 32), dtype=torch.bfloat16)
    ctx = ForwardContext(mode="verify", kv_pool=None, state_pool=None, positions=None, seq_slots=torch.ones((4,), dtype=torch.int32), verify_steps=6)
    seen = []
    monkeypatch.setattr(moe_mod, "mxfp4_moe", lambda lat, *a, **kw: torch.zeros_like(lat))

    def _r_legacy(logits, biases, k, keep, budget, *, routed_scale=3.16, slots=None, steps=1, repeat=False, per_request=0, min_cap=0):
        seen.append((keep, budget, None, logits.dtype))
        return torch.zeros((logits.shape[0], k), dtype=torch.int32), torch.full((logits.shape[0], k), routed_scale / k)

    def _r_strict(logits, biases, k, keep, budget, *, routed_scale=3.16, slots=None, steps=1, repeat=False, per_request=0, min_cap=0, strict=False):
        seen.append((keep, budget, strict, logits.dtype))
        return torch.zeros((logits.shape[0], k), dtype=torch.int32), torch.full((logits.shape[0], k), routed_scale / k)

    monkeypatch.setattr(moe_mod, "sigmoid_score_route_budget", _r_legacy)
    assert m.forward_routed(x, ctx=ctx).shape == x.shape
    monkeypatch.setattr(moe_mod, "sigmoid_score_route_budget", _r_strict)
    mm_calls = []
    monkeypatch.setattr(torch, "mm", lambda a, b, *, out_dtype=None: mm_calls.append(1) or F.linear(a.float(), b.t().float()))
    m.forward_routed(x, ctx=ctx)
    assert seen == [(4, 48, None, torch.float32), (4, 48, True, torch.float32)] and mm_calls == []

    from hibana.kernels.mxfp8 import Mxfp8Linear
    lt, ft = nc_cfg.parse_hybrid_layer_pattern("M-*E")
    small = replace(NEMOCHONK, hidden_size=256, intermediate_size=512, num_layers=len(lt), layer_types=lt, ffn_layer_types=ft,
                    vocab_size=512, num_experts=16, experts_per_token=4, moe_intermediate_size=128, moe_latent_size=128,
                    shared_expert_intermediate_size=128, linear_num_key_heads=2, linear_num_value_heads=2)
    m_cpu = NemoChonk(target=small, device="cpu")
    lin = lambda r, c: Mxfp8Linear(torch.zeros((r, c), dtype=torch.float8_e4m3fn), torch.full((r, c // 32), 127, dtype=torch.uint8))
    for blk in m_cpu.layers:
        if blk.dense_ffn: blk.dense_ffn.w1, blk.dense_ffn.w2 = lin(512, 256), lin(256, 512)
        if blk.shortcut_moe: blk.shortcut_moe.shared_experts.w1, blk.shortcut_moe.shared_experts.w2 = lin(128, 256), lin(256, 128)
        if hasattr(blk.mixer, "wq"):
            a = blk.mixer
            a.wq, a.wk, a.wv, a.wo = lin(a.num_heads * a.head_dim, 256), lin(a.num_kv_heads * a.head_dim, 256), lin(a.num_kv_heads * a.head_dim, 256), lin(256, a.num_heads * a.head_dim)
            a.indexer.wq_b = lin(a.indexer.n_heads * a.indexer.head_dim, 256)
    assert len(dict(m_cpu.linears())) == 9
    assert m_cpu.layers[1].shortcut_moe.forward_routed(torch.empty((0, 256), dtype=torch.bfloat16)).shape == (0, 256)

    torch.manual_seed(123)
    for shape in [(0, 768), (1, 768), (4, 770), (2, 3, 256), (16,), (3, 3072)]:
        for dtype in (torch.bfloat16, torch.float32):
            xr, wr = torch.randn(shape, dtype=dtype), torch.randn((shape[-1],), dtype=dtype)
            yr = rms_norm(xr, wr, eps=1e-5)
            assert yr.dtype == dtype and yr.shape == shape
            if xr.numel() > 0:
                xf = xr.float()
                torch.testing.assert_close(yr, (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * wr.float()).to(dtype), atol=1e-2, rtol=1e-2)


def test_public_kernel_wrapper_signatures_and_suites_present():
    from hibana.kernels import conv1d, dsa_indexer, gdp, mxfp4_moe, mxfp8, sparse_mqa
    checks = [
        (mxfp4_moe.sigmoid_score_route_budget, {"routed_scale": 3.16, "slots": None, "steps": 1, "repeat": False, "per_request": 0, "min_cap": 0, "strict": False}),
        (mxfp4_moe.mxfp4_moe, {"clamp_scale": 16.0, "max_experts": None, "repeats": False, "scales_swizzled": False}),
        (gdp.gdp_decode_prep, {"num_heads": 24, "num_householder": 3, "cu_seqlens": None, "conv_windows": None, "steps": 1, "inplace_conv": False, "db_in": None}),
        (mxfp8.Mxfp8Linear.__call__, {"prequantized": None, "out_dtype": torch.bfloat16}),
        (conv1d.causal_conv1d_fn, {"activation": "silu", "key_dim": 0, "q_dim": 0, "k_dim": 0}),
        (sparse_mqa.sparse_mqa_prefill_fp8, {"topk_indices": None, "topk_kind": "local", "sm_scale": sparse_mqa.SM_SCALE}),
        (dsa_indexer.select_topk, {"topk": dsa_indexer.INDEX_TOPK, "max_len": None, "output": "pages"}),
    ]
    for fn, expected in checks:
        sig = inspect.signature(fn).parameters
        for name, val in expected.items():
            assert name in sig and sig[name].default == val, (fn.__qualname__, name)

    for rel in ("tests/gpu/test_nemochonk_gdp_moe_kernels.py", "tests/gpu/test_nemochonk_attn_kernels.py",
                "tests/gpu/test_nemochonk_model.py", "tests/gpu/test_nemochonk_mtp.py",
                "tests/gpu/test_nemochonk_e2e_parity.py", "tests/gpu/test_nemochonk_lifecycle.py",
                "tools/evaluate.py", "tools/lossy_gate.py"):
        p = REPO_ROOT / rel
        assert p.is_file()
        ast.parse(p.read_text(), filename=str(p))


def test_p0_regression_guards_adaptive_batch_grammar_and_workspaces():
    from hibana.cache.ledger import after_plan_bytes, workspace_bytes
    from hibana.engine.depth import AcceptanceDepth, BatchDepth
    from hibana.engine.grammar import Grammars
    from hibana.model.nemochonk import config as nc_cfg

    # 1. AcceptanceDepth with non-bucket adaptive_batch (e.g. 5 on (1,2,4,8)) captures bucket 8 for every adaptive depth.
    sizes = (1, 2, 4, 8)
    pol = AcceptanceDepth(BatchDepth({1: 6, 2: 5, 4: 4, 8: 4}, 6), step_cost=0.10, adaptive_batch=5)
    assert pol.verify_depths == (1, 2, 3, 4, 5, 6)
    for d in (1, 2, 3, 4):
        assert 8 in pol.sizes_for(d, sizes)
    pol3 = AcceptanceDepth(BatchDepth({1: 6, 2: 5, 4: 4}, 6), step_cost=0.10, adaptive_batch=3)
    for d in (1, 2, 3, 4):
        assert 4 in pol3.sizes_for(d, (1, 2, 4))

    # 2. Native-attention target (use_flashinfer=False) reserves 0 FlashInfer workspace bytes.
    assert workspace_bytes(16, NEMOCHONK) == 0
    assert after_plan_bytes(16, NEMOCHONK)["workspaces"] == 0
    assert workspace_bytes(16) > 0

    # 3. blocks_of_sublayers rejects consecutive FFNs consistently with parse_hybrid_layer_pattern.
    with pytest.raises(ValueError):
        nc_cfg.blocks_of_sublayers("M--")

    # 4. Tekken Grammars.tool_call turns missing tool name / bad schema into ValueError (HTTP 400, not 500).
    g = Grammars(vocab=["a", "[TOOL_CALLS]", "[ARGS]"], vocab_size=3, stop_ids=[0], think_end=None,
                 byte_level=False, tool_vocab=["a", "[TOOL_CALLS]", "[ARGS]"])
    with pytest.raises(ValueError, match="function name"):
        g.tool_call([{"type": "function", "function": {"parameters": {"type": "object"}}}], None, True)
    with pytest.raises(ValueError, match="unsupported tool schema"):
        g.tool_call([{"type": "function", "function": {"name": "bad", "parameters": {"type": "bogus_type"}}}], None, True)
