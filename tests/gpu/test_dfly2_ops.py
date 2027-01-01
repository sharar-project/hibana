"""GPU unit tests for native GB10 DFly2 CUDA kernels (`hibana/kernels/dfly2_ops.py`) and hybrid W3 draft precision."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hibana.cache.kv_pool import KvPool
from hibana.kernels import dfly2_ops, mxfp8, w3
from hibana.model.nemochonk import config as nc_cfg
from hibana.model.nemochonk.dfly2 import DFly2AttnSide, NemoChonkDFly2Model
from hibana.model.nemochonk.wide_residual import rms_norm
from hibana.target import NEMOCHONK

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _deq_mxfp8(q: torch.Tensor, s: torch.Tensor, swizzled: bool) -> torch.Tensor:
    m, k = q.shape
    ng = k // 32
    if swizzled:
        mp = ((m + 127) // 128) * 128
        gp = ((ng + 3) // 4) * 4
        s_lin = s.view(mp // 128, gp // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(mp, gp)[:m, :ng]
    else:
        s_lin = s
    return (q.float().view(m, ng, 32) * mxfp8.e8m0_to_f32(s_lin)[..., None]).reshape(m, k)


@pytest.mark.parametrize("wkind", ["bf16", "mxfp8"])
@pytest.mark.parametrize("b,n_steps,k", [(1, 7, 32), (4, 7, 64), (8, 5, 64)])
def test_indexed_kxk_step1_and_batched_parity(wkind: str, b: int, n_steps: int, k: int):
    torch.manual_seed(10 + b + k)
    d, vocab = 512, 2048
    w_bf16 = (torch.randn(vocab, d, device="cuda") * 0.05).to(torch.bfloat16)
    if wkind == "bf16":
        lm_head = SimpleNamespace(weight=w_bf16)
        w_ref = w_bf16.float()
    else:
        lm_head = mxfp8.Mxfp8Linear.from_bf16(w_bf16)
        w_ref = lm_head.dequantize()

    assert dfly2_ops.can_indexed_kxk(torch.empty(b, d, dtype=torch.bfloat16, device="cuda"), lm_head)

    x1 = torch.randn(b, d, dtype=torch.bfloat16, device="cuda")
    cand1 = torch.randint(0, vocab, (b, k), dtype=torch.int64, device="cuda")
    out1 = dfly2_ops.indexed_kxk_step1(x1, cand1, lm_head)
    ref1 = torch.bmm(x1.float().unsqueeze(1), w_ref[cand1].transpose(1, 2)).squeeze(1)
    torch.testing.assert_close(out1, ref1, atol=2e-2, rtol=1e-2)

    g = b * (n_steps - 2)
    xr = torch.randn(g, k, d, dtype=torch.bfloat16, device="cuda")
    candr = torch.randint(0, vocab, (g, k), dtype=torch.int64, device="cuda")
    outr = dfly2_ops.indexed_kxk_batched(xr, candr, lm_head)
    refr = torch.bmm(xr.float(), w_ref[candr].transpose(1, 2))
    torch.testing.assert_close(outr, refr, atol=3e-2, rtol=1e-2)


@pytest.mark.parametrize("b,q,tkw", [(1, 8, 2048), (4, 6, 2048), (8, 8, 128)])
def test_build_dfly_reuse_topk_cuda_matches_cpu(b: int, q: int, tkw: int):
    from hibana.model.nemochonk.dfly2 import build_dfly_reuse_topk
    torch.manual_seed(70 + b + q)
    layers = 4
    out_w = ((tkw + q + 31) // 32) * 32
    target_topk = torch.randint(-2, 5000, (layers, b + 3, tkw), dtype=torch.int32)
    req_slots = torch.arange(1, b + 1, dtype=torch.int32)
    query_pages = torch.randint(-1, 5000, (b, q), dtype=torch.int32)
    active = torch.tensor([(i % 3 != 2) for i in range(b)], dtype=torch.bool)
    out_cpu = torch.full((layers, b * q, out_w), -99, dtype=torch.int32)
    build_dfly_reuse_topk(out_cpu, target_topk, req_slots, query_pages, active, tkw, q)

    out_gpu = torch.full((layers, b * q, out_w), -99, dtype=torch.int32, device="cuda")
    build_dfly_reuse_topk(
        out_gpu, target_topk.cuda(), req_slots.cuda(), query_pages.cuda(), active.cuda(), tkw, q,
    )
    assert torch.equal(out_gpu.cpu(), out_cpu)


@pytest.mark.parametrize("b,n_steps,k", [(1, 2, 16), (4, 5, 7), (8, 7, 64), (2, 7, 5)])
def test_kxk_chain_walk_exact_and_tiebreak(b: int, n_steps: int, k: int):
    torch.manual_seed(80 + b + n_steps + k)
    tok0 = torch.randint(0, 10000, (b,), dtype=torch.int64, device="cuda")
    cand_next = torch.randint(0, 10000, (b, n_steps - 1, k), dtype=torch.int64, device="cuda")
    l1 = torch.randn(b, k, dtype=torch.float32, device="cuda")
    if k >= 4:
        l1[:, [1, 3]] = 100.0  # tie -> index 1 wins
    lr = torch.randn(b, n_steps - 2, k, k, dtype=torch.float32, device="cuda") if n_steps > 2 else None
    if lr is not None and k >= 4:
        lr[:, :, :, [2, 0]] = 50.0  # tie -> index 0 wins

    # Reference Python chain walk
    idx = l1.argmax(dim=-1)
    ref_toks = [tok0, cand_next[:, 0].gather(1, idx.unsqueeze(1)).squeeze(1)]
    ref_idxs = []
    if lr is not None:
        b_idx = torch.arange(b, device="cuda")
        for s in range(n_steps - 2):
            ref_idxs.append(idx.clone())
            idx = lr[b_idx, s, idx].argmax(dim=-1)
            ref_toks.append(cand_next[:, s + 1].gather(1, idx.unsqueeze(1)).squeeze(1))
    ref_toks_t = torch.stack(ref_toks, dim=1)

    got_toks, got_idx = dfly2_ops.kxk_chain_walk(tok0, cand_next, l1, lr, need_indices=True)
    assert torch.equal(got_toks, ref_toks_t)
    if n_steps > 2:
        assert got_idx is not None and torch.equal(got_idx, torch.stack(ref_idxs, dim=1))
    else:
        assert got_idx is None


@pytest.mark.parametrize("d", [3072, 1024])
@pytest.mark.parametrize("b,n_steps", [(1, 7), (4, 5), (12, 7)])
def test_phase3_fused_backbone_and_pack_kernels(d: int, b: int, n_steps: int):
    torch.manual_seed(90 + d + b + n_steps)
    q = n_steps + 1
    vocab = 2048
    embed = (torch.randn(vocab, d, device="cuda") * 0.1).to(torch.bfloat16)
    last_h = (torch.randn(b + 2, d, device="cuda") * 0.1).to(torch.bfloat16)
    anchor_toks = torch.randint(0, vocab, (b,), dtype=torch.int64, device="cuda")
    req_slots = torch.arange(1, b + 1, dtype=torch.int32, device="cuda")
    enorm = torch.randn(d, dtype=torch.bfloat16, device="cuda")
    hnorm = torch.randn(d, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn(d, dtype=torch.bfloat16, device="cuda")
    fused = torch.randn(b, d, dtype=torch.bfloat16, device="cuda")
    swz = b > 64

    ae, fq, fs = dfly2_ops.prep_fusion_in(anchor_toks, req_slots, embed, last_h, enorm, hnorm, 1e-5, quant=True, swizzle=swz)
    ref_ae = F.embedding(anchor_toks, embed)
    ref_th = last_h.index_select(0, req_slots.long())
    assert torch.equal(ae, ref_ae)
    ref_cat = torch.cat([rms_norm(ref_ae, enorm, 1e-5), rms_norm(ref_th, hnorm, 1e-5)], dim=-1)
    rfq, rfs = mxfp8.quantize_mxfp8(ref_cat, swizzled=False)
    torch.testing.assert_close(_deq_mxfp8(fq, fs, swz), _deq_mxfp8(rfq, rfs, False), atol=0.25, rtol=0.1)

    mask_id = 99
    blk = dfly2_ops.build_fused_blocks(ae, fused, gate, embed, mask_id, q)
    ref_ids = torch.full((b, q), mask_id, dtype=torch.int64, device="cuda")
    ref_ids[:, 0] = anchor_toks
    ref_blk = F.embedding(ref_ids, embed)
    ref_blk[:, 0] = ref_ae + (gate * fused)
    assert torch.equal(blk, ref_blk.reshape(b * q, d))

    # final_norm_and_hc_quant parity
    x = torch.randn(b * q, d, dtype=torch.bfloat16, device="cuda")
    res = torch.randn(b * q, d, dtype=torch.bfloat16, device="cuda")
    fw = torch.randn(d, dtype=torch.bfloat16, device="cuda")
    hw = torch.randn(d, dtype=torch.bfloat16, device="cuda")
    swz_s = (b * n_steps) > 64
    h_steps, hq, hs = dfly2_ops.final_norm_and_hc_quant(x, res, fw, hw, b, q, 1, n_steps, 1e-5, 1e-5, quant=True, swizzle=swz_s)
    r_copy = res.clone()
    ref_h = dfly2_ops.residual_add_rmsnorm(x, r_copy, fw, 1e-5, quant=False).view(b, q, d)[:, 1:1 + n_steps].contiguous()
    assert torch.equal(h_steps, ref_h)
    rhq, rhs = dfly2_ops.residual_add_rmsnorm(None, ref_h.view(-1, d), hw, 1e-5, quant=True, swizzle=swz_s)
    assert torch.equal(hq.view(torch.uint8), rhq.view(torch.uint8))
    assert torch.equal(hs, rhs)

    # pack_hc0_and_quant_w3 parity
    delta0 = torch.randn(b, d, dtype=torch.bfloat16, device="cuda")
    pq, ps, c0 = dfly2_ops.pack_hc0_and_quant_w3(delta0, h_steps, return_c0=True)
    ref_c0 = h_steps[:, 0] + delta0
    assert torch.equal(c0, ref_c0)
    ref_packed = torch.cat((ref_c0.unsqueeze(1), h_steps[:, 1:]), dim=1).reshape(b * n_steps, d)
    rpq, rps = w3.quant_groups(ref_packed)
    torch.testing.assert_close(ps, rps, atol=1e-4, rtol=1e-4)
    deq = pq.float().view(b * n_steps, d // 32, 32) * ps[..., None]
    rdeq = rpq.float().view(b * n_steps, d // 32, 32) * rps[..., None]
    torch.testing.assert_close(deq, rdeq, atol=0.05, rtol=0.05)


@pytest.mark.parametrize("d", [3072, 1024])
@pytest.mark.parametrize("m", [1, 8, 64, 96])
def test_residual_add_rmsnorm_mxfp8_and_w3(d: int, m: int):
    torch.manual_seed(30 + d + m)
    wt = torch.randn(d, dtype=torch.bfloat16, device="cuda")
    for has_add in (True, False):
        x = torch.randn(m, d, dtype=torch.bfloat16, device="cuda") if has_add else None
        r0 = torch.randn(m, d, dtype=torch.bfloat16, device="cuda")
        ref_r = (r0 + x) if has_add else r0.clone()
        ref_h = rms_norm(ref_r, wt, eps=1e-5)

        r_bf16 = r0.clone()
        out_bf16 = dfly2_ops.residual_add_rmsnorm(x, r_bf16, wt, 1e-5, quant=False)
        assert torch.equal(r_bf16, ref_r)
        torch.testing.assert_close(out_bf16, ref_h, atol=2e-2, rtol=2e-2)

        for swz in (False, True):
            r_mx = r0.clone()
            q, s = dfly2_ops.residual_add_rmsnorm(x, r_mx, wt, 1e-5, quant=True, swizzle=swz)
            assert torch.equal(r_mx, ref_r)
            ref_q, ref_s = mxfp8.quantize_mxfp8(ref_h, swizzled=False)
            torch.testing.assert_close(_deq_mxfp8(q, s, swz), _deq_mxfp8(ref_q, ref_s, False), atol=0.25, rtol=0.1)

        r_w3 = r0.clone()
        qw3, sw3 = dfly2_ops.residual_add_rmsnorm_w3(x, r_w3, wt, 1e-5)
        assert torch.equal(r_w3, ref_r)
        ref_qw3, ref_sw3 = w3.quant_groups(ref_h)
        torch.testing.assert_close(sw3, ref_sw3, atol=1e-4, rtol=1e-4)
        deq = qw3.float().view(m, d // 32, 32) * sw3[..., None]
        ref_deq = ref_qw3.float().view(m, d // 32, 32) * ref_sw3[..., None]
        torch.testing.assert_close(deq, ref_deq, atol=0.05, rtol=0.05)


@pytest.mark.parametrize("d", [3072, 1024])
def test_embed_rmsnorm(d: int):
    torch.manual_seed(40 + d)
    m, vocab = 96, 4096
    wx = torch.randn(d, dtype=torch.bfloat16, device="cuda")
    emb = torch.randn(vocab, d, dtype=torch.bfloat16, device="cuda")
    ids = torch.randint(-2, vocab, (m,), dtype=torch.int64, device="cuda")
    assert dfly2_ops.can_embed_rmsnorm(ids, emb)
    for swz in (False, True):
        eq, es = dfly2_ops.embed_rmsnorm(ids, emb, wx, 1e-5, quant=True, swizzle=swz)
        rq, rs = dfly2_ops.residual_add_rmsnorm(None, F.embedding(ids.clamp_min(0), emb), wx, 1e-5, quant=True, swizzle=swz)
        assert torch.equal(eq.view(torch.uint8), rq.view(torch.uint8))
        assert torch.equal(es, rs)


def test_silu_and_mul_and_hc_fused_ops():
    torch.manual_seed(50)
    m, inter = 64, 9216
    gu = torch.randn(m, 2 * inter, dtype=torch.bfloat16, device="cuda")
    exact = F.silu(gu[:, :inter].float()) * gu[:, inter:].float()
    for swz in (False, True):
        q, s = dfly2_ops.silu_and_mul_mxfp8(gu, swizzle=swz)
        deq = _deq_mxfp8(q, s, swz)
        assert (deq - exact).abs().mean().item() < 0.02
    qw3, sw3 = dfly2_ops.silu_and_mul_w3(gu)
    deq_w3 = (qw3.float().view(m, inter // 32, 32) * sw3[..., None]).reshape(m, inter)
    assert (deq_w3 - exact).abs().mean().item() < 0.02

    b, n_steps, k, hc_d = 4, 7, 32, 3072
    r_per_b = 1 + (n_steps - 2) * k
    m_hc = b * r_per_b
    e_proj = torch.randn(m_hc, 2 * hc_d, dtype=torch.bfloat16, device="cuda")
    h_proj = torch.randn(b, n_steps - 1, 2 * hc_d, dtype=torch.bfloat16, device="cuda")
    h_rep = torch.cat((h_proj[:, 0:1], h_proj[:, 1:].unsqueeze(2).expand(b, n_steps - 2, k, -1).reshape(b, -1, 2 * hc_d)), dim=1).reshape(m_hc, 2 * hc_d)
    ref_gu = h_rep.float() + e_proj.float()
    ref_act = (F.silu(ref_gu[:, :hc_d]) * ref_gu[:, hc_d:]).to(torch.bfloat16)
    out_hc = dfly2_ops.hc_add_silu_mul(e_proj, h_proj, r_per_b, k, step0_single=True, quant=False)
    assert (out_hc.float() - ref_act.float()).abs().max().item() / (ref_act.float().abs().max().item() + 1e-6) < 1e-2

    delta = torch.randn(m_hc, hc_d, dtype=torch.bfloat16, device="cuda")
    h_base = torch.randn(b, n_steps - 1, hc_d, dtype=torch.bfloat16, device="cuda")
    hb_rep = torch.cat((h_base[:, 0:1], h_base[:, 1:].unsqueeze(2).expand(b, n_steps - 2, k, -1).reshape(b, -1, hc_d)), dim=1).reshape(m_hc, hc_d)
    ref_res = (delta.float() + hb_rep.float()).to(torch.bfloat16)
    out_res = dfly2_ops.hc_add_residual(delta.clone(), h_base, r_per_b, k, step0_single=True)
    assert torch.equal(out_res, ref_res)


def test_dfly2_w3_hybrid_precision_and_cuda_graph_parity():
    torch.manual_seed(60)
    device = torch.device("cuda")
    lt, ft = nc_cfg.parse_hybrid_layer_pattern("M*M*")
    d, inter, vocab = 256, 512, 1024
    small = replace(
        NEMOCHONK, hidden_size=d, intermediate_size=inter, num_layers=4, layer_types=lt, ffn_layer_types=ft,
        vocab_size=vocab, indexer_budget=64, num_experts=4, experts_per_token=2, moe_intermediate_size=128,
        moe_latent_size=128, shared_expert_intermediate_size=128, linear_num_key_heads=2, linear_num_value_heads=2,
    )
    embed = (torch.randn(vocab, d, device=device) * 0.1).to(torch.bfloat16)
    out_w = (torch.randn(vocab, d, device=device) * 0.1).to(torch.bfloat16)
    lm_head = mxfp8.Mxfp8Linear.from_bf16(out_w)
    tgt = SimpleNamespace(target=small, device=device, tok_embeddings=embed, output_weight=None, lm_head=lm_head)
    bf = lambda sh: (torch.randn(sh, device=device) * 0.05).to(torch.bfloat16)  # noqa: E731
    weights = {
        "embed_tokens.weight": embed.clone().cpu(),
        "final_norm.weight": torch.ones(d, dtype=torch.bfloat16),
        "mtp_fusion.enorm.weight": torch.ones(d, dtype=torch.bfloat16),
        "mtp_fusion.hnorm.weight": torch.ones(d, dtype=torch.bfloat16),
        "mtp_fusion.eh_proj.weight": bf((d, 2 * d)).cpu(),
        "mtp_fusion.gate": bf((d,)).cpu(),
        "hidden_correction.hidden_norm.weight": torch.ones(d, dtype=torch.bfloat16),
        "hidden_correction.embed_norm.weight": torch.ones(d, dtype=torch.bfloat16),
        "hidden_correction.gate_proj.weight": bf((d, 2 * d)).cpu(),
        "hidden_correction.up_proj.weight": bf((d, 2 * d)).cpu(),
        "hidden_correction.down_proj.weight": bf((d, d)).cpu(),
    }
    for i in range(2):
        weights.update({
            f"layers.{i}.input_layernorm.weight": torch.ones(d, dtype=torch.bfloat16),
            f"layers.{i}.post_attention_layernorm.weight": torch.ones(d, dtype=torch.bfloat16),
            f"layers.{i}.self_attn.q_proj.weight": bf((16 * 256, d)).cpu(),
            f"layers.{i}.self_attn.k_proj.weight": bf((256, d)).cpu(),
            f"layers.{i}.self_attn.v_proj.weight": bf((256, d)).cpu(),
            f"layers.{i}.self_attn.o_proj.weight": bf((d, 16 * 256)).cpu(),
            f"layers.{i}.mlp.gate_proj.weight": bf((inter, d)).cpu(),
            f"layers.{i}.mlp.up_proj.weight": bf((inter, d)).cpu(),
            f"layers.{i}.mlp.down_proj.weight": bf((d, inter)).cpu(),
        })
    cfg = {
        "architectures": ["DFly2DraftModel"], "model_type": "dfly2", "hidden_size": d,
        "intermediate_size": inter, "num_hidden_layers": 2, "num_attention_heads": 16,
        "num_key_value_heads": 1, "head_dim": 256, "vocab_size": vocab, "rms_norm_eps": 1e-5,
        "hidden_act": "silu", "tie_word_embeddings": False, "target_hidden_size": d,
        "target_num_hidden_layers": 4, "target_layer_ids": [0, 2], "mask_token_id": 99,
        "target_kv_layers": [1, 3], "target_index_layer": [1, 3], "target_index_topk": 64,
        "attention_type": "mistral5_mqa", "draft_mlp_type": "dense", "mtp_fusion": "slot0",
        "enable_hidden_correction": True, "hidden_correction_intermediate_size": d,
        "enable_confidence_head": False, "markov_rank": 0,
    }
    m_bf16 = NemoChonkDFly2Model(weights, tgt, device=device, cfg=cfg, precision="bf16")
    m_w3 = NemoChonkDFly2Model(weights, tgt, device=device, cfg=cfg, precision="w3")
    assert m_w3.bytes < m_bf16.bytes
    assert m_w3.layers[0].gate_up_proj.w3_weight is not None and m_w3.layers[0].qkv_proj.mxfp8 is not None

    kv1 = KvPool(256, device, page_size=1, target=small)
    kv2 = KvPool(256, device, page_size=1, target=small)
    b, depth = 2, 5
    q_w = depth + 1
    input_ids = torch.full((b, q_w), 99, dtype=torch.int64, device=device)
    input_ids[:, 0] = torch.tensor([11, 22], dtype=torch.int64, device=device)
    th = torch.randn(b, d, dtype=torch.bfloat16, device=device) * 0.3

    def _side(kv):
        wp = torch.arange(1, b * q_w + 1, dtype=torch.int32, device=device)
        kvi = wp.clone()
        indptr = torch.tensor([0, q_w, 2 * q_w], dtype=torch.int32, device=device)
        rseq = torch.arange(b, dtype=torch.int32, device=device).repeat_interleave(q_w)
        pos = torch.arange(q_w, dtype=torch.int64, device=device).repeat(b)
        return DFly2AttnSide(write_pages=wp, kv_pool=kv, selecting=False, kv_indices=kvi, kv_indptr=indptr, row_seq=rseq, positions=pos)

    h_b, _ = m_bf16.forward_backbone(input_ids, th, _side(kv1))
    h_w, ae_w = m_w3.forward_backbone(input_ids, th, _side(kv2))
    cos = F.cosine_similarity(h_b.float().reshape(-1), h_w.float().reshape(-1), dim=0).item()
    assert cos > 0.96, f"W3 hybrid backbone cosine similarity too low: {cos}"

    # Verify fused backbone + greedy KxK + sampled lattice parity against unfused eager.
    last_h = torch.zeros((4, d), dtype=torch.bfloat16, device=device)
    last_h[1:3].copy_(th)
    req_slots = torch.tensor([1, 2], dtype=torch.int32, device=device)
    hs_f, hp_f, ae_f = m_w3.forward_backbone_fused(input_ids[:, 0], req_slots, last_h, _side(kv2), depth)
    assert torch.equal(hs_f, h_w[:, 1:1 + depth])
    assert torch.equal(ae_f, ae_w)
    tok_fused, _ = m_w3.select_greedy_kxk(None, ae_f, depth, 32, precomputed=(hs_f, hp_f))
    tok_eager, _ = m_w3.select_greedy_kxk(h_w, ae_w, depth, 32)
    assert torch.equal(tok_fused, tok_eager)
    cand_f, sc_f = m_w3.select_lattice(None, ae_f, depth, 16, precomputed=(hs_f, hp_f))
    cand_e, sc_e = m_w3.select_lattice(h_w, ae_w, depth, 16)
    assert torch.equal(cand_f, cand_e)
    torch.testing.assert_close(sc_f, sc_e, atol=1e-4, rtol=1e-4)

    # Verify CUDA graph capture + replay matches eager bit-for-bit on W3 hybrid model.
    side_g = _side(kv2)
    for _ in range(2):
        hsg, hpg, aeg = m_w3.forward_backbone_fused(input_ids[:, 0], req_slots, last_h, side_g, depth)
        tg, _ = m_w3.select_greedy_kxk(None, aeg, depth, 32, precomputed=(hsg, hpg))
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hsg, hpg, aeg = m_w3.forward_backbone_fused(input_ids[:, 0], req_slots, last_h, side_g, depth)
        tg, _ = m_w3.select_greedy_kxk(None, aeg, depth, 32, precomputed=(hsg, hpg))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(tg, tok_eager)


@pytest.mark.parametrize("bits", [3, 2])
@pytest.mark.parametrize("m,r", [(1, 1), (7, 64), (16, 16), (28, 64), (40, 32), (56, 64), (80, 16), (112, 64)])
def test_w3_w2_linear_topk_exact_adversarial_and_graph(bits, m, r):
    torch.manual_seed(900 + bits * 100 + m + r)
    device = torch.device("cuda")
    n, k = 8192, 1024
    codebook = "lloyd" if bits == 3 else "lloyd2"
    w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.05
    w_packed = w3.pack(w_bf16, codebook, fit_scales=(bits == 2))
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5
    xq, xs = w3.quant_groups(x)
    ref_bf16 = w3.w3_linear(xq, w_packed, x_scale=xs)  # bit-exact BF16 logits from W3/W2 GEMM
    ref_vals, ref_ids = ref_bf16.topk(r, dim=-1, largest=True, sorted=True)

    ids, vals = dfly2_ops.w3_linear_topk(xq, w_packed, r, x_scale=xs, return_values=True)
    assert ids.shape == (m, r) and ids.dtype == torch.int64
    assert vals.shape == (m, r) and vals.dtype == torch.float32
    assert torch.equal(vals, ref_vals.float()), f"val mismatch: max diff={(vals - ref_vals.float()).abs().max().item()}"
    assert torch.equal(ref_bf16.gather(1, ids).float(), ref_vals.float())
    for row_i in range(m):
        for j in range(r - 1):
            if vals[row_i, j] == vals[row_i, j + 1]:
                assert ids[row_i, j] < ids[row_i, j + 1]

    row_map = torch.arange(n, dtype=torch.int64, device=device) * 3 + 7
    ids_mapped = dfly2_ops.w3_linear_topk(xq, w_packed, r, x_scale=xs, row_map=row_map, return_values=False)
    assert torch.equal(ids_mapped, row_map[ids])

    w_zero = w3.pack(torch.zeros(n, k, dtype=torch.bfloat16, device=device), codebook, fit_scales=False)
    z_ids, z_vals = dfly2_ops.w3_linear_topk(xq, w_zero, r, x_scale=xs, return_values=True)
    expected_ties = torch.arange(r, dtype=torch.int64, device=device).unsqueeze(0).expand(m, r)
    assert torch.equal(z_ids, expected_ties), f"tie-break mismatch: got {z_ids[0, :8].tolist()}"
    assert torch.all(z_vals == 0.0)

    if m in (7, 56, 112) and r in (16, 64):
        x_s, xs_s = xq.clone(), xs.clone()
        _ = dfly2_ops.w3_linear_topk(x_s, w_packed, r, x_scale=xs_s, return_values=True)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            g_ids, g_vals = dfly2_ops.w3_linear_topk(x_s, w_packed, r, x_scale=xs_s, return_values=True)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(g_ids, ids)
        assert torch.equal(g_vals, vals)


def test_dfly2_ops_edge_cases_and_guards():
    torch.manual_seed(1234)
    device = torch.device("cuda")

    # 1. All-NaN rows in kxk_chain_walk must clamp index to 0 (no OOB).
    b, n_steps, k = 2, 4, 8
    tok0 = torch.tensor([10, 20], dtype=torch.int64, device=device)
    cand_next = torch.arange(b * (n_steps - 1) * k, dtype=torch.int64, device=device).view(b, n_steps - 1, k)
    l1_nan = torch.full((b, k), float("nan"), dtype=torch.float32, device=device)
    lr_nan = torch.full((b, n_steps - 2, k, k), float("nan"), dtype=torch.float32, device=device)
    toks_nan, idx_nan = dfly2_ops.kxk_chain_walk(tok0, cand_next, l1_nan, lr_nan, need_indices=True)
    assert torch.equal(toks_nan[:, 0], tok0)
    assert torch.equal(toks_nan[:, 1:], cand_next[:, :, 0])
    assert idx_nan is not None and torch.all(idx_nan == 0)

    # 2. MXFP8 indexed_kxk_step1 with D % 128 == 64 (D = 192 -> 6 groups, not divisible by 4).
    d, vocab = 192, 512
    w_bf16 = (torch.randn(vocab, d, device=device) * 0.05).to(torch.bfloat16)
    lm_head = mxfp8.Mxfp8Linear.from_bf16(w_bf16)
    w_ref = lm_head.dequantize()
    x1 = torch.randn(3, d, dtype=torch.bfloat16, device=device)
    cand1 = torch.randint(0, vocab, (3, 16), dtype=torch.int64, device=device)
    out1 = dfly2_ops.indexed_kxk_step1(x1, cand1, lm_head)
    ref1 = torch.bmm(x1.float().unsqueeze(1), w_ref[cand1].transpose(1, 2)).squeeze(1)
    torch.testing.assert_close(out1, ref1, atol=2e-2, rtol=1e-2)

    # 3. w3_linear_topk M=24 wide path parity and tiny negative values rounding to -0.0.
    n, k_in, r = 4096, 1024, 32
    w_packed = w3.pack(torch.randn(n, k_in, dtype=torch.bfloat16, device=device) * 0.05, "lloyd2", fit_scales=False)
    x24 = torch.randn(24, k_in, dtype=torch.bfloat16, device=device) * 0.5
    xq24, xs24 = w3.quant_groups(x24)
    ref24 = w3.w3_linear(xq24, w_packed, x_scale=xs24)
    ref_v24, _ = ref24.topk(r, dim=-1, largest=True, sorted=True)
    ids24, vals24 = dfly2_ops.w3_linear_topk(xq24, w_packed, r, x_scale=xs24, return_values=True)
    assert torch.equal(vals24, ref_v24.float())
    assert torch.equal(ref24.gather(1, ids24).float(), ref_v24.float())

    # 4. In-place residual_add_rmsnorm must reject non-contiguous residual instead of silently cloning.
    x_in = torch.randn(4, 256, dtype=torch.bfloat16, device=device)
    res_nc = torch.randn(256, 4, dtype=torch.bfloat16, device=device).t()
    wt = torch.ones(256, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="in-place"):
        dfly2_ops.residual_add_rmsnorm(x_in, res_nc, wt)
    with pytest.raises(ValueError, match="in-place"):
        dfly2_ops.residual_add_rmsnorm_w3(x_in, res_nc, wt)
