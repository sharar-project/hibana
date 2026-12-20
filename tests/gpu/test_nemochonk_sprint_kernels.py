"""Targeted GPU regression tests for NemoChonk kernel fusions, drafter graphs, and cost-aware spec policies."""
from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_relaxed_accept_match_matches_reference():
    from hibana.kernels.accept_match import relaxed_accept_match

    dev = "cuda"
    torch.manual_seed(0)
    b, k, v = 8, 6, 4096
    logits = torch.randn((b, k, v), dtype=torch.bfloat16, device=dev) * 3.0
    z = logits.argmax(dim=-1)
    y = z.clone()
    y[0, 1] = (z[0, 1] + 1) % v
    y[1, 2] = logits[1, 2].topk(2).indices[1]
    logits[1, 2, y[1, 2]] = logits[1, 2, z[1, 2]] - 0.25  # within margin 0.5, rank 2 -> relaxed accept
    y[2, 3] = logits[2, 3].topk(3).indices[2]
    logits[2, 3, y[2, 3]] = logits[2, 3, z[2, 3]] - 0.10  # rank 3 > topk 2 -> reject
    relax = torch.tensor(
        [[2.0] * (b // 2) + [0.0] * (b - b // 2), [0.5] * (b // 2) + [0.0] * (b - b // 2)],
        dtype=torch.float32, device=dev,
    )

    got = relaxed_accept_match(y, z, logits, relax)
    ref = y == z
    for i in range(b):
        rk, margin = int(relax[0, i].item()), float(relax[1, i].item())
        if rk <= 1:
            continue
        for j in range(k):
            if ref[i, j]:
                continue
            row = logits[i, j].float()
            zv, yv = row[z[i, j]], row[y[i, j]]
            if (zv - yv) <= margin and int((row > yv).sum().item()) < rk:
                ref[i, j] = True
    assert torch.equal(got, ref)


def test_wide_write_read_norm_w3_and_linear_scales():
    from hibana.kernels import w3
    from hibana.kernels.wide_residual import wide_write_read_norm

    dev = "cuda"
    torch.manual_seed(1)
    t, d = 16, 3072
    streams = torch.randn((t, 3 * d), dtype=torch.bfloat16, device=dev) * 0.2
    upd = torch.randn((t, d), dtype=torch.bfloat16, device=dev) * 0.1
    wl = torch.randn((3,), dtype=torch.float32, device=dev)
    rl = torch.randn((3,), dtype=torch.float32, device=dev)
    r1 = torch.randn((3,), dtype=torch.float32, device=dev)
    r2 = torch.randn((3,), dtype=torch.float32, device=dev)
    w1 = torch.randn((d,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    w2 = torch.randn((d,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0

    ns_ref, (o1_ref, _), (o2_ref, _) = wide_write_read_norm(
        streams, r1, w1, update=upd, write_logit=wl, retention_logit=rl,
        read_logit2=r2, weight2=w2, quantize1=False, quantize2=False,
    )
    q1_ref, s1_ref = w3.quant_groups(o1_ref)

    ns_got, (o1_got, pq1), (o2_got, pq2) = wide_write_read_norm(
        streams, r1, w1, update=upd, write_logit=wl, retention_logit=rl,
        read_logit2=r2, weight2=w2, store_normed1=True, quantize1="w3",
        store_normed2=False, quantize2=True, swizzle_scales=False,
    )
    assert torch.equal(ns_ref, ns_got)
    assert torch.equal(o1_ref, o1_got)
    assert pq1 is not None and torch.equal(pq1[0].view(torch.uint8), q1_ref.view(torch.uint8))
    assert torch.equal(pq1[1], s1_ref)
    assert o2_got is None and pq2 is not None and pq2[1].shape == (t, d // 32) and pq2[1].dtype == torch.uint8


def test_gdp_recurrence_w3_and_commit_conv_raw_bit_exact():
    from hibana.kernels import gdp

    dev = "cuda"
    torch.manual_seed(2)
    h, hv, k, v, u = 24, 24, 128, 64, 3
    for inplace, (b, t_s) in [(True, (3, 1)), (False, (4, 5)), (False, (2, 6))]:
        h_ref = torch.randn((b + 2, hv, v, k), dtype=torch.float32, device=dev) * 0.1
        h_got = h_ref.clone()
        q = torch.randn((b * t_s, h, k), dtype=torch.bfloat16, device=dev) * 0.1
        kk = torch.randn((b * t_s, h, u, k), dtype=torch.bfloat16, device=dev) * 0.1
        vv = torch.randn((b * t_s, hv, u, v), dtype=torch.bfloat16, device=dev) * 0.1
        z = torch.randn((b * t_s, hv * v), dtype=torch.bfloat16, device=dev) * 0.1
        ow = torch.randn((hv * v,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        decay = torch.randn((b * t_s, hv), dtype=torch.bfloat16, device=dev) * 0.1
        beta = torch.randn((b * t_s, hv, u), dtype=torch.bfloat16, device=dev) * 0.1
        a_log = torch.randn((hv,), dtype=torch.float32, device=dev) * 0.1
        dt_bias = torch.randn((hv,), dtype=torch.float32, device=dev) * 0.1
        slots = torch.tensor([i + 1 if i < b - 1 else -1 for i in range(b)], dtype=torch.int32, device=dev)
        if inplace:
            o_ref = gdp.gdp_decode(q, kk, vv, decay, beta, a_log, dt_bias, h_ref, slots)
            qr, sr = gdp.rms_norm_gated_w3(o_ref.reshape(b * t_s, hv * v), z, ow, group_size=64, eps=1e-5)
            qg, sg = gdp.gdp_recurrence_w3(q, kk, vv, z, ow, decay, beta, a_log, dt_bias, h_got, slots, inplace_update=True, eps=1e-5)
            assert torch.equal(h_ref, h_got)
        else:
            rk1 = torch.zeros((b, h, t_s, u, k), dtype=torch.bfloat16, device=dev)
            rv1 = torch.zeros((b, hv, t_s, u, v), dtype=torch.bfloat16, device=dev)
            rg1 = torch.zeros((b, hv, t_s), dtype=torch.float32, device=dev)
            rb1 = torch.zeros((b, hv, t_s, u), dtype=torch.float32, device=dev)
            rk2, rv2, rg2, rb2 = rk1.clone(), rv1.clone(), rg1.clone(), rb1.clone()
            ri = torch.arange(b, dtype=torch.int32, device=dev)
            o_ref = gdp.gdp_verify(
                q, kk, vv, decay, beta, a_log, dt_bias, h_ref, slots,
                intermediate_state_indices=ri, cache_ring=True,
                replayssm_rawk=rk1, replayssm_rawv=rv1, replayssm_g=rg1, replayssm_beta=rb1,
            )
            qr, sr = gdp.rms_norm_gated_w3(o_ref.reshape(b * t_s, hv * v), z, ow, group_size=64, eps=1e-5)
            qg, sg = gdp.gdp_recurrence_w3(
                q, kk, vv, z, ow, decay, beta, a_log, dt_bias, h_got, slots,
                inplace_update=False, eps=1e-5, intermediate_state_indices=ri, cache_ring=True,
                replayssm_rawk=rk2, replayssm_rawv=rv2, replayssm_g=rg2, replayssm_beta=rb2,
            )
            assert torch.equal(rk1, rk2) and torch.equal(rv1, rv2) and torch.equal(rg1, rg2) and torch.equal(rb1, rb2)
        assert torch.equal(qr.view(torch.uint8), qg.view(torch.uint8)) and torch.equal(sr, sg)


def test_shortlist_rescore_sorted_and_dsa_coal128_and_nf12_fp32():
    from hibana.kernels import dsa_indexer, nf12, shortlist_rescore

    dev = "cuda"
    torch.manual_seed(3)
    # 1. shortlist_rescore sorted descending + tie handling
    for r in (8, 16, 32):
        logits = torch.randn((4, 2048), dtype=torch.bfloat16, device=dev)
        logits[1, 10:30] = 4.0
        x = torch.randn((4, 512), dtype=torch.bfloat16, device=dev)
        w = torch.randn((2048, 512), dtype=torch.bfloat16, device=dev)
        cand, exact = shortlist_rescore.shortlist_rescore(logits, x, w, None, None, r)
        assert torch.all(exact[:, :-1] >= exact[:, 1:])
        ref_c = logits.topk(r, dim=-1).indices
        ref_e = torch.bmm(w[ref_c].float(), x.float().unsqueeze(-1)).squeeze(-1)
        ref_v, ref_o = ref_e.topk(r, dim=-1)
        assert torch.allclose(exact, ref_v, atol=1e-4, rtol=1e-4)
        assert torch.equal(cand[0], ref_c.gather(-1, ref_o)[0])

    # 2. dsa_score_verify_tc kCoal128 path (num_seqs * max_len >= 65536 + non-multiple-of-256 tail)
    p_pages, b, steps, ctx_len = 8192, 4, 5, 16389
    page_aux = torch.randint(0, 128, (p_pages, 132), dtype=torch.uint8, device=dev)
    page_aux[:, 128:].view(torch.float32).fill_(0.05)
    t_rows = b * steps
    q = torch.randn((t_rows, 4, 128), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
    w_sc = torch.randn((t_rows, 4), dtype=torch.float32, device=dev) * 0.2
    kv_indices = torch.randint(0, p_pages, (b * ctx_len,), dtype=torch.int32, device=dev)
    kv_indptr = torch.arange(0, (b + 1) * ctx_len, ctx_len, dtype=torch.int32, device=dev)
    row_seq = torch.arange(b, dtype=torch.int32, device=dev).repeat_interleave(steps)
    positions = torch.tensor([ctx_len - steps + s for _ in range(b) for s in range(steps)], dtype=torch.int64, device=dev)
    out_v = torch.full((t_rows, ctx_len), -999.0, dtype=torch.float32, device=dev)
    out_r = torch.full((t_rows, ctx_len), -999.0, dtype=torch.float32, device=dev)
    dsa_indexer.score_mqa(q, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, ctx_len, out=out_v, write_masked_inf=False, verify_steps=steps)
    dsa_indexer.score_mqa(q, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, ctx_len, out=out_r, write_masked_inf=True, verify_steps=1)
    for row in range(t_rows):
        vl = int(positions[row].item()) + 1
        assert torch.equal(out_v[row, :vl], out_r[row, :vl])

    # 3. nf12 out_fp32 + .cs streaming loads
    w_bf = torch.randn((512, 1024), dtype=torch.bfloat16, device=dev) * 0.05
    wn = nf12.copy(w_bf)
    for m in (4, 16, 32):
        xm = torch.randn((m, 1024), dtype=torch.bfloat16, device=dev) * 0.1
        y_f32 = nf12.nf12_linear(xm, wn, splits=nf12.qkv_splits(512, 1024, xm.device), out_fp32=True)
        assert y_f32.dtype == torch.float32
        assert torch.allclose(y_f32, xm.float() @ w_bf.float().t(), atol=1e-2, rtol=1e-2)
