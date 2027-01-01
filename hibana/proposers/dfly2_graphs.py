"""CUDA graphs for NemoChonk DFly2 drafting (dense & sparse, greedy & sampled)."""

from __future__ import annotations

import torch

from hibana.engine import graph_set, sampling_rng
from hibana.engine.graphs import PinnedIndptrRing, capture_sizes, check_context_capacity
from hibana.kernels.sparse_mqa import alloc_splitk_workspace, verify_splits
from hibana.model.nemochonk.dfly2 import DFly2AttnSide, build_dfly_reuse_topk
from hibana.proposers.mtp_graphs import _PinnedTensorRing


class DFly2Graphs:
    """Fixed-shape `(batch, depth, variant, sampled)` CUDA graphs for `DFly2Proposer`."""

    def __init__(self, proposer, depths: dict[int, tuple[int, ...]] | None = None):
        self.proposer = proposer
        self.model = proposer.model
        self.device = proposer.context.device
        self.k = proposer.k
        self.max_context = proposer.context.max_context + proposer.k + 1
        self.variants = ("dense", "selecting") if self.max_context > self.model.target_index_topk else ("dense",)
        self._pool = torch.cuda.graph_pool_handle()

        if depths:
            rd = {int(d): tuple(sorted(set(bs))) for d, bs in depths.items() if int(d) >= 1 and bs}
        else:
            rd = {self.k: capture_sizes(proposer.context.max_batch)}
        self.round_depths: dict[int, tuple[int, ...]] = rd
        self.max_depth = max(rd)
        self.max_q = proposer.query_width(self.max_depth)
        self.sizes = tuple(sorted({b for bs in rd.values() for b in bs}))
        self._st: dict[int, dict] = {}
        self._graphs: dict[tuple[int, int, str, bool], torch.cuda.CUDAGraph] = {}
        self._out: dict[tuple[int, int, str, bool], dict] = {}

        max_b = max(self.sizes)
        self._indptr_ring = PinnedIndptrRing(max_b + 1) if self.device.type == "cuda" else None
        # Shared across buckets (graph replays never overlap). Dense graphs only run when
        # committed_len <= target_index_topk, so each sequence needs at most target_index_topk + max_q pages.
        self._dense_max_kv = min(self.max_context, self.model.target_index_topk + self.max_q)
        self._shared_kv_indices = torch.zeros(max_b * self._dense_max_kv, dtype=torch.int32, device=self.device)
        self._out_topk_w = ((self.model.target_index_topk + self.max_q + 31) // 32) * 32
        self._shared_reuse_topk = (
            torch.full((self.model.num_layers, max_b * self.max_q, self._out_topk_w), -1, dtype=torch.int32, device=self.device)
            if "selecting" in self.variants else None
        )
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count if self.device.type == "cuda" else 1
        max_rows = max_b * self.max_q
        self._sms = sms
        max_splits = max(verify_splits(b * proposer.query_width(d), sms, occupancy=2) for d, bs in rd.items() for b in bs)
        self._shared_splitk_ws = (
            alloc_splitk_workspace(max_rows, max_splits, heads=self.model.num_heads, device=self.device)
            if self.device.type == "cuda" else None
        )

    def _static(self, b: int) -> dict:
        d = self.device
        max_q = self.max_q
        st = {
            "req_slots": torch.zeros(b, dtype=torch.int32, device=d),
            "anchor_tokens": torch.zeros(b, dtype=torch.int64, device=d),
            "base_pos": torch.full((b,), -1, dtype=torch.int64, device=d),
            "active": torch.zeros(b, dtype=torch.bool, device=d),
            "query_pages": torch.full((b, max_q), -1, dtype=torch.int32, device=d),
            "kv_indptr": torch.zeros(b + 1, dtype=torch.int32, device=d),
            "kv_indices": self._shared_kv_indices[:b * self._dense_max_kv],
            "q_offsets": torch.arange(max_q, dtype=torch.int64, device=d),
            "batch_arange": torch.arange(b, dtype=torch.int64, device=d),
            "slots_ring": _PinnedTensorRing((b,), torch.int32) if d.type == "cuda" else None,
        }
        if self.proposer.sample:
            sp = torch.zeros((b, 5), dtype=torch.float32, device=d)
            sp[:, 0] = 1.0
            sp[:, 2] = 1.0
            sp[:, 3] = 1.0
            st.update({
                "sample_params": sp,
                "rng_base": torch.zeros((b, 2), dtype=torch.int64, device=d),
                "params_ring": _PinnedTensorRing((b, 5), torch.float32) if d.type == "cuda" else None,
                "rng_ring": _PinnedTensorRing((b, 2), torch.int64) if d.type == "cuda" else None,
            })
        return st

    def _forward(self, st: dict, b: int, depth: int, variant: str, sampled: bool) -> dict:
        p = self.proposer
        m = self.model
        q_w = p.query_width(depth)
        rows = b * q_w

        q_pages = st["query_pages"][:, :q_w]
        write_pages = q_pages.reshape(-1)
        splits = verify_splits(rows, self._sms, occupancy=2)
        ws = (
            (self._shared_splitk_ws[0][:rows, :splits], self._shared_splitk_ws[1][:rows, :splits])
            if self._shared_splitk_ws is not None else None
        )

        if variant == "selecting":
            assert self._shared_reuse_topk is not None
            out_w = ((m.target_index_topk + q_w + 31) // 32) * 32
            reuse_topk = self._shared_reuse_topk[:, :rows, :out_w]
            build_dfly_reuse_topk(
                reuse_topk, p.topk_pages, st["req_slots"], q_pages, st["active"],
                m.target_index_topk, q_w,
            )
            side = DFly2AttnSide(
                write_pages=write_pages, kv_pool=p.kv_pool, selecting=True,
                reuse_topk=reuse_topk, splits=splits, splitk_workspace=ws,
            )
        else:
            row_seq = st["row_seq", q_w]
            base = st["base_pos"]
            pos = torch.where(
                st["active"].unsqueeze(1),
                base.unsqueeze(1) + st["q_offsets"][:q_w].unsqueeze(0),
                -1,
            ).reshape(-1)
            side = DFly2AttnSide(
                write_pages=write_pages, kv_pool=p.kv_pool, selecting=False,
                kv_indices=st["kv_indices"], kv_indptr=st["kv_indptr"],
                row_seq=row_seq, positions=pos, splits=splits, splitk_workspace=ws,
            )

        use_fused_bb = (
            (sampled or p.hc_topk > 0)
            and m.can_forward_backbone_fused(st["anchor_tokens"], p.last_hidden)
        )
        if use_fused_bb:
            h_steps, h_proj_all, anchor_embed = m.forward_backbone_fused(
                st["anchor_tokens"], st["req_slots"], p.last_hidden, side, depth,
            )
            precomputed = (h_steps, h_proj_all)
            hidden = None
        else:
            target_hidden = p.last_hidden.index_select(0, st["req_slots"].to(torch.int64))
            input_ids = torch.full((b, q_w), m.mask_token_id, dtype=torch.int64, device=self.device)
            input_ids[:, 0] = st["anchor_tokens"]
            hidden, anchor_embed = m.forward_backbone(input_ids, target_hidden, side)
            precomputed = None

        if sampled:
            from hibana.kernels.draft_selection import sampled_lattice
            cand, scores = m.select_lattice(hidden, anchor_embed, depth, p.sample_width, precomputed=precomputed)
            tokens_s, laws = sampled_lattice(cand, scores, st["sample_params"], st["rng_base"])
            return {"drafts": tokens_s, "laws": laws, "supports": cand}

        if p.hc_topk > 0 and m.hidden_correction is not None:
            tokens_g, conf_p = m.select_greedy_kxk(
                hidden, anchor_embed, depth, p.hc_topk,
                with_confidence=p.with_confidence, batch_arange=st["batch_arange"], precomputed=precomputed,
            )
        else:
            assert hidden is not None
            tokens_g, conf_p = m.select_sequential(hidden, anchor_embed, depth, with_confidence=p.with_confidence)
        out = {"drafts": tokens_g}
        if p.with_confidence and conf_p is not None:
            out["confidence"] = torch.stack([conf_p, torch.zeros_like(conf_p)], dim=-1)
        return out

    def capture(self, log=None) -> None:
        by_b: dict[int, list[int]] = {}
        for depth, bs in self.round_depths.items():
            for b in bs:
                by_b.setdefault(b, []).append(depth)
        sample_modes = (False, True) if self.proposer.sample else (False,)

        for b in reversed(self.sizes):
            st = self._static(b)
            self._st[b] = st
            depths_b = sorted(by_b.get(b, ()), reverse=True)
            if not depths_b:
                continue
            for depth in depths_b:
                q_w = self.proposer.query_width(depth)
                st["row_seq", q_w] = torch.arange(b, dtype=torch.int32, device=self.device).repeat_interleave(q_w)
            st["req_slots"].zero_()
            st["anchor_tokens"].zero_()
            st["base_pos"].fill_(1)
            st["active"].fill_(True)
            st["query_pages"].fill_(-1)  # negative slots skip writes during capture
            self._indptr_ring.copy_counts(st["kv_indptr"], [self.max_q + 1] * b)
            st["kv_indices"][:b * (self.max_q + 1)].zero_()

            for depth in depths_b:
                for variant in self.variants:
                    for sampled in sample_modes:
                        def warm(d=depth, v=variant, s=sampled):
                            self._forward(st, b, d, v, s)

                        def body(d=depth, v=variant, s=sampled):
                            self._out[(b, d, v, s)] = self._forward(st, b, d, v, s)

                        self._graphs[(b, depth, variant, sampled)] = graph_set.capture(self._pool, body, warmup=warm)
            if log:
                log(f"  captured DFly2 draft graphs for batch {b}: depths {', '.join(map(str, sorted(depths_b)))}")

    def can_run(self, b: int, depth: int, selecting: bool) -> bool:
        if depth not in self.round_depths:
            return False
        if selecting and "selecting" not in self.variants:
            return False
        bs = self.round_depths[depth]
        return bool(bs) and b <= bs[-1]

    def run(
        self,
        requests,
        req_slots: list[int],
        anchor_tokens: torch.Tensor,
        positions: torch.Tensor,
        query_pages: torch.Tensor,
        depth: int,
        selecting: bool,
        sampled: bool,
    ):
        r = len(requests)
        size = graph_set.pick(self.round_depths[depth], r)
        st = self._st[size]
        q_w = self.proposer.query_width(depth)

        # Stage req_slots via pinned ring (zero sync).
        s_idx, s_buf = st["slots_ring"].next_buf()
        s_view = s_buf.numpy()
        for i, sl in enumerate(req_slots):
            s_view[i] = sl
        if size > r:
            s_view[r:] = 0
        st["slots_ring"].copy_to(s_idx, st["req_slots"])

        st["anchor_tokens"][:r].copy_(anchor_tokens)
        st["base_pos"][:r].copy_(positions)
        st["query_pages"][:r, :q_w].copy_(query_pages)
        if st.get("last_rows") != r or st.get("last_q") != q_w:
            st["active"][:r].fill_(True)
            st["active"][r:].fill_(False)
            if size > r:
                st["anchor_tokens"][r:].zero_()
                st["base_pos"][r:].fill_(-1)
                st["query_pages"][r:, :q_w].fill_(-1)
            st["last_rows"] = r
            st["last_q"] = q_w

        if not selecting:
            kv_list = [
                torch.cat([req.pages[:req.committed_len], query_pages[i]])
                for i, req in enumerate(requests)
            ]
            counts = [int(p.shape[0]) for p in kv_list]
            check_context_capacity(counts, self._dense_max_kv)
            indices = kv_list[0] if r == 1 else torch.cat(kv_list)
            self._indptr_ring.copy_counts(st["kv_indptr"], counts + [0] * (size - r))
            st["kv_indices"][:indices.shape[0]].copy_(indices)

        if sampled:
            width = self.proposer.sample_width
            p_idx, p_buf = st["params_ring"].next_buf()
            p_view = p_buf.numpy()
            for i, q in enumerate(requests):
                qp = q.params
                p_view[i, 0] = max(qp.temperature, 1e-6)
                p_view[i, 1] = qp.top_k if 0 < qp.top_k < width else 0
                p_view[i, 2] = qp.top_p
                p_view[i, 3] = float(qp.greedy)
                p_view[i, 4] = qp.min_p
            if size > r:
                p_view[r:, 0] = 1.0
                p_view[r:, 1] = 0.0
                p_view[r:, 2] = 1.0
                p_view[r:, 3] = 1.0
                p_view[r:, 4] = 0.0
            st["params_ring"].copy_to(p_idx, st["sample_params"])

            r_idx, r_buf = st["rng_ring"].next_buf()
            r_view = r_buf.numpy()
            base_offs = sampling_rng.offsets(requests, sampling_rng.DRAFT)
            for i, (q, off) in enumerate(zip(requests, base_offs)):
                r_view[i, 0] = q.rng_seed
                r_view[i, 1] = off
            if size > r:
                r_view[r:, :] = 0
            st["rng_ring"].copy_to(r_idx, st["rng_base"])

        variant = "selecting" if selecting else "dense"
        self._graphs[(size, depth, variant, sampled)].replay()
        out = self._out[(size, depth, variant, sampled)]
        drafts = out["drafts"][:r].clone()
        conf = out["confidence"][:r].clone() if ("confidence" in out and self.proposer.with_confidence) else None
        if sampled:
            return drafts, out["laws"][:r].clone(), out["supports"][:r].clone(), conf
        return drafts, None, None, conf

    @torch.inference_mode()
    def time_round(self, b: int, depth: int, context: int, rounds: int = 7) -> float:
        """Median ms of drafting `depth` tokens for batch bucket `b` at `context` cached tokens."""
        q_w = self.proposer.query_width(depth)
        kv_len = min(self.max_context, max(q_w + 1, context + q_w))
        variant = "selecting" if ("selecting" in self.variants and context > self.model.target_index_topk) else "dense"
        graph = self._graphs[(b, depth, variant, False)]
        st = self._st[b]
        vocab = self.model.vocab_size
        low = min(1000, vocab // 4)
        gen = torch.Generator(device=self.device).manual_seed(b * 131 + depth)

        st["req_slots"].zero_()
        st["anchor_tokens"].copy_(torch.randint(low, vocab, (b,), device=self.device, generator=gen))
        st["base_pos"].fill_(kv_len - q_w)
        st["active"].fill_(True)
        # Use target KV pool's padding pages so write_fp8_kv_cache does real writes without touching live pages.
        pad = self.proposer.kv_pool.pad_pages(b * q_w).to(torch.int32).view(b, q_w)
        st["query_pages"][:, :q_w].copy_(pad)
        st["last_rows"] = -1  # force real-run refresh

        num_pages = self.proposer.kv_pool.num_pages
        avail = max(1, num_pages - 1)
        if variant == "dense":
            kv_list = [((i * kv_len + torch.arange(kv_len, dtype=torch.int32, device=self.device)) % avail) + 1 for i in range(b)]
            self._indptr_ring.copy_counts(st["kv_indptr"], [kv_len] * b)
            st["kv_indices"][:b * kv_len].copy_(torch.cat(kv_list))
        else:
            topk = self.model.target_index_topk
            self.proposer.topk_pages[:, 0, :].copy_(
                (torch.arange(topk, dtype=torch.int32, device=self.device) % avail) + 1
            )
        try:
            return graph_set.time_replay(graph, rounds)
        finally:
            self.proposer.topk_pages[:, 0, :].fill_(-1)
            st["query_pages"].fill_(-1)
