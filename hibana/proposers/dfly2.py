"""DFly2 proposer adapter for NemoChonk.

Shares the target's FP8 528B Sparse MQA KV cache at `target_kv_layers` and
reuses the target indexer's top-k physical page selections at
`target_index_layer`, adding zero per-token draft KV memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch

from hibana.engine.config import current
from hibana.engine.contracts import Capabilities, FeatureRequest, ProposerContext, ProposerRequirements
from hibana.engine.rejection import Proposal, sample_lattice
from hibana.engine.upload import upload
from hibana.model.nemochonk.dfly2 import DFly2AttnSide, NemoChonkDFly2Model, build_dfly_reuse_topk

MAX_DFLY2_DEPTH = 16
SAMPLE_WIDTH = 16  # conditional lattice candidate width for sampled requests (<= 32 for sampled_lattice)


@dataclass
class DFly2State:
    slot: int
    draft_pos: int = 0
    pending_token: int | None = None
    has_topk: bool = False


class DFly2Proposer:
    """Block-parallel DFly2 proposer sharing NemoChonk's sparse-MQA KV cache and indexer selections."""

    def __init__(self, model: NemoChonkDFly2Model, context: ProposerContext, k: int = 7):
        if not 1 <= k <= MAX_DFLY2_DEPTH:
            raise ValueError(f"DFly2 depth must be in [1, {MAX_DFLY2_DEPTH}], got {k}")
        self.model = model
        self.head = model  # `DraftHeadChoice` protocol (`head.set_draft_head`)
        self.context = context
        self.k = k
        self.target = model.target
        cfg = current()
        self.hc_topk: int = cfg.dfly_hc_topk
        self.sample: bool = True
        self.sample_width: int = min(SAMPLE_WIDTH, self.hc_topk) if self.hc_topk > 0 else SAMPLE_WIDTH
        self.with_confidence: bool = bool(cfg.trace_confidence and model.confidence_weight is not None)

        device = context.device
        self.kv_pool = None
        self.free_slots = list(range(context.max_batch, 0, -1))
        # Slot 0 is dummy padding (written by padded rows in device acceptance, never owned by a request).
        self.last_hidden = torch.zeros((context.max_batch + 1, model.hidden_size), dtype=torch.bfloat16, device=device)
        self.topk_pages = torch.full(
            (model.num_layers, context.max_batch + 1, model.target_index_topk),
            -1, dtype=torch.int32, device=device,
        )
        self._arange = torch.arange(context.max_batch, dtype=torch.int64, device=device)
        self.graphs = None
        self.cache_identity = (
            self.target.model_id,
            self.target.model_revision,
            "dfly2",
            model.target_kv_layers,
            model.target_index_layer,
            model.source,
        )
        self.requirements = ProposerRequirements(
            "dfly2",
            FeatureRequest(final_norm=True, index_layers=tuple(dict.fromkeys(model.target_index_layer))),
            persistent_bytes=self.bytes,
            greedy_only=False,
            max_depth=MAX_DFLY2_DEPTH,
            capabilities=Capabilities(
                device_feedback=True,
                draft_head=getattr(model, "DRAFT_HEADS", False),
                short_drafts=True,
                batched_commit=True,
                shared_kv=True,
            ),
        )

    @property
    def bytes(self) -> int:
        extra = (
            self.last_hidden.numel() * self.last_hidden.element_size()
            + self.topk_pages.numel() * self.topk_pages.element_size()
        )
        return self.model.bytes + extra

    def bind_kv_pool(self, kv_pool) -> None:
        if kv_pool.page_size != 1:
            raise ValueError("DFly2 requires a KV pool with page_size == 1")
        for lid in self.model.target_kv_layers:
            if lid not in kv_pool.k:
                raise ValueError(f"DFly2 target_kv_layer {lid} is missing from KvPool")
        self.kv_pool = kv_pool

    def _state(self, req) -> DFly2State:
        if req.proposer_state is None:
            if not self.free_slots:
                raise RuntimeError("DFly2 request capacity exceeded")
            req.proposer_state = DFly2State(self.free_slots.pop())
        if not isinstance(req.proposer_state, DFly2State):
            raise TypeError("request belongs to another proposer")
        return req.proposer_state

    def query_width(self, depth: int) -> int:
        return depth if self.model.sample_from_anchor else depth + 1

    def ingest_prefill(self, req, new_ids, start, result) -> None:
        state = self._state(req)
        norm_rows = result["norm"]
        end = start + len(new_ids)
        self.last_hidden[state.slot].copy_(norm_rows[-1])
        state.draft_pos = end

        feats = result.get("features")
        if end > self.model.target_index_topk:
            if not feats:
                raise ValueError(
                    f"DFly2 requires target indexer features when prefill length {end} exceeds "
                    f"target_index_topk ({self.model.target_index_topk})"
                )
            # Prefill indexer emits local positions in [0, end - 1]; map to physical pages in KvPool.
            pages = req.pages[:end]
            for d, lid in enumerate(self.model.target_index_layer):
                local = feats[lid][-1]
                valid = local >= 0
                safe = local.clamp(0, max(0, end - 1)).long()
                mapped = torch.where(valid, pages[safe], -1).to(torch.int32)
                self.topk_pages[d, state.slot].copy_(mapped)
            state.has_topk = True
        else:
            state.has_topk = False

    def start(self, req, token: int) -> None:
        state = self._state(req)
        state.pending_token = int(token)

    def ready(self, req) -> bool:
        state = req.proposer_state
        return isinstance(state, DFly2State) and state.pending_token is not None

    def _ensure_sparse_topk(self, requests, states: list[DFly2State]) -> None:
        """Populate `topk_pages` for any short (`<= target_index_topk`) request joining a sparse batch."""
        for req, state in zip(requests, states):
            if not state.has_topk:
                n = req.committed_len
                if n > self.model.target_index_topk:
                    raise ValueError(
                        f"DFly2 sparse batch missing target top-k pages for request with committed_len={n} "
                        f"(> target_index_topk={self.model.target_index_topk})"
                    )
                self.topk_pages[:, state.slot, :].fill_(-1)
                if n > 0:
                    p = req.pages[:n].to(device=self.context.device, dtype=torch.int32)
                    self.topk_pages[:, state.slot, :n].copy_(p.unsqueeze(0))
                state.has_topk = True

    def propose(self, requests, pages: torch.Tensor, inputs, *, graphs: bool, depth: int | None = None) -> Proposal:
        """Draft `[batch, depth]` tokens in one DFly2 forward + KxK hidden correction."""
        assert self.kv_pool is not None, "DFly2Proposer.bind_kv_pool() must be called before propose()"
        depth = self.k if depth is None else depth
        q_width = self.query_width(depth)
        batch = len(requests)
        device = self.context.device
        states = [self._state(req) for req in requests]
        for req, state in zip(requests, states):
            pos = req.context_len - 1
            if state.draft_pos != pos or state.pending_token != req.output_ids[-1]:
                raise ValueError("DFly2 pending input does not match committed prefix")

        max_committed = max((req.committed_len for req in requests), default=0)
        selecting = max_committed > self.model.target_index_topk
        if selecting:
            self._ensure_sparse_topk(requests, states)

        sampled = self.sample and any(not r.params.greedy for r in requests)
        req_slots = [state.slot for state in states]
        query_pages = pages[:, :q_width].to(torch.int32).contiguous()

        if graphs and self.graphs is not None and self.graphs.can_run(batch, depth, selecting):
            drafts, laws, supports, conf = self.graphs.run(
                requests, req_slots, inputs.tokens, inputs.positions, query_pages,
                depth, selecting, sampled,
            )
            if sampled:
                return Proposal(drafts, laws, supports, confidence=conf)
            return Proposal(drafts, confidence=conf)

        # ---- Eager path (used in tests, CPU checks, or uncaptured shapes) ----
        slots_t = upload(req_slots, torch.int32, device)
        target_hidden = self.last_hidden.index_select(0, slots_t)
        input_ids = torch.full((batch, q_width), self.model.mask_token_id, dtype=torch.int64, device=device)
        input_ids[:, 0] = inputs.tokens
        write_pages = query_pages.reshape(-1)

        if selecting:
            out_w = ((self.model.target_index_topk + q_width + 31) // 32) * 32
            reuse_topk = torch.full((self.model.num_layers, batch * q_width, out_w), -1, dtype=torch.int32, device=device)
            active = torch.ones(batch, dtype=torch.bool, device=device)
            build_dfly_reuse_topk(
                reuse_topk, self.topk_pages, slots_t, query_pages, active,
                self.model.target_index_topk, q_width,
            )
            side = DFly2AttnSide(
                write_pages=write_pages, kv_pool=self.kv_pool, selecting=True, reuse_topk=reuse_topk,
            )
        else:
            kv_list = [
                torch.cat([req.pages[:req.committed_len], query_pages[i]])
                for i, req in enumerate(requests)
            ]
            kv_lens = [int(p.shape[0]) for p in kv_list]
            kv_indices = kv_list[0] if batch == 1 else torch.cat(kv_list)
            kv_indices = kv_indices.to(device=device, dtype=torch.int32).contiguous()
            kv_indptr = upload([0, *accumulate(kv_lens)], torch.int32, device)
            row_seq = upload([i for i in range(batch) for _ in range(q_width)], torch.int32, device)
            positions = (inputs.positions.unsqueeze(1) + torch.arange(q_width, dtype=torch.int64, device=device)).reshape(-1)
            side = DFly2AttnSide(
                write_pages=write_pages, kv_pool=self.kv_pool, selecting=False,
                kv_indices=kv_indices, kv_indptr=kv_indptr, row_seq=row_seq, positions=positions,
            )

        hidden, anchor_embed = self.model.forward_backbone(input_ids, target_hidden, side)

        if sampled:
            cand, scores = self.model.select_lattice(hidden, anchor_embed, depth, self.sample_width)
            if cand.is_cuda:
                from hibana.engine import sampling_rng
                from hibana.kernels.draft_selection import sampled_lattice
                w = cand.shape[-1]
                params = sampling_rng.rows(
                    "dfly2-params",
                    [[max(r.params.temperature, 1e-6), r.params.top_k if 0 < r.params.top_k < w else 0,
                      r.params.top_p, float(r.params.greedy), r.params.min_p] for r in requests],
                    torch.float32, device,
                )
                rng = sampling_rng.rows(
                    "dfly2-rng",
                    [[r.rng_seed, o] for r, o in zip(requests, sampling_rng.offsets(requests, sampling_rng.DRAFT))],
                    torch.int64, device,
                )
                tokens_s, laws = sampled_lattice(cand, scores, params, rng)
            else:
                tokens_s, laws = sample_lattice(cand, scores, [r.params for r in requests], [r.generator for r in requests])
            return Proposal(tokens_s, laws, cand)

        if self.hc_topk > 0 and self.model.hidden_correction is not None:
            tokens_g, conf_p = self.model.select_greedy_kxk(
                hidden, anchor_embed, depth, self.hc_topk,
                with_confidence=self.with_confidence, batch_arange=self._arange,
            )
        else:
            tokens_g, conf_p = self.model.select_sequential(
                hidden, anchor_embed, depth, with_confidence=self.with_confidence,
            )
        conf_trace = None
        if self.with_confidence and conf_p is not None:
            # Trace format expects [B, k, 2]: (p1, margin); put confidence_head probability in p1 and 0 in margin.
            conf_trace = torch.stack([conf_p, torch.zeros_like(conf_p)], dim=-1)
        return Proposal(tokens_g, confidence=conf_trace)

    def accepted_batch(self, requests, emitted, features) -> None:
        if not 0 < len(requests) == len(emitted) <= self.context.max_batch:
            raise ValueError("invalid DFly2 feedback batch")
        for row, (req, tokens) in enumerate(zip(requests, emitted)):
            state = self._state(req)
            count = len(tokens)
            if (
                not 1 <= count <= self.k + 1
                or state.pending_token is None
                or state.draft_pos != req.committed_len - count
                or features.norm is None
                or features.norm.shape[0] <= row
                or features.norm.shape[1] < count
            ):
                raise ValueError("DFly2 feedback does not follow the pending input")
            last = count - 1
            self.last_hidden[state.slot].copy_(features.norm[row, last])
            state.draft_pos = req.committed_len
            state.pending_token = None if req.finished else int(tokens[-1])
            if state.draft_pos > self.model.target_index_topk:
                if not features.layers:
                    raise ValueError("DFly2 expected target indexer top-k features past target_index_topk")
                for d, lid in enumerate(self.model.target_index_layer):
                    self.topk_pages[d, state.slot].copy_(features.layers[lid][row, last])
                state.has_topk = True
            else:
                state.has_topk = False

    # ---- DeviceFeedback protocol (HIBANA_DEVICE_ACCEPT=1) ----
    def accepted_prepare(self, requests):
        if not 1 <= len(requests) <= self.context.max_batch:
            raise ValueError("invalid DFly2 feedback batch")
        states = [self._state(req) for req in requests]
        if any(s.pending_token is None or s.draft_pos != req.committed_len for s, req in zip(states, requests)):
            raise ValueError("DFly2 feedback does not follow the pending input")
        return [req.committed_len for req in requests], [s.slot for s in states]

    def feedback_device(self, features, starts, ring_slots, counts, steps, *, norm=None, tokens=None, pages=None) -> None:
        """Gather each request's last accepted post-norm hidden state and target top-k pages on device."""
        del tokens, pages
        b = starts.shape[0]
        last_idx = (counts - 1).clamp(min=0)
        slots = ring_slots.to(torch.int64)
        rows = norm[:b * steps].view(b, steps, -1)
        picked_h = rows[self._arange[:b], last_idx]
        self.last_hidden.index_copy_(0, slots, picked_h)
        if features:
            flat_idx = self._arange[:b] * steps + last_idx
            for d, lid in enumerate(self.model.target_index_layer):
                if lid in features:
                    picked_tk = features[lid].index_select(0, flat_idx)
                    self.topk_pages[d].index_copy_(0, slots, picked_tk)

    def accepted_publish(self, requests, emitted) -> None:
        for req, tokens in zip(requests, emitted):
            state = self._state(req)
            count = len(tokens)
            if not 1 <= count <= self.k + 1 or state.draft_pos != req.committed_len - count:
                raise ValueError("DFly2 feedback does not follow the pending input")
            state.draft_pos = req.committed_len
            state.pending_token = None if req.finished else int(tokens[-1])
            state.has_topk = state.draft_pos > self.model.target_index_topk

    def prepare_release(self, req, snapshot) -> None:
        del req, snapshot

    def release(self, req) -> None:
        state = req.proposer_state
        if isinstance(state, DFly2State):
            self.free_slots.append(state.slot)
        req.proposer_state = None

    def capture_graphs(self, log=None, depths=None) -> None:
        from hibana.proposers.dfly2_graphs import DFly2Graphs
        self.graphs = DFly2Graphs(self, depths=depths)
        self.graphs.capture(log=log)
