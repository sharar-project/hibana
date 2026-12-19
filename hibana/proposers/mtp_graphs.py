"""Fixed-batch MTP graphs, including the first pending-token draft step."""

from __future__ import annotations

import torch

from hibana.proposers.mtp import draft_outputs

from hibana.target import DEFAULT_TARGET
from hibana.engine import graph_set
from hibana.engine.graphs import capture_sizes, check_context_capacity
from hibana.engine.spec_graphs import _prefill_wrapper


class DraftGraphs:
    """One-row-per-request graphs for every step, including the pending input."""

    sparse_mqa: bool = False

    def __init__(self, proposer):
        self.proposer = proposer
        self.mtp = proposer.head
        self.target = getattr(proposer, 'target', DEFAULT_TARGET)
        self.device = proposer.context.device
        self.k = proposer.k
        self.max_context = proposer.context.max_context + proposer.k
        self.sizes = capture_sizes(proposer.context.max_batch)
        self.sparse_mqa = bool(getattr(self.mtp, "USES_SPARSE_MQA", False))
        self.variants = (
            ("dense", "selecting")
            if self.sparse_mqa and self.max_context > getattr(self.mtp, "index_topk", 2048)
            else ("dense",)
        )
        self._pool = torch.cuda.graph_pool_handle()
        self._ws = None if self.sparse_mqa else torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=self.device)
        self._st: dict[int, dict] = {}
        self._graphs: dict = {}
        # plan() writes its schedule into the wrapper's pinned buffer and queues the copy to the device behind the
        # previous step's replay; the host plans every step of a round before the GPU reaches those copies, so with one
        # buffer a step could read a later step's schedule (it changes with the attended length). One pinned buffer per
        # step of a round (`run(step=)`), each reused only by the next round's same step, after the round's drafts ran.
        self._pinned: list[torch.Tensor] = []
        self._sparse_pinned: dict[tuple[int, int], torch.Tensor] = {}
        self._pad_kv = torch.zeros(2, dtype=torch.int32, device=self.device)

    def _static(self, b: int) -> dict:
        d = self.device
        st = {
            "tokens": torch.zeros(b, dtype=torch.int64, device=d),
            "hidden": torch.zeros(b, self.mtp.hidden_width, dtype=torch.bfloat16, device=d),
            "positions": torch.zeros(b, dtype=torch.int64, device=d),
            "pages": torch.zeros(b, dtype=torch.int32, device=d),
            "kv_indptr": torch.zeros(b + 1, dtype=torch.int32, device=d),
            "kv_indices": torch.zeros(b * self.max_context, dtype=torch.int32, device=d),
        }
        if self.sparse_mqa:
            from hibana.kernels.sparse_mqa import alloc_splitk_workspace, verify_splits

            sms = torch.cuda.get_device_properties(d).multi_processor_count if d.type == "cuda" else 1
            splits = verify_splits(b, sms)
            topk = int(getattr(self.mtp, "index_topk", 2048))
            scratch = None
            if self.max_context > topk:
                chunk_rows = max(1, min(b, (16 << 20) // (4 * max(1, self.max_context))))
                scratch = torch.empty((chunk_rows, self.max_context), dtype=torch.float32, device=d)
            st.update({
                "row_seq": torch.arange(b, dtype=torch.int32, device=d),
                "slots": torch.ones(b, dtype=torch.int32, device=d),
                "topk_out": torch.full((b, topk), -1, dtype=torch.int32, device=d),
                "scores_scratch": scratch,
                "splits": splits,
                "splitk_ws": alloc_splitk_workspace(b, splits, heads=self.mtp.num_heads, device=d),
            })
            return st
        st["qo_indptr"] = torch.arange(0, b + 1, dtype=torch.int32, device=d)
        st["last_page_len"] = torch.ones(b, dtype=torch.int32, device=d)
        st["qo_indptr_host"] = torch.arange(0, b + 1, dtype=torch.int32)
        st["last_page_len_host"] = torch.ones(b, dtype=torch.int32)
        st["indptr_host"] = torch.empty(b + 1, dtype=torch.int32)
        st["wrapper"] = _prefill_wrapper(self._ws, st)
        return st

    def _plan(self, st: dict, kv_all: list[torch.Tensor], step: int = 0) -> None:
        check_context_capacity([p.shape[0] for p in kv_all], self.max_context)
        b = len(kv_all)
        if self.sparse_mqa:
            host = self._sparse_pinned.get((b, step))
            if host is None:
                host = torch.empty(b + 1, dtype=torch.int32, pin_memory=self.device.type == "cuda")
                self._sparse_pinned[(b, step)] = host
            host_np = host.numpy()
            host_np[0] = 0
            total = 0
            for i, p in enumerate(kv_all):
                total += p.shape[0]
                host_np[i + 1] = total
            st["kv_indptr"].copy_(host, non_blocking=True)
            if total:
                if b == 1:
                    st["kv_indices"][:total].copy_(kv_all[0])
                else:
                    torch.cat(kv_all, out=st["kv_indices"][:total])
            return
        indptr = st.setdefault("indptr_host", torch.empty(b + 1, dtype=torch.int32))
        indptr_np = indptr.numpy()
        indptr_np[0] = 0
        total = 0
        for i, p in enumerate(kv_all):
            total += p.shape[0]
            indptr_np[i + 1] = total
        pages = kv_all[0] if b == 1 else torch.cat(kv_all)
        wrapper = st["wrapper"]
        if not self._pinned:
            self._pinned.append(wrapper._pin_memory_int_workspace_buffer)
        while len(self._pinned) <= step:
            self._pinned.append(torch.empty_like(self._pinned[0], pin_memory=True))
        wrapper._pin_memory_int_workspace_buffer = self._pinned[step]
        qo_indptr = st.setdefault("qo_indptr_host", torch.arange(0, b + 1, dtype=torch.int32))
        last_page_len = st.setdefault("last_page_len_host", torch.ones(b, dtype=torch.int32))
        self.mtp.attention.paged_prefill(st["wrapper"], qo_indptr, indptr, pages,
                                         last_page_len, causal=True, guard=False)  # graph-bound buffers

    def _forward(self, st: dict, variant: str = "dense"):
        """(hidden, argmax, confidence, candidates): with HIBANA_MTP_SAMPLE one head pass gives the candidates and the
        argmax their first, so greedy batches replay the same graph at the same cost."""
        mtp = self.mtp
        if self.sparse_mqa:
            mtp.bind_graph_buffers(
                kv_indices=st["kv_indices"],
                kv_indptr=st["kv_indptr"],
                row_seq=st["row_seq"],
                positions=st["positions"],
                max_len=self.max_context,
                selecting=(variant == "selecting"),
                scores_scratch=st["scores_scratch"],
                topk_out=st["topk_out"],
                splits=st["splits"],
                splitk_workspace=st["splitk_ws"],
                moe_slots=st["slots"],
            )
            d = mtp.forward_static(st["tokens"], st["hidden"], st["positions"], st["pages"])
        else:
            saved = mtp._attn
            mtp._attn = st["wrapper"]
            try:
                d = mtp.forward_static(st["tokens"], st["hidden"], st["positions"], st["pages"])
            finally:
                mtp._attn = saved
        p = self.proposer
        return d, *draft_outputs(mtp, d, p.with_confidence, p.sample_width if p.sample else 0)

    def capture(self, log=None) -> None:
        for b in self.sizes:
            st = self._static(b)
            self._plan(st, [torch.zeros(2, dtype=torch.int32, device=self.device) for _ in range(b)])

            if self.sparse_mqa:
                for variant in self.variants:
                    def body(v=variant):
                        h, tok, conf, cand = self._forward(st, variant=v)
                        st[("out_hidden", v)] = h
                        st[("out_argmax", v)] = tok
                        st[("out_confidence", v)] = conf
                        if cand is not None:
                            st[("out_ids", v)], st[("out_values", v)] = cand

                    self._graphs[(b, variant)] = graph_set.capture(
                        self._pool, body, warmup=lambda v=variant: self._forward(st, variant=v)
                    )
            else:
                def body():
                    st["out_hidden"], st["out_argmax"], st["out_confidence"], cand = self._forward(st)
                    if cand is not None:  # one graph for both: greedy batches leave the candidates unread
                        st["out_ids"], st["out_values"] = cand

                self._graphs[b] = graph_set.capture(self._pool, body, warmup=lambda: self._forward(st))
            self._st[b] = st
            if log:
                log(f"  captured draft graph for batch {b}")

    def pick(self, b: int) -> int:
        return graph_set.pick(self.sizes, b)

    def run(self, tokens: torch.Tensor, hidden: torch.Tensor, positions: torch.Tensor, pages: torch.Tensor, kv_all: list[torch.Tensor],
            step: int = 0):
        """One draft step (`step`: its index in the round, for the plan's pinned buffer)."""
        b = tokens.shape[0]
        size = self.pick(b)
        st = self._st[size]
        st["tokens"][:b].copy_(tokens)
        st["hidden"][:b].copy_(hidden)
        st["positions"][:b].copy_(positions)
        st["pages"][:b].copy_(pages)
        if st.get("_last_b") != b:
            if self.sparse_mqa:
                st["slots"][:b].fill_(1)
                if size > b:
                    st["slots"][b:].zero_()
            if size > b:
                st["tokens"][b:].zero_()
                st["positions"][b:].zero_()
                st["pages"][b:].copy_(self.mtp.kv.pad_pages(size - b))  # distinct pages: rows writing one page race
            st["_last_b"] = b
        kv_plan = [*kv_all, *([self._pad_kv] * (size - b))] if size > b else kv_all
        self._plan(st, kv_plan, step)
        if self.sparse_mqa:
            max_kv = max((int(p.shape[0]) for p in kv_all), default=0)
            variant = "selecting" if ("selecting" in self.variants and max_kv > self.mtp.index_topk) else "dense"
            self._graphs[(size, variant)].replay()
            self._last = (size, variant)
            conf = st[("out_confidence", variant)]
            return (
                st[("out_hidden", variant)][:b],
                st[("out_argmax", variant)][:b],
                conf[:b] if conf is not None else None,
            )
        self._graphs[size].replay()
        self._last = size
        conf = st["out_confidence"]
        return st["out_hidden"][:b], st["out_argmax"][:b], conf[:b] if conf is not None else None

    def candidates(self, b: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The last replay's candidates (ids, logits) [b, r], borrowed until the next replay (HIBANA_MTP_SAMPLE)."""
        if isinstance(self._last, tuple):
            size, variant = self._last
            st = self._st[size]
            return st[("out_ids", variant)][:b], st[("out_values", variant)][:b]
        st = self._st[self._last]
        return st["out_ids"][:b], st["out_values"][:b]
