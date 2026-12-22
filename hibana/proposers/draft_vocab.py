"""Reduced draft vocabulary: the ids a draft head may propose.

The MTP head reads the whole lm_head every draft step (262K rows on NemoChonk);
drafting over the most likely N ids reads N rows instead. The target still
verifies over the full vocabulary, so this changes speed, never output: a token
the draft cannot propose is one the target emits on its own.

For Tekken v15 (262K multilingual vocab), naive prefix 0..N-1 drops tens of
thousands of common pure-ASCII English/code tokens at ranks > 98K while keeping
rare CJK/Arabic/Cyrillic merges. Ranking all specials + raw bytes first, then
pure-ASCII tokens in BPE merge order, then Latin-extended tokens, then remaining
tokens in merge order preserves ~99.9% English/code/European coverage at half
the draft-head bandwidth.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import torch


def _tekken_ranked_ids(tekken_path: Path, size: int, vocab_size: int) -> torch.Tensor:
    target = min(int(size), int(vocab_size))
    data = json.loads(tekken_path.read_text(encoding="utf-8"))
    cfg = data.get("config", {})
    n_spec = int(cfg.get("default_num_special_tokens", 1000))
    vocab = data.get("vocab", [])
    # Always keep all special tokens (0..n_spec-1) and all 256 raw single-byte tokens.
    tier0: list[int] = list(range(min(n_spec + 256, vocab_size)))
    tier1_ascii: list[int] = []
    tier2_latin: list[int] = []
    tier3_other: list[int] = []
    for entry in vocab:
        rank = int(entry["rank"])
        tid = n_spec + rank
        if tid < n_spec + 256 or tid >= vocab_size:
            continue
        raw = base64.b64decode(entry["token_bytes"])
        if all(b < 128 for b in raw):
            tier1_ascii.append(tid)
        else:
            s = entry.get("token_str")
            if s and all(ord(c) < 0x250 for c in s):
                tier2_latin.append(tid)
            else:
                tier3_other.append(tid)
    picked = (tier0 + tier1_ascii + tier2_latin + tier3_other)[:target]
    return torch.tensor(sorted(picked), dtype=torch.int64)


def draft_vocab(snapshot: Path, size: int, vocab_size: int) -> torch.Tensor:
    tekken = Path(snapshot) / "tekken.json"
    if tekken.is_file() and not (Path(snapshot) / "tokenizer.json").is_file():
        return _tekken_ranked_ids(tekken, size, vocab_size)
    tok = json.loads((Path(snapshot) / "tokenizer.json").read_text())
    specials = [a["id"] for a in tok.get("added_tokens", []) if a["id"] < vocab_size]
    ranked = list(dict.fromkeys(specials + list(range(vocab_size))))
    return torch.tensor(sorted(ranked[:size]), dtype=torch.int64)
