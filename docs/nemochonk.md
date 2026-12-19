# NemoChonk-Nano-95B-A7B-Preview in Hibana

`hibana serve nemochonk` serves `mistralai/NemoChonk-Nano-95B-A7B-Preview` (revision `b1522905`) on one NVIDIA GB10 on
port `30009` (`nemochonk-95b` is an alias; service `hibana-nemochonk`). The checkpoint is pinned in
`hibana/model/nemochonk/config.py` (63.28 GB across four consolidated safetensors shards with `params.json`,
`tekken.json` and `consolidated.safetensors.index.json`). Settings: `TARGET_SETTINGS` and `nemochonk_defaults` in
[hibana/launch/settings.py](../hibana/launch/settings.py).

```bash
hibana serve nemochonk
hibana serve nemochonk --exact
hibana chat nemochonk
```

## The model as served

72 sublayers (`hybrid_layer_pattern`) collapse into 40 decoder blocks (`hidden_size = 3072`, `vocab_size = 262,144`,
`max_position_embeddings = 1,048,576`, served up to `262,144`), connected by 3-stream wide residuals (`num_residuals = 3`,
`max_forget = 0.1`):

- **32 Gated Delta Product (GDP) blocks (`M`)**: `24` QK/V heads (`qk_head_dim = 128`, `v_head_dim = 64`),
  `num_householder = 3` Householder delta-rule updates per token, causal depthwise `conv1d` (`kernel = 4`,
  `conv_dim = 16,896`), `RMSNormGated` (`group_size = 64`, SiLU gate), all weights in BF16.
- **8 Sparse MQA NoPE attention blocks (`*`, blocks 3, 7, 12, 17, 22, 27, 32, 36)**: `16` query heads, `1` KV head,
  `head_dim = 256`, no positional encoding, MXFP8 (`float8_e4m3fn` with E8M0 block-32 scales) projections (`wq`, `wk`,
  `wv`, `wo`), and a 4-head Lightning Indexer (`head_dim = 128`, `topk = 2048`, MXFP8 `wq_b`, BF16 `wk`/`weights_proj`).
- **FFN across the 40 blocks**:
  - **4 dense Clamped-ReLU² FFNs (`-`, blocks 0, 1, 38, 39)**: `hidden_dim = 12,288`, `clamp_scale = 16.0`, MXFP8.
  - **28 Shortcut Latent MXFP4 MoE blocks (`E`)**: `512` non-gated routed experts (`intermediate = 4,096`, `latent = 768`,
    top `10`), `NORMALIZED_SIGMOID` routing with `score`-space `router_biases` and `routed_scale = 3.16`. The routed path
    reads the 3-stream shortcut from the block's entry before the mixer writes; the MXFP8 shared expert reads the
    post-mixer residual, and both sum into the FFN wide-residual write.
  - **8 mixer-only blocks (`none`, blocks 2, 6, 11, 16, 21, 26, 31, 35)**: mixer followed directly by another mixer.
- **Embeddings and output head**: untied `tok_embeddings.weight` (`BF16`) and `output.weight` (`[262144, 3072]`, FP32
  logits). `exact` keeps `output.weight` in BF16 (`1.61 GB`); `fast` and `throughput` serve calibrated 3-bit decode
  copies with MXFP8 prefill via `HIBANA_NEMOCHONK_LM_HEAD=w3` (`HIBANA_NEMOCHONK_LM_HEAD=fp8` selects MXFP8 only, `0.83 GB`).
- **In-checkpoint MTP head (`mtp_`)**: `mtp_linear` (`6144 -> 3072`, MXFP8) over normalized token embedding and target
  hidden state, followed by one single-stream decoder layer (`mtp_layers.0`: BF16 Sparse MQA + 132 B/tok FP8 indexer +
  Shortcut Latent MXFP4 MoE) sharing the target vocabulary head.

The consolidated loader ([hibana/weights/mistral.py](../hibana/weights/mistral.py)) streams one shard at a time and
calls `posix_fadvise(POSIX_FADV_DONTNEED)` immediately after each shard closes so page-cache growth stays bounded on
unified memory.

## Package

| File | Role |
|---|---|
| `config.py` | pinned checkpoint, `hybrid_layer_pattern` parser, `params.json` validator, load peak estimate |
| `model.py` | `NemoChonk`: decoder blocks, `head_logits()` / `logits()`, `Mxfp8Linear` `output` option, `load_nemochonk()` |
| `wide_residual.py` | `WideResidualConnection`, `WideResidualReadout`, fused write + dual read + RMSNorm + MXFP8 quant |
| `gdp.py` | `NemoChonkGdp`: decode, verify, prefill, and `AcceptedState` commit for `num_householder = 3` |
| `attention.py` | `NemoChonkIndexer` (UE8M0 FP8 scoring, top-2048) and `NemoChonkAttention` (528 B/tok FP8 Sparse MQA) |
| `moe.py` | `NemoChonkDenseFfn` and `NemoChonkShortcutMoe` (MXFP4 experts + `route_budget` sharing) |
| `extras.py` | `NemoChonkExtras`: static graph page tables (`kv_indices`, `kv_indptr`, `row_seq`) for `dense` and `selecting` |
| `mtp.py` | `NemoChonkMtpHead`: BF16 Sparse MQA + FP8 indexer `page_aux` + single-stream Shortcut MoE |
| `tokenizer.py` | `TekkenTokenizer` (Tekken v15, `xgrammar` adapter) and `MistralChatTemplate` |
| `vision.py` | `PixtralVision`: optional Pixtral vision encoder (`HIBANA_VISION=1`) |

## State and caches

- **Target KV and indexer (`KvPool`)**: FP8 only (`HIBANA_KV_FORMAT=fp8`; `nvfp4` and simulated formats are rejected).
  Each full-attention token stores `528` bytes in `kv.k[lid]` (`[K0_e4m3(128)|K1_e4m3(128)|V0_e4m3(128)|V1_e4m3(128)|4x fp32 scales]`,
  with `kv.v[lid] = None`) and `132` bytes of UE8M0 FP8 indexer key in `kv.page_aux[f"idx.{lid}"]`, totaling
  `5,280 B/tok` across the 8 attention layers. Both `DecodeGraphs` and `VerifyGraphs` bypass FlashInfer workspaces and
  run native `dense` (`L <= 2048`) and `selecting` (`L > 2048`) CUDA graphs.
- **GDP recurrent state (`StatePool`)**: `fp32` only (`HIBANA_SSM_STATE=fp32`; `int8`/`int4`/`fp16_sr` are rejected).
  Each slot holds `[24, 64, 128]` FP32 `ssm` state (`24.0 MiB`) plus `[16896, 3]` BF16 `conv` state (`3.09 MiB`) across
  32 GDP layers. Speculative commits replay `gdp_commit` (`hibana/kernels/gdp.py`) bit-for-bit against verification.
- **MTP KV and SSD tier**: `NemoChonkMtpHead` allocates BF16 KV (`1,024 B/tok`) plus `132 B/tok` FP8 indexer `page_aux`
  (`idx.0`). `MtpProposer.stored_pages()` exports `draft.0.k`, `draft.0.v`, and `draft.paux.idx.0`, while `SsdTier`
  skips `None` target `v` pools, so cached prefixes past `2,048` tokens restore both target and MTP indexer state from
  SSD bit-for-bit.

## Native GB10 kernels and rooflines

All twelve NemoChonk kernel families (K1-K12) are implemented natively in `hibana/kernels/` and `hibana/kernels/csrc/`
(`wide_residual.cu`, `gdp.cu`, `dsa_indexer.cu`, `sparse_mqa.cu`, `mxfp4_moe.cu`, `mxfp8.py`, `gdp_prefill.py`).
Measured on NVIDIA GB10 (empirical ceilings: `231.07 GB/s` DRAM, `93.17` BF16 /
`196.50` FP8 / `183.42` MXFP8 / `297.56` MXFP4 TFLOPS):

| Kernel | Case | Latency (us) | Achieved | Roofline % |
|---|---|---:|---:|---:|
| K1 Wide residual fused | `T=16` / `T=2048` | `2.27` / `487.92` | `346.60` / `206.31 GB/s` | `150.0%` / `89.3%` |
| K2 GDP prep / prefill conv1d | `M=1` / `T=2048` | `3.73` / `691.14` | `284.73` / `200.46 GB/s` | `123.2%` / `86.8%` |
| K3 GDP decode / verify | `M=1` / `M=4` | `7.46` / `8.11` | `215.93` / `212.18 GB/s` | `93.5%` / `91.8%` |
| K7 Sparse MQA FP8 / BF16 | `M=1, K=2048` / `T=2048` prefill | `14.36` / `18.55` / `811.31` | `76.5` / `113.9 GB/s` / `42.35 TF` | `33.1%` / `49.3%` / `45.5%` |
| K8 MXFP8 linear | `attn_wo` `M=1` / `M=2048` | `59.75` / `445.52` | `217.37 GB/s` / `115.68 TF` | `94.1%` / `63.1%` |
| K9 MXFP4 MoE (`E=512, topk=10`) | `M=1` / `M=4` / `M=2048` | `141.42` / `561.85` / `12040.54` | `236.37` / `232.02` / `142.65 GB/s` | `102.3%` / `100.4%` / `61.7%` |
| K11 `lm_head` BF16 / MXFP8 / `w2` | `M=1` | `9547.49` / `4181.21` / `978.61` | `168.81` / `192.73` / `233.06 GB/s` | `73.1%` / `83.4%` / `100.9%` |
| K12 Dense ReLU² FFN | `M=1` / `M=2048` | `336.39` / `2351.09` | `231.51 GB/s` / `131.59 TF` | `100.2%` / `71.7%` |

## Serving profiles and MTP

NemoChonk enables speculative decoding by default with its in-checkpoint MTP head (`HIBANA_PROPOSER=mtp`, `HIBANA_SPEC=6`
in `fast` and `throughput`, `HIBANA_SPEC=3` in `exact`) and a 2-bit shortlist draft head (`HIBANA_DRAFT_HEAD=w2`,
`HIBANA_DRAFT_HEAD_RESCORE=16`: rescoring the top 16 candidates against the target's MXFP8 `output` rows in FP32;
`HIBANA_DRAFT_HEAD=w3` with top-8 rescore is used in `exact` and supported in all profiles). In `exact`, GDP decode and
verification use lossless 12-bit weight copies (`HIBANA_NEMOCHONK_TRUNK=nf12`, covering up to `nf12.MAX_ROWS=48` rows
via `kernels/nf12.py` while keeping BF16 copies for prefill and larger batches; `HIBANA_NEMOCHONK_TRUNK=bf16` is also supported).
In `fast` and `throughput`, `HIBANA_NEMOCHONK_TRUNK=fp8` runs MXFP8 prefill while `HIBANA_W3_DECODE=1` serves
calibrated 3-bit (`W3-GPTQ`) copies for `<=64`-row decode/verify (auto-fetched and imported on first serve from
`shadowpa0327/NemoChonk-Nano-95B-A7B-W3-GPTQ`, ~36 GiB packed: all 40 mixers, all 28 routed MoE layers / 14,336 experts
with per-expert `lloyd`/`zero8` LUTs, and the LM head when `HIBANA_NEMOCHONK_LM_HEAD=w3`, with `HIBANA_NEMOCHONK_LM_HEAD=fp8`
keeping the MXFP8 LM head and latent MoE projections always kept on trunk precision). Expert sharing (`HIBANA_MOE_KEEP=6`,
`HIBANA_MOE_BUDGET=24:128`) caps each decode/verify forward at `min(128, 24 x requests)` distinct experts across the 512
routed experts while keeping at least 6 guaranteed experts per token whenever the cap permits.
`RaggedVerifyGraphs` (`HIBANA_SPEC_POLICY=budget`) is not supported.

The profiles (`nemochonk_defaults` in [hibana/launch/settings.py](../hibana/launch/settings.py)):

| Profile | Settings |
|---|---|
| `exact` | `HIBANA_SPEC=3`, `HIBANA_DRAFT_HEAD=w3`, `HIBANA_NEMOCHONK_TRUNK=nf12`, `HIBANA_MAX_BATCH=4`, `HIBANA_NEMOCHONK_LM_HEAD=bf16`, `HIBANA_ACCEPT_DEFAULT=off`, `HIBANA_ACCEPT_SOFT=0`, `HIBANA_DEVICE_ACCEPT=0`, `HIBANA_MOE_KEEP=0`, `HIBANA_MOE_BUDGET=0`, `HIBANA_SSM_STATE=fp32`, `HIBANA_KV_FORMAT=fp8`, `HIBANA_SSD=1` |
| `fast` | `HIBANA_SPEC=6`, `HIBANA_SPEC_DEPTHS=2:5,4:4`, `HIBANA_SPEC_STEP_COST=0.10`, `HIBANA_SPEC_ADAPTIVE_BATCH=8` (adaptive drafting up to 6 at batch 1, capped at 5 for batch 2 and 4 for batch 3-8), `HIBANA_DRAFT_HEAD=w2`, `HIBANA_DRAFT_HEAD_RESCORE=16`, `HIBANA_NEMOCHONK_LM_HEAD=w3`, `HIBANA_NEMOCHONK_TRUNK=fp8`, `HIBANA_W3_DECODE=1`, `HIBANA_DEVICE_ACCEPT=1`, `HIBANA_MTP_SAMPLE=1`, `HIBANA_ACCEPT_DEFAULT=2:0.5`, `HIBANA_ACCEPT_SOFT=0.25`, `HIBANA_ACCEPT_SOFT_GATE=3:2.0`, `HIBANA_MOE_KEEP=6`, `HIBANA_MOE_BUDGET=24:128`, `HIBANA_MAX_BATCH=4` |
| `throughput` | `fast` with `HIBANA_MAX_BATCH=16` and `HIBANA_SPEC_DEPTHS=2:5,4:4,8:4,16:3` (adaptive through batch 8, fixed depth 3 at batch 9-16) |

### Verified quality and speed (`W3-GPTQ`, `6 / 24:128`, `3:2:0.25`)

Measured on NVIDIA GB10 (`W3-GPTQ` calibrated checkpoint, `min_p=0.005`, `T=1.0, top_p=1.0`, `reasoning_effort=high`, `64K` cap for LiveCodeBench v6; `speedbench-v1`, `effort=low` for throughput):

- **GPQA Diamond (198 problems, `high`, `64K`, C=8)**: `exact` **`88.9%` (`176/198`)** vs `throughput` (`W3-GPTQ`, `6/24:128`, `lm_head=w3`, `3:2:0.25`) **`89.4%` (`177/198`)** (`+0.5 pp [-3.3, +4.3]`, `p = 1.000`).
- **LiveCodeBench v6 (175 problems, `high`, `64K`, C=8)**: `exact` (`bf16`) **`86.9%` (`152/175`)** vs `W3-GPTQ + 3:2:0.25 + 6/24:128` **`84.6%` (`148/175`)** (`-2.3 pp [-5.8, +1.2]`, `p = 0.344`, `0` compile errors). Tighter caps (`6 / 24:96` and `4 / 16:48`) both dropped to `80.6%` (`p <= 0.013`).
- **ToolEval (69 scenarios, `high`, greedy, C=8)**: `exact` (`nf12`) **`95/100`** (`131/138` pts) vs `throughput` (`W3-GPTQ`, `6/24:128`, `lm_head=w3`) **`93/100`** (`129/138` pts, both ★★★★★ Excellent).
- **IFBench (300 prompts, `high`, `64K`, C=8)**: `exact` (`nf12`) **`83.3%`** loose (`250/300`) / `77.7%` strict (`233/300`) vs `throughput` (`W3-GPTQ`) **`80.7%`** loose (`242/300`) / `72.7%` strict (`218/300`) (loose `-2.7 pp [-7.1, +1.8]`, `p = 0.302`).
- **MMLU-Pro (1,400 items, `effort=low`, `16K`, C=8)**: `exact` (`nf12`) **`83.0%` (`1,162/1,400`)** vs `throughput` (`W3-GPTQ`) **`81.6%` (`1,143/1,400`)** (`-1.4 pp [-2.8, +0.1]`, `p = 0.076`, `5` vs `6` capped).
- **SPEED-Bench (`fast` / `throughput`: `W3-GPTQ`, `6 / 24:128`, `3:2:0.25`)**: `C=1` **`89.4`** per-stream (`85.9` block), `C=2` **`117.7`**, `C=4` **`156.1`**, `C=8` **`220.3`**, `C=16` **`369.9 tok/s`** (`27.1 tok/s` per-stream, TTFT `275 ms`).

## Tokenizer, chat format, and vision

`TekkenTokenizer` ([hibana/model/nemochonk/tokenizer.py](../hibana/model/nemochonk/tokenizer.py)) loads `tekken.json`
(Tekken v15, 262,144 vocab, 1,000 special tokens) without `transformers` or `mistral_common`, exposes a
`tokenizers.Tokenizer`-compatible adapter for `xgrammar` constrained generation ([hibana/engine/grammar.py](../hibana/engine/grammar.py)),
and pairs with `chat_format="mistral"` (`[SYSTEM_PROMPT]`, `[INST]`, `[/INST]`, `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`,
`[TOOL_RESULTS]`). `Target.text_tokens` (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`) are decoded
even when `Detokenizer` runs with `skip_special=True`, so real EOS (`</s>`, token ID `2`) is stripped by token ID while
parser tags are preserved for [hibana/api/parsers/mistral.py](../hibana/api/parsers/mistral.py) and literal `<s>`/`</s>`
text passes through untouched.

With `HIBANA_VISION=1`, `PixtralVision` (`30` layers, `hidden = 2048`, `patch = 14`, `spatial_merge = 2`,
`max_image_size = 1540`) encodes images and [hibana/api/media.py](../hibana/api/media.py) expands image grids with
row breaks (`image_break = 12`, `image_end = 13`, `image_start = None`).
