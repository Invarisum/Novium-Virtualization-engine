# Attention-guided KV compaction (2M context in ~3 GB)

## The memory problem

Qwen3-0.6B: 28 layers, `kv_dim = num_kv_heads × head_dim = 8 × 128 = 1024`.
K and V are stored for every token at every layer:

| Codec | Bytes/token/layer | Bytes/token (28 layers) | 2M tokens |
|---|---:|---:|---:|
| f32 | 8192 | 229 KB | **458 GB** |
| Q8_0 | 2176 | 59.5 KB | **119 GB** |
| Q4 | 1024 | 28 KB | **56 GB** |

Quantization alone cannot fit 2M tokens in 3 GB — you need roughly a **40×
token reduction** on top of Q8_0. That is what the filter does.

## Budget math (3 GB target)

```
budget = kv_bytes / (layers × kv_dim × 2 × bytes_per_value)
```

- Q8_0 (`1.0625` B/value): 3 GiB → **~52,700 tokens** (2.6% of 2M)
- Q4 (`0.5` B/value):     3 GiB → **~112,000 tokens** (5.6% of 2M)

`compact::budget_for_kv_bytes()` computes this. Set the result as
`--compact-budget` / `EngineControl.compact_budget_tokens`.

## How the filter works

1. Every decode step, `paged_attention_decode_with_scores` (kernels) returns the
   mean softmax attention mass per KV slot, averaged across heads. Using
   observed attention — not recency alone — is the proprietary signal.
2. Mass accumulates per slot with exponential decay (`score_decay`, default
   0.5) so stale popularity fades.
3. When physical KV exceeds `budget × trigger_ratio` (default 1.5×), compaction
   runs between forward passes (never mid-layer):
   - **pin** the first `keep_first` slots (system prompt / BOS),
   - **pin** the last `keep_recent` slots (recent context),
   - fill the remaining budget with the highest-scoring slots,
   - copy the selected K/V to contiguous slots `0..K`, free the rest,
   - record `removed = n - K` so logical positions can still be mapped.

## Why repacking is correctness-preserving

RoPE is applied to K **at write time** using the absolute logical position.
Moving a stored K/V to a different physical slot does not change its content.
Query attention depends only on relative positions `(q_pos − k_pos)`, and all
retained tokens are in the past, so a uniform shift of physical slots leaves
the attention pattern unchanged. The engine tracks `physical = logical −
removed` and keeps RoPE on the logical clock.

## Session compacting

At a conversation turn boundary call `InferenceEngine::compact_session(req)`
(ignores the auto trigger). Then `save_session(req, path)` writes a portable
Q8_0 `NVEWARM1` snapshot of exactly the retained tokens. `load_session(path,
req)` restores them into a fresh request. This is the warm KV cacher doing
double duty as session persistence.

## Controls

```powershell
# CLI: target ~3 GB with Q8_0 (about 52k retained tokens)
nve generate --model Qwen3-0.6B-IQ4_NL.gguf --prompt "..." --max-tokens 256 `
  --compact-budget 52000 --compact-keep-first 64 --compact-keep-recent 512

# HTTP
POST /v1/engine/control
{ "compact_budget_tokens": 52000, "compact_keep_recent": 512 }
```

Environment: `NVE_MAX_TOKENS` (cap 2,097,152), `NVE_ATTN_WINDOW` (bounded
window), `NVE_COMPACT_DEBUG=1` (log compaction events).

**Always pair compaction with an attention window.** With 52K retained slots, a
full gather costs `52K × 1024 × 2 × 4 B × 28 layers ≈ 12 GB per token` — far
more than the ~600 MB of weights. `NVE_ATTN_WINDOW=4096` bounds that to
~940 MB/token, comparable to weight traffic. The 3 GB KV is still retained for
the filter's history, but only the recent window is attended each step.

## Honest limitations

- A 2M-token *logical* history with only ~52K retained KV slots is a lossy
  approximation — distant low-attention tokens are gone. It keeps the model
  coherent and the memory bounded, but it is not bit-identical to full
  attention over 2M tokens.
- Compaction triggers between forward passes. Speculative decoding plus
  compaction is not yet validated together.
- The current codec for compacted snapshots is Q8_0; 4-bit is available in
  `novium-virt-compress` but not yet the default for compaction.
