# Feature roadmap

Requested features and their dependency order. Status updates as each lands.

| # | Feature | Depends on | Status |
|---|---|---|---|
| 1 | **Custom KV cache compressor** (pluggable trait, Q8_0 / Q4 / passthrough) | — | planned |
| 2 | **Warm KV cacher** (save/load/filter compressed KV to disk when model idle) | 1 | planned |
| 3 | **KV cache up to 2M tokens** (u32 block table + RAM/disk tiering) | 1, 2 | planned |
| 4 | **RAG dataset injection** (prefill corpus once, inject its KV into requests) | 2 | planned |
| 5 | **Model layer looping** (configurable per-layer repeat / early exit) | — | planned |
| 6 | **System RAM caching** (wire `novium-swap` for weight tiering) | — | planned |
| 7 | **Integer MAC improvements** (i16×i16→i32 AVX2, batch-invariant) | — | planned |
| 8 | **Unified engine control** (temp, speculation, KV from CLI + HTTP) | 1–7 | planned |
| 9 | **Hybrid n-gram + draft speculation** (measured draft-only is slower) | 8 | planned |

## Design notes

### KV compression
`KvCompressor` trait in `novium-virt-kvcache`:
```rust
pub trait KvCompressor: Send + Sync {
    fn compress(&self, k: &[f32], v: &[f32]) -> Vec<u8>;
    fn decompress(&self, data: &[u8], k: &mut [f32], v: &mut [f32]) -> Result<()>;
    fn bytes_per_token(&self, kv_dim: usize) -> usize;
}
```
Implementations: `Passthrough` (f32), `Q8_0` (existing pack/unpack), `Q4_0` (4-bit, future).
Store side: a block encodes its compressor id + payload; `get_kv_f32` decompresses transparently.

### Warm KV persistence
`warm` module in `novium-virt-kvcache`: `save(req_id, path, compressor) -> Result<WarmStats>` and `load(path) -> Result<WarmContext>`.
Filter policy: keep tokens whose attention score exceeded a threshold during the last N decode steps; drop the rest.
Integrate: `InferenceEngine::archive_kv(req_id, path)` and `restore_kv(path)`.

### 2M-token KV
- change block index to `u32`, block table `Vec<u32>`
- `PagedKvStore` tiers: hot (f32 in RAM), warm (compressed in RAM), cold (compressed on disk via memmap)
- `get_kv_f32` promotes cold→hot on access
- engine config `max_seq_len: 2_097_152`

### RAG injection
`InferenceEngine::inject_context(warm: &WarmContext, pos: usize)` copies its blocks into the request's table at `pos`.
CLI: `nve rag-inject --model M --corpus dir --query "..."` prefills corpus once, injects, generates.

### Layer looping
`ModelConfig.layer_loop: Option<(start, end, repeats)>` from GGUF metadata `nve.layer_loop`.
`run_layers` repeats that layer range N times with a projection on the loop-carried hidden state.

### System RAM caching
Wire `novium-swap::{SwapManager, Tier}` into `Model` so `tensor_f32` can fetch from Host/SSD tiers.

### Integer MAC
`kernels::dot_i16(a: &[i16], b: &[i16]) -> i32` using `_mm256_madd_epi16`, 4 accumulators, exact deterministic.

### Unified control
`EngineControl` struct + `nve control --model M [--temperature T] [--kv-quant] [--speculative ...]` + HTTP `/control` route.
