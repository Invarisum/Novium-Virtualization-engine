// Novium Virtualization Engine — stable C ABI.
// Shared by Rust (FFI), C++ hot path, and Python ctypes.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum NveArch {
  NVE_ARCH_X86_64   = 0,
  NVE_ARCH_ARM64    = 1,
  NVE_ARCH_RISCV64  = 2,
  NVE_ARCH_CUDA_GPU = 10,
  NVE_ARCH_ROCM_GPU = 11,
  NVE_ARCH_EDGE_NPU = 20,
  NVE_ARCH_CUSTOM_ASIC = 30,
} NveArch;

typedef enum NvePhase {
  NVE_PHASE_PREFILL = 0,
  NVE_PHASE_DECODE  = 1,
  NVE_PHASE_EMBED   = 2,
  NVE_PHASE_CUSTOM  = 99,
} NvePhase;

typedef struct NveSlice {
  NvePhase phase;
  int32_t  device_index;   // index into virtual mesh
  uint64_t bytes;          // KV-cache / tensor bytes to move
  double   expect_ms;      // scheduler cost estimate
} NveSlice;

// ---- DMA ring (implemented in cxx/nve_dma.cc) ----
void* nve_dma_ring_create(size_t depth, size_t max_bytes);
void  nve_dma_ring_destroy(void* ring);
// Enqueue a memcpy descriptor; returns ticket id, <0 on backpressure.
int64_t nve_dma_submit(void* ring, const void* src, void* dst, size_t n, int prio);
// Poll completions; fills up to cap ticket ids, returns count completed.
int32_t nve_dma_poll(void* ring, int64_t* out, int32_t cap);
// Token-bucket bandwidth cap in MB/s (0 = uncapped).
void nve_dma_set_bandwidth_cap(void* ring, double mb_per_s);

// ---- KV-cache block pool (implemented in cxx/nve_kvcache.cc) ----
void* nve_kv_pool_create(size_t num_blocks, size_t block_size);
void  nve_kv_pool_destroy(void* pool);
// Allocate one block; returns block index or -1 on exhaustion.
int64_t nve_kv_pool_alloc(void* pool);
// Free a block; returns 0 on success, <0 on error.
int32_t nve_kv_pool_free(void* pool, int64_t block_idx);
// Share a block (increment refcount); returns 0 on success.
int32_t nve_kv_pool_share(void* pool, int64_t block_idx);
// Copy-on-write: returns new block index or -1 on failure.
int64_t nve_kv_pool_cow(void* pool, int64_t block_idx);
// Get block data pointer; returns NULL on invalid index.
void* nve_kv_pool_get(void* pool, int64_t block_idx);

// ---- Paged KV-store (implemented in cxx/nve_kvcache.cc) ----
void* nve_kv_store_create(size_t num_blocks, size_t block_size);
void  nve_kv_store_destroy(void* store);
// Allocate `count` blocks for (req_id, layer); returns count allocated.
int32_t nve_kv_store_alloc(void* store, uint64_t req_id, int64_t layer, int32_t count);
// Append one block; returns block index or -1.
int64_t nve_kv_store_append(void* store, uint64_t req_id, int64_t layer);
// Copy-on-write a block at position; returns new index or -1.
int64_t nve_kv_store_cow(void* store, uint64_t req_id, int64_t layer, int32_t pos);
// Share a block between requests; returns 0 on success.
int32_t nve_kv_store_share(void* store, uint64_t src_req, int64_t src_layer,
                          int32_t src_pos, uint64_t dst_req, int64_t dst_layer);
// Get block data pointer; returns NULL if not found.
void* nve_kv_store_get(void* store, uint64_t req_id, int64_t layer, int32_t pos);
// Free all blocks for a request; returns 0 on success.
int32_t nve_kv_store_free_request(void* store, uint64_t req_id);

#ifdef __cplusplus
}
#endif
