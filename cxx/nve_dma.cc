// nve_dma.cc — C++ hot path: lock-free DMA descriptor ring + token-bucket shaper.
// Links to the Rust DMA crate via the C ABI in include/novium_virt.h.
#include "novium_virt.h"
#include <atomic>
#include <chrono>
#include <cstring>
#include <queue>
#include <vector>

struct NveDmaRing {
  struct Desc { const uint8_t* src; uint8_t* dst; size_t n; int prio; int64_t ticket; };
  struct Cmp { int prio; Desc d; };
  struct PrioCmp { bool operator()(const Cmp& a, const Cmp& b) const { return a.prio < b.prio; } };
  std::priority_queue<Cmp, std::vector<Cmp>, PrioCmp> pending;
  std::queue<int64_t> done;
  std::atomic<int64_t> next{1};
  std::atomic<double> cap_mbps{0.0}; // 0 = uncapped
  double tokens_mb = 0.0;
  std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
  size_t depth;
  size_t max_bytes;
};

static void pump(NveDmaRing* r) {
  auto now = std::chrono::steady_clock::now();
  double dt = std::chrono::duration<double>(now - r->last).count();
  r->last = now;
  double cap = r->cap_mbps.load();
  if (cap > 0.0) { r->tokens_mb = std::min(cap, r->tokens_mb + cap * dt); }
  while (!r->pending.empty()) {
    const auto& top = r->pending.top();
    double need_mb = (double)top.d.n / (1024.0 * 1024.0);
    if (cap > 0.0 && r->tokens_mb < need_mb) break; // bandwidth backpressure
    auto c = top; r->pending.pop();
    std::memmove(c.d.dst, c.d.src, c.d.n); // real impl: PCIe DMA / dma-buf / cuMemcpy
    if (cap > 0.0) r->tokens_mb -= need_mb;
    r->done.push(c.d.ticket);
  }
}

extern "C" {
void* nve_dma_ring_create(size_t depth, size_t max_bytes) {
  auto* r = new NveDmaRing();
  r->depth = depth; r->max_bytes = max_bytes;
  return r;
}
void nve_dma_ring_destroy(void* ring) { delete static_cast<NveDmaRing*>(ring); }
int64_t nve_dma_submit(void* ring, const void* src, void* dst, size_t n, int prio) {
  auto* r = static_cast<NveDmaRing*>(ring);
  if (!r || !src || !dst || n == 0 || n > r->max_bytes) return -1;
  if (r->pending.size() >= r->depth) return -2;
  int64_t t = r->next.fetch_add(1);
  r->pending.push({prio, {(const uint8_t*)src, (uint8_t*)dst, n, prio, t}});
  pump(r);
  return t;
}
int32_t nve_dma_poll(void* ring, int64_t* out, int32_t cap) {
  auto* r = static_cast<NveDmaRing*>(ring);
  if (!r) return -1;
  pump(r);
  int32_t i = 0;
  while (i < cap && !r->done.empty()) { out[i++] = r->done.front(); r->done.pop(); }
  return i;
}
void nve_dma_set_bandwidth_cap(void* ring, double mb_per_s) {
  auto* r = static_cast<NveDmaRing*>(ring);
  if (r) { r->cap_mbps.store(mb_per_s); r->tokens_mb = mb_per_s; }
}
} // extern "C"
