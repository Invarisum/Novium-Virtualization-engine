// nve_kvcache.cc — C++ FFI shim for the paged KV-cache engine.
// Wraps the Rust BlockPool / PagedKvStore via the C ABI in include/novium_virt.h.
#include "novium_virt.h"
#include <cstring>
#include <unordered_map>
#include <vector>

struct NveBlock {
  std::vector<uint8_t> data;
  uint32_t ref_count;
};

struct NveBlockPool {
  size_t block_size;
  std::vector<NveBlock> blocks;
  std::vector<size_t> free_list;
};

struct NveBlockTable {
  std::vector<size_t> blocks;
};

struct NveKvStore {
  NveBlockPool pool;
  std::unordered_map<uint64_t, NveBlockTable> tables;
};

static uint64_t table_key(uint64_t req_id, int64_t layer) {
  return (req_id << 32) | (uint64_t)(uint32_t)layer;
}

extern "C" {

// ---- Block pool ----

void* nve_kv_pool_create(size_t num_blocks, size_t block_size) {
  auto* p = new NveBlockPool();
  p->block_size = block_size;
  p->blocks.resize(num_blocks);
  for (size_t i = 0; i < num_blocks; i++) {
    p->blocks[i].data.resize(block_size, 0);
    p->blocks[i].ref_count = 1;
  }
  p->free_list.reserve(num_blocks);
  for (size_t i = num_blocks; i > 0; i--) {
    p->free_list.push_back(i - 1);
  }
  return p;
}

void nve_kv_pool_destroy(void* pool) {
  delete static_cast<NveBlockPool*>(pool);
}

int64_t nve_kv_pool_alloc(void* pool) {
  auto* p = static_cast<NveBlockPool*>(pool);
  if (!p || p->free_list.empty()) return -1;
  size_t idx = p->free_list.back();
  p->free_list.pop_back();
  p->blocks[idx].ref_count = 1;
  return (int64_t)idx;
}

int32_t nve_kv_pool_free(void* pool, int64_t block_idx) {
  auto* p = static_cast<NveBlockPool*>(pool);
  if (!p || block_idx < 0 || (size_t)block_idx >= p->blocks.size()) return -1;
  auto& b = p->blocks[block_idx];
  if (b.ref_count == 0) return -1;
  b.ref_count--;
  if (b.ref_count == 0) {
    p->free_list.push_back(block_idx);
  }
  return 0;
}

int32_t nve_kv_pool_share(void* pool, int64_t block_idx) {
  auto* p = static_cast<NveBlockPool*>(pool);
  if (!p || block_idx < 0 || (size_t)block_idx >= p->blocks.size()) return -1;
  p->blocks[block_idx].ref_count++;
  return 0;
}

int64_t nve_kv_pool_cow(void* pool, int64_t block_idx) {
  auto* p = static_cast<NveBlockPool*>(pool);
  if (!p || block_idx < 0 || (size_t)block_idx >= p->blocks.size()) return -1;
  if (p->blocks[block_idx].ref_count == 1) return block_idx;
  if (p->free_list.empty()) return -1;
  size_t new_idx = p->free_list.back();
  p->free_list.pop_back();
  p->blocks[new_idx].data = p->blocks[block_idx].data;
  p->blocks[new_idx].ref_count = 1;
  p->blocks[block_idx].ref_count--;
  return (int64_t)new_idx;
}

void* nve_kv_pool_get(void* pool, int64_t block_idx) {
  auto* p = static_cast<NveBlockPool*>(pool);
  if (!p || block_idx < 0 || (size_t)block_idx >= p->blocks.size()) return nullptr;
  return p->blocks[block_idx].data.data();
}

// ---- Paged KV-store ----

void* nve_kv_store_create(size_t num_blocks, size_t block_size) {
  auto* s = new NveKvStore();
  s->pool.block_size = block_size;
  s->pool.blocks.resize(num_blocks);
  for (size_t i = 0; i < num_blocks; i++) {
    s->pool.blocks[i].data.resize(block_size, 0);
    s->pool.blocks[i].ref_count = 1;
  }
  s->pool.free_list.reserve(num_blocks);
  for (size_t i = num_blocks; i > 0; i--) {
    s->pool.free_list.push_back(i - 1);
  }
  return s;
}

void nve_kv_store_destroy(void* store) {
  delete static_cast<NveKvStore*>(store);
}

int32_t nve_kv_store_alloc(void* store, uint64_t req_id, int64_t layer, int32_t count) {
  auto* s = static_cast<NveKvStore*>(store);
  if (!s || count < 0) return -1;
  auto& table = s->tables[table_key(req_id, layer)];
  int32_t allocated = 0;
  for (int32_t i = 0; i < count; i++) {
    if (s->pool.free_list.empty()) break;
    size_t idx = s->pool.free_list.back();
    s->pool.free_list.pop_back();
    s->pool.blocks[idx].ref_count = 1;
    table.blocks.push_back(idx);
    allocated++;
  }
  return allocated;
}

int64_t nve_kv_store_append(void* store, uint64_t req_id, int64_t layer) {
  auto* s = static_cast<NveKvStore*>(store);
  if (!s || s->pool.free_list.empty()) return -1;
  size_t idx = s->pool.free_list.back();
  s->pool.free_list.pop_back();
  s->pool.blocks[idx].ref_count = 1;
  s->tables[table_key(req_id, layer)].blocks.push_back(idx);
  return (int64_t)idx;
}

int64_t nve_kv_store_cow(void* store, uint64_t req_id, int64_t layer, int32_t pos) {
  auto* s = static_cast<NveKvStore*>(store);
  if (!s || pos < 0) return -1;
  auto it = s->tables.find(table_key(req_id, layer));
  if (it == s->tables.end() || (size_t)pos >= it->second.blocks.size()) return -1;
  size_t old_idx = it->second.blocks[pos];
  if (s->pool.blocks[old_idx].ref_count == 1) return (int64_t)old_idx;
  if (s->pool.free_list.empty()) return -1;
  size_t new_idx = s->pool.free_list.back();
  s->pool.free_list.pop_back();
  s->pool.blocks[new_idx].data = s->pool.blocks[old_idx].data;
  s->pool.blocks[new_idx].ref_count = 1;
  s->pool.blocks[old_idx].ref_count--;
  it->second.blocks[pos] = new_idx;
  return (int64_t)new_idx;
}

int32_t nve_kv_store_share(void* store, uint64_t src_req, int64_t src_layer,
                          int32_t src_pos, uint64_t dst_req, int64_t dst_layer) {
  auto* s = static_cast<NveKvStore*>(store);
  if (!s || src_pos < 0) return -1;
  auto src_it = s->tables.find(table_key(src_req, src_layer));
  if (src_it == s->tables.end() || (size_t)src_pos >= src_it->second.blocks.size()) return -1;
  size_t idx = src_it->second.blocks[src_pos];
  s->pool.blocks[idx].ref_count++;
  s->tables[table_key(dst_req, dst_layer)].blocks.push_back(idx);
  return 0;
}

void* nve_kv_store_get(void* store, uint64_t req_id, int64_t layer, int32_t pos) {
  auto* s = static_cast<NveKvStore*>(store);
  if (!s || pos < 0) return nullptr;
  auto it = s->tables.find(table_key(req_id, layer));
  if (it == s->tables.end() || (size_t)pos >= it->second.blocks.size()) return nullptr;
  return s->pool.blocks[it->second.blocks[pos]].data.data();
}

int32_t nve_kv_store_free_request(void* store, uint64_t req_id) {
  auto* s = static_cast<NveKvStore*>(store);
  if (!s) return -1;
  for (auto it = s->tables.begin(); it != s->tables.end();) {
    if ((it->first >> 32) == req_id) {
      for (size_t idx : it->second.blocks) {
        auto& b = s->pool.blocks[idx];
        if (b.ref_count > 0) {
          b.ref_count--;
          if (b.ref_count == 0) s->pool.free_list.push_back(idx);
        }
      }
      it = s->tables.erase(it);
    } else {
      ++it;
    }
  }
  return 0;
}

} // extern "C"
