#pragma once
#include <stdint.h>

enum : uint32_t { FLAG_WRITE=1, FLAG_ATOMIC=2, FLAG_RED=4, FLAG_LDGSTS=8,
                  FLAG_LOCAL=16, FLAG_SHARED=32, FLAG_CONST=64, FLAG_GLOBAL=128 };

struct SummaryConfig {
    uint32_t grid_ctas, tail_stride, max_mem_packets, per_cta_space_cap;
    uint32_t mem_sample_stride = 1;
    uint32_t num_bbs, num_pred;
    uint64_t* bb_warp_exec;
    uint64_t* bb_active_lanes;
    uint64_t* pred_on_warps;
    uint64_t* pred_on_lanes;
    uint64_t* cta_work_insts;
    uint64_t* warp_work_in_cta;
    uint64_t sampled_progress[64];
    uint32_t* mem_pkt_count;
    unsigned long long cta_total_mem_ops[64];
    unsigned long long cta_space_ops[64][7];
};

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint32_t memory_bucket(uint32_t flags) {
    if (flags & FLAG_LDGSTS) return 2;
    if (flags & FLAG_LOCAL) return flags & FLAG_WRITE ? 4 : 3;
    if (flags & (FLAG_SHARED | FLAG_CONST)) return 6;
    if (flags & (FLAG_ATOMIC | FLAG_RED)) return 5;
    return flags & FLAG_WRITE ? 1 : 0;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool capture_space_op(const SummaryConfig& cfg, unsigned long long index) {
    return index % cfg.mem_sample_stride == 0 && index / cfg.mem_sample_stride < cfg.per_cta_space_cap;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint32_t sample_slot(const SummaryConfig& cfg, uint32_t cta) {
    if (cta >= cfg.grid_ctas) return 64;
    if (cfg.grid_ctas <= 64 || cta < 32) return cta;
    return (cta-32) % cfg.tail_stride ? 64 : 32 + (cta-32)/cfg.tail_stride;
}

struct MemPacket {
    uint32_t cta_id, warp_id_in_cta, inst_idx, mem_space, flags, size_bytes;
    uint32_t active_mask;
    uint64_t progress;
    uint64_t addrs[32];
};
