#pragma once
#include <stdint.h>

enum : uint32_t { FLAG_WRITE=1, FLAG_ATOMIC=2, FLAG_RED=4, FLAG_LDGSTS=8,
                  FLAG_LOCAL=16, FLAG_SHARED=32, FLAG_CONST=64, FLAG_GLOBAL=128 };

struct SummaryConfig {
    uint32_t grid_ctas, cta_stride, max_mem_packets, per_cta_pkt_cap;
    uint32_t num_bbs, num_pred;
    uint64_t* bb_warp_exec;
    uint64_t* bb_active_lanes;
    uint64_t* pred_on_warps;
    uint64_t* pred_on_lanes;
    uint64_t* cta_work_insts;
    uint64_t* warp_work_in_cta;
    uint64_t sampled_progress[64];
    uint32_t* mem_pkt_count;
    uint32_t* cta_pkt_count;
};

struct MemPacket {
    uint32_t cta_id, warp_id_in_cta, inst_idx, mem_space, flags, size_bytes;
    uint32_t active_mask;
    uint64_t progress;
    uint64_t addrs[32];
};
