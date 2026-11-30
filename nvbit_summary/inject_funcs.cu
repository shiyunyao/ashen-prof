#include <stdint.h>
#include "utils/utils.h"
#include "utils/channel.hpp"
#include "common.h"

static __device__ __forceinline__ uint32_t cta_index() {
    return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
}

static __device__ __forceinline__ uint32_t warp_index() {
    return (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) / 32;
}

extern "C" __device__ __noinline__ void count_bb(uint32_t bb, uint32_t size,
    SummaryConfig* cfg) {
    uint32_t mask = __activemask();
    int lane = get_laneid();
    if (lane != (__ffs(mask) - 1)) return;
    uint32_t cta = cta_index();
    uint32_t bin = cfg->grid_ctas <= 512 ? cta : (uint64_t)cta * 512 / cfg->grid_ctas;
    atomicAdd((unsigned long long*)&cfg->bb_warp_exec[bb], 1ULL);
    atomicAdd((unsigned long long*)&cfg->bb_active_lanes[bb], (unsigned long long)__popc(mask));
    atomicAdd((unsigned long long*)&cfg->cta_work_insts[bin], (unsigned long long)size);
    atomicAdd((unsigned long long*)&cfg->warp_work_in_cta[warp_index()], (unsigned long long)size);
    auto slot = sample_slot(*cfg, cta);
    if (slot < 64) atomicAdd((unsigned long long*)&cfg->sampled_progress[slot], (unsigned long long)size);
}

extern "C" __device__ __noinline__ void count_pred(int pred, uint32_t slot,
    SummaryConfig* cfg) {
    uint32_t mask = __activemask();
    int lane = get_laneid();
    int pred_mask = __ballot_sync(mask, pred != 0);
    if (lane == (__ffs(mask) - 1)) {
        atomicAdd((unsigned long long*)&cfg->pred_on_warps[slot], pred_mask != 0);
        atomicAdd((unsigned long long*)&cfg->pred_on_lanes[slot], (unsigned long long)__popc(pred_mask));
    }
}

extern "C" __device__ __noinline__ void sample_mem_op(int pred, uint64_t addr, uint32_t offset,
    uint32_t inst, uint32_t space, uint32_t flags, uint32_t size,
    SummaryConfig* cfg, uint64_t channel_ptr) {
    uint32_t mask = __ballot_sync(__activemask(), pred != 0);
    if (!pred) return;
    uint32_t cta = cta_index();
    auto slot = sample_slot(*cfg, cta);
    if (slot >= 64) return;
    int lane = get_laneid(), first = __ffs(mask) - 1, take = 0;
    if (lane == first) {
        atomicAdd(&cfg->cta_total_mem_ops[slot], 1ull);
        auto index = atomicAdd(&cfg->cta_space_ops[slot][memory_bucket(flags)], 1ull);
        if (capture_space_op(*cfg, index)) {
            uint32_t old = atomicAdd(cfg->mem_pkt_count, 0u);
            while (old < cfg->max_mem_packets) {
                uint32_t observed = atomicCAS(cfg->mem_pkt_count, old, old + 1);
                if (observed == old) { take = 1; break; }
                old = observed;
            }
        }
    }
    take = __shfl_sync(mask, take, first);
    if (!take) return;
    MemPacket packet{};
    packet.cta_id = cta;
    packet.warp_id_in_cta = warp_index();
    packet.inst_idx = inst;
    packet.mem_space = space;
    packet.flags = flags;
    packet.size_bytes = size;
    packet.active_mask = mask;
    if (lane == first) packet.progress = atomicAdd((unsigned long long*)&cfg->sampled_progress[slot], 0ull);
    for (int i = 0; i < 32; ++i) packet.addrs[i] = __shfl_sync(mask, addr + offset, i);
    if (lane == first) ((ChannelDev*)channel_ptr)->push(&packet, sizeof(packet));
}
