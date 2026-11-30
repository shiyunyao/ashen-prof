#include "../nvbit_summary/memory_summary.h"
#include <cassert>

int main() {
    for (unsigned grid : {1u, 32u, 64u, 65u, 95u, 2048u}) {
        SummaryConfig cfg{};
        cfg.grid_ctas=grid;
        cfg.tail_stride=grid<=64 ? 1 : 1+(grid-33)/32;
        unsigned count=0;
        for (unsigned cta=0;cta<grid;++cta) {
            auto slot=sample_slot(cfg,cta);
            if (grid<=64 || cta<32) assert(slot==cta);
            if (slot<64) assert(slot==count++);
        }
        assert(count==(grid<=64 ? grid : 33+(grid-33)/cfg.tail_stride));
    }
    SummaryConfig cfg{};
    cfg.grid_ctas=2048;
    cfg.tail_stride=63;
    MemorySummary summary;
    for (unsigned cta : {0u, 1u, 32u, 95u}) {
        MemPacket packet{};
        packet.cta_id=cta;
        packet.active_mask=1;
        packet.size_bytes=4;
        packet.addrs[0]=cta<32 ? 0 : 128*cta;
        cfg.cta_total_mem_ops[sample_slot(cfg,cta)]=cta ? 1 : 2;
        summary.add(packet);
    }
    auto result=summary.finish(cfg);
    assert(result["global_unique_lines"]==3 && result["wave_unique_lines"]==1);
    assert(result["wave_sampled_ctas"]==2 && result["wave_mean_cta_unique_lines"]==1);
    assert(result["wave_cross_cta_sharing_ratio"]==2 && result["wave_l2_hit_rates"]["72m"]==0.5);
    assert(result["cta_total_mem_ops"][0]==2 && result["sampling_completeness"][0]["fraction"]==0.5);
    assert(result["sampling_completeness"][33]["cta_id"]==95);
}
