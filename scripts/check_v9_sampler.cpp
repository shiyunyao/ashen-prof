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
    for (unsigned lanes : {1u, 9u, 32u}) for (unsigned width : {4u, 8u, 16u}) {
        MemorySummary contiguous;
        MemPacket packet{};
        packet.size_bytes=width;
        for (unsigned lane=0;lane<lanes;++lane) {
            packet.active_mask |= 1u << lane;
            packet.addrs[lane]=lane*width;
        }
        contiguous.add(packet);
        auto memory=contiguous.finish(cfg);
        assert(memory["mean_expected_sectors_per_req"]==(lanes*width+31)/32);
        assert(memory["mean_expected_sectors_per_req"]==memory["mean_sectors_per_req"]);
    }
    auto phase_overlap=[](unsigned grid, std::vector<unsigned> ctas, std::vector<unsigned> progress) {
        SummaryConfig config{};
        config.grid_ctas=grid;
        config.tail_stride=grid<=64 ? 1 : 1+(grid-33)/32;
        MemorySummary atomics;
        for (size_t index=0;index<ctas.size();++index) {
            MemPacket packet{};
            packet.cta_id=ctas[index]; packet.active_mask=1; packet.size_bytes=4;
            packet.flags=FLAG_ATOMIC; packet.progress=progress[index];
            config.sampled_progress[sample_slot(config,packet.cta_id)]=packet.progress;
            atomics.add(packet);
        }
        return atomics.finish(config)["atomic_phase_overlap"].get<double>();
    };
    assert(phase_overlap(128,{0,1,32},{8,8,128})==1.);
    assert(phase_overlap(128,{0,1,32},{1,8,1024})==0.);
    assert(phase_overlap(64,{0,32},{8,8})==1.);
    assert(phase_overlap(128,{32,35},{8,8})==1.);
}
