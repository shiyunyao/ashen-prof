#include "../nvbit_summary/memory_summary.h"
#include <cassert>

static void test_spaces() {
    SummaryConfig cfg{};
    cfg.grid_ctas=1; cfg.per_cta_space_cap=2; cfg.mem_sample_stride=3;
    unsigned flags[]={FLAG_GLOBAL, FLAG_GLOBAL|FLAG_WRITE, FLAG_GLOBAL|FLAG_LDGSTS,
        FLAG_LOCAL, FLAG_LOCAL|FLAG_WRITE, FLAG_GLOBAL|FLAG_ATOMIC|FLAG_WRITE, FLAG_GLOBAL|FLAG_RED|FLAG_WRITE};
    unsigned buckets[]={0,1,2,3,4,5,5};
    const char* names[]={"global_read","global_write","ldgsts","local_read","local_write","atomg","redg"};
    unsigned sectors[]={1,1,1,4,16,32,8};
    MemorySummary summary;
    for (unsigned index : {1u,2u,5u,6u,4u,3u,0u}) {
        MemPacket packet{};
        packet.flags=flags[index]; packet.active_mask=UINT32_MAX; packet.size_bytes=index==4 ? 16 : 4;
        if (index==6) for (unsigned lane=0;lane<32;++lane) packet.addrs[lane]=4*(lane%4);
        assert(memory_bucket(packet.flags)==buckets[index]);
        summary.add(packet);
    }
    assert(memory_bucket(FLAG_SHARED|FLAG_ATOMIC)==6 && memory_bucket(FLAG_CONST)==6);
    for (unsigned index=0;index<100;++index) assert(capture_space_op(cfg,index)==(index==0 || index==3));
    auto result=summary.finish(cfg);
    assert(result["mem_sample_stride"]==3 && result["by_space"].size()==7);
    for (unsigned index=0;index<7;++index) {
        const auto& metrics=result.at("by_space").at(names[index]);
        assert(metrics.at("samples")==1 && metrics.at("weighted_samples")==1);
        assert(metrics.at("mean_sectors_per_req")==sectors[index]);
        assert(metrics.at("mean_expected_sectors_per_req")== (index==4 ? 16 : 4));
        for (auto key : {"unique_lines","mean_lines_per_req","mean_cta_unique_lines"})
            assert(metrics.at(key)==(index==4 ? 4 : 1));
        assert(metrics.at("cross_cta_sharing_ratio")==1);
    }
    for (auto key : {"4k","8k","16k","32k","64k","100k","128k"}) {
        assert(result["l1_global_read_hit_rates"][key]==0 && result["l1_local_read_hit_rates"][key]==1);
        assert(result["l1_hit_rates"][key]==4./5);
    }
    assert(result["global_atomic_unique_addrs"]==4 && result["global_atomic_sector_unique"]==1);
    assert(result["global_atomic_top1_share"]==40./64 && result["global_atomic_top4_share"]==1);
    assert(result["global_atomic_sector_top1_share"]==1 && result["global_atomic_sector_effective_hotspots"]==1);
    MemPacket packet{};
    packet.size_bytes=4; packet.active_mask=UINT32_MAX;
    for (unsigned lane=0;lane<32;++lane) packet.addrs[lane]=4*lane;
    MemorySummary divergent;
    packet.flags=FLAG_LOCAL; divergent.add(packet);
    packet.flags=FLAG_GLOBAL|FLAG_ATOMIC; divergent.add(packet);
    auto metrics=divergent.finish(cfg).at("by_space");
    assert(metrics["local_read"]["mean_sectors_per_req"]==32 && metrics["atomg"]["mean_sectors_per_req"]==4);
}

static void test_weights() {
    SummaryConfig cfg{};
    cfg.grid_ctas=4096; cfg.tail_stride=127;
    MemorySummary summary;
    for (unsigned cta=0;cta<cfg.grid_ctas;++cta) if (sample_slot(cfg,cta)<64) {
        MemPacket packet{};
        packet.flags=FLAG_GLOBAL; packet.cta_id=cta; packet.size_bytes=4;
        packet.active_mask=cta<32 ? UINT32_MAX : 1;
        for (unsigned lane=0;lane<32;++lane) packet.addrs[lane]=lane*128;
        summary.add(packet);
        packet.flags|=FLAG_ATOMIC|FLAG_WRITE; packet.active_mask=1;
        packet.addrs[0]=cta<32 ? 0 : 128;
        summary.add(packet);
    }
    auto result=summary.finish(cfg);
    const auto& reads=result.at("by_space").at("global_read");
    double head=32./4096;
    assert(reads.at("samples")==64 && reads.at("weighted_samples")==4096);
    for (auto key : {"mean_lines_per_req","mean_sectors_per_req","mean_cta_unique_lines"})
        assert(reads.at(key)==1+31*head);
    assert(reads.at("mean_expected_sectors_per_req")==1+3*head);
    assert(result["mean_sectors_per_req"]==1+31*head/2);
    assert(result["read_mean_cta_unique_lines"]==1+31*head && result["wave_read_mean_cta_unique_lines"]==32);
    assert(result["read_unique_lines"]==32 && result["wave_read_cross_cta_sharing_ratio"]==32);
    assert(result["global_atomic_top1_share"]==1-head && result["global_atomic_sector_top1_share"]==1-head);
    assert(result["global_atomic_effective_hotspots"]==1/(head*head+(1-head)*(1-head)));
}

int main() {
    test_spaces(); test_weights();
    MemorySummary stream;
    MemPacket byte_read{};
    byte_read.flags=FLAG_GLOBAL; byte_read.active_mask=UINT32_MAX; byte_read.size_bytes=1;
    for (unsigned warp=0;warp<4;++warp) {
        byte_read.warp_id_in_cta=warp;
        for (unsigned lane=0;lane<32;++lane) byte_read.addrs[lane]=warp*32+lane;
        stream.add(byte_read);
    }
    for (const auto& cache : stream.l1_global_read) assert(cache.accesses==4 && cache.hits==0);
    for (const auto& cache : stream.l2) assert(cache.accesses==4 && cache.hits==0);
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
    assert(phase_overlap(64,{0,31},{8,8})==1.);
    assert(phase_overlap(64,{0,32},{8,8})==0.);
    assert(phase_overlap(128,{32,35},{8,8})==1.);
    for (bool staggered : {false,true}) {
        SummaryConfig config{}; config.grid_ctas=32; config.tail_stride=1;
        MemorySummary summary;
        for (unsigned cta=0;cta<32;++cta) {
            MemPacket packet{}; packet.cta_id=cta; packet.flags=FLAG_GLOBAL|FLAG_RED;
            packet.active_mask=1; packet.size_bytes=4; packet.addrs[0]=4*(cta%4);
            packet.progress=staggered ? cta/4 : 0; config.sampled_progress[cta]=16;
            summary.add(packet);
        }
        assert(summary.finish(config)["atomic_phase_overlap"]==(staggered ? 0. : 1.));
    }
}
