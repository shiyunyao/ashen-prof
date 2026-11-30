#pragma once
#include "common.h"
#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <nlohmann/json.hpp>

using Json = nlohmann::json;

struct CacheEstimate {
    struct Entry { uint64_t tag=0; uint8_t mask=0; };
    using Ways = std::array<Entry, 8>;
    std::unordered_map<uint64_t, Ways> sets;
    uint64_t hits = 0, accesses = 0;

    void access_sector(uint64_t sector, uint32_t bytes, uint32_t owner, bool count_stats=true) {
        auto line = sector / 4;
        uint8_t bit = 1u << (sector & 3u);
        auto& ways = sets[(uint64_t(owner) << 32) | (line % (bytes / (128 * 8)))];
        auto found = std::find_if(ways.begin(), ways.end(), [line](const Entry& entry){return entry.tag==line+1;});
        Entry entry{line+1,0};
        if (found != ways.end()) entry = *found; else found = ways.end()-1;
        if (count_stats) { hits += bool(entry.mask & bit); ++accesses; }
        entry.mask |= bit;
        std::move_backward(ways.begin(), found, found+1);
        ways.front() = entry;
    }
};

struct MemorySummary {
    using Targets = std::unordered_map<uint64_t, uint64_t>;
    using Lines = std::unordered_set<uint64_t>;
    enum Space { GlobalRead, GlobalWrite, Ldgsts, LocalRead, LocalWrite, Atomg, Redg, SpaceCount };
    struct Stats {
        uint64_t samples=0, sectors=0, expected=0, lines=0;
        Lines unique;
    };
    std::unordered_map<uint32_t,std::array<Stats,SpaceCount>> stats;
    struct Phase { uint32_t cta; uint64_t addr, progress; };
    std::unordered_map<uint32_t,Targets> word_targets, sector_targets;
    Targets shared_targets;
    std::vector<Phase> phases;
    std::unordered_set<uint64_t> lines, small_pages, large_pages;
    std::unordered_set<uint32_t> sampled;
    std::unordered_map<uint32_t,uint32_t> packets;
    std::array<CacheEstimate,7> l1_global_read, l1_local_read;
    std::array<CacheEstimate,4> l2, wave_l2;
    const static constexpr uint32_t l1_k[] = {4,8,16,32,64,100,128}, l2_m[] = {16,32,48,72};
    uint64_t global=0, local=0, async=0, reads=0, writes=0, shared=0, constant=0;
    uint64_t waves_sum=0, waves_max=0, const_sum=0;
    uint64_t atomg=0, redg=0, atoms=0;

    void add(const MemPacket& packet) {
        auto flags = packet.flags;
        sampled.insert(packet.cta_id);
        ++packets[packet.cta_id];
        auto bucket=memory_bucket(flags);
        Targets lane_counts;
        std::set<uint64_t> sectors, request_lines, addresses;
        std::array<std::set<uint64_t>,32> banks;
        for (unsigned lane=0; lane<32; ++lane) {
            if (!(packet.active_mask & (1u << lane))) continue;
            auto addr = packet.addrs[lane];
            addresses.insert(addr);
            if (bucket==5) ++lane_counts[addr];
            if ((flags & FLAG_SHARED) && (flags & (FLAG_ATOMIC | FLAG_RED))) ++shared_targets[addr];
            if (flags & FLAG_SHARED) banks[(addr >> 2) & 31].insert(addr >> 2);
            else if (flags & FLAG_LOCAL) {
                auto base=(uint64_t(packet.cta_id)*64+packet.warp_id_in_cta)<<20;
                for (unsigned word=0; word<std::max(1u,packet.size_bytes/4); ++word) {
                    auto off=addr+4ull*word;
                    auto phys=base+((off>>2)<<7)+(uint64_t(lane)<<2);
                    sectors.insert(phys/32); request_lines.insert(phys/128);
                }
            }
            else if (!(flags & FLAG_CONST)) {
                auto last = addr + packet.size_bytes - 1;
                for (auto sector=addr/32; sector<=last/32; ++sector) sectors.insert(sector);
                for (auto line=addr/128; line<=last/128; ++line) request_lines.insert(line);
            }
        }
        if (flags & FLAG_SHARED) {
            ++shared;
            atoms += bool(flags & (FLAG_ATOMIC | FLAG_RED));
            uint64_t waves=0;
            for (const auto& bank : banks) waves=std::max<uint64_t>(waves,bank.size());
            waves_sum+=waves; waves_max=std::max(waves_max,waves);
        } else if (flags & FLAG_CONST) {
            ++constant; const_sum+=addresses.size();
        } else {
            if (flags & FLAG_LOCAL) ++local;
            else if (flags & FLAG_LDGSTS) ++async;
            else ++global;
            if (flags & FLAG_WRITE) ++writes; else ++reads;
            uint64_t transactions=sectors.size();
            if (bucket==5) {
                if (flags & FLAG_RED) ++redg; else ++atomg;
                Targets sector_max;
                for (const auto& entry : lane_counts) {
                    word_targets[packet.cta_id][entry.first/4]+=entry.second;
                    auto& maximum=sector_max[entry.first/32];
                    maximum=std::max(maximum,entry.second);
                    phases.push_back({packet.cta_id,entry.first/4,packet.progress});
                }
                transactions=0;
                for (const auto& entry : sector_max) {
                    sector_targets[packet.cta_id][entry.first]+=entry.second;
                    transactions+=entry.second;
                }
            }
            Space space=bucket==5 ? (flags & FLAG_RED ? Redg : Atomg) : static_cast<Space>(bucket);
            auto& acc=stats[packet.cta_id][space];
            ++acc.samples; acc.sectors+=transactions; acc.lines+=request_lines.size();
            auto active_bytes=uint64_t(__builtin_popcount(packet.active_mask))*packet.size_bytes;
            acc.expected+=std::max<uint64_t>(1,(active_bytes+31)/32);
            for (auto line : request_lines) {
                lines.insert(line); acc.unique.insert(line);
                small_pages.insert(line/32); large_pages.insert(line/16384);
            }
            for (auto sector : sectors) {
                for (size_t index=0;index<l1_global_read.size();++index) {
                    if (space==GlobalRead) l1_global_read[index].access_sector(sector,l1_k[index]*1024,packet.cta_id);
                    if (space==LocalRead || space==LocalWrite)
                        l1_local_read[index].access_sector(sector,l1_k[index]*1024,packet.cta_id,space==LocalRead);
                }
                for (size_t index=0;index<4;++index) {
                    l2[index].access_sector(sector,l2_m[index]*1024*1024,0);
                    if (packet.cta_id<32) wave_l2[index].access_sector(sector,l2_m[index]*1024*1024,0);
                }
            }
        }
    }

    static double ratio(double numerator, double denominator) { return denominator ? numerator/denominator : 0; }

    static double cta_weight(const SummaryConfig& cfg, uint32_t cta) {
        if (cfg.grid_ctas<=64 || cta<32) return 1.;
        return ratio(cfg.grid_ctas-32,1+(cfg.grid_ctas-33)/cfg.tail_stride);
    }

    Json aggregate(const SummaryConfig& cfg, unsigned spaces, bool wave=false) const {
        Lines raw_union;
        uint64_t raw_samples=0, raw_unique=0;
        double requests=0, sectors=0, expected=0, line_count=0, unique=0, ctas=0;
        for (auto cta : sampled) {
            if (wave && cta>=32) continue;
            auto weight=cta_weight(cfg,cta);
            ctas+=weight;
            auto found=stats.find(cta);
            if (found==stats.end()) continue;
            Lines combined;
            for (unsigned space=0;space<SpaceCount;++space) if (spaces & (1u<<space)) {
                const auto& acc=found->second[space];
                raw_samples+=acc.samples; requests+=weight*acc.samples;
                sectors+=weight*acc.sectors; expected+=weight*acc.expected; line_count+=weight*acc.lines;
                combined.insert(acc.unique.begin(),acc.unique.end());
            }
            unique+=weight*combined.size(); raw_unique+=combined.size();
            raw_union.insert(combined.begin(),combined.end());
        }
        return {{"samples",raw_samples},{"weighted_samples",requests},{"mean_sectors_per_req",ratio(sectors,requests)},
            {"mean_expected_sectors_per_req",ratio(expected,requests)},{"mean_lines_per_req",ratio(line_count,requests)},
            {"mean_cta_unique_lines",ratio(unique,ctas)},{"unique_lines",raw_union.size()},
            {"cross_cta_sharing_ratio",ratio(raw_unique,raw_union.size())}};
    }

    Json finish(const SummaryConfig& cfg) const {
        const unsigned all=(1u<<SpaceCount)-1, read_mask=(1u<<GlobalRead)|(1u<<Ldgsts);
        Json result={{"global_samples",global},{"local_samples",local},{"ldgsts_samples",async},
            {"read_samples",reads},{"write_samples",writes},{"sampled_ctas",sampled.size()},
            {"mem_sample_stride",cfg.mem_sample_stride},{"global_unique_lines",lines.size()},{"unique_4k_pages",small_pages.size()},
            {"unique_2m_pages",large_pages.size()},{"spatial_locality_ratio",ratio(lines.size(),32.*small_pages.size())},
            {"shared_samples",shared},{"mean_bank_conflict_wavefronts",ratio(waves_sum,shared)},
            {"max_bank_conflict_wavefronts",waves_max},{"const_samples",constant},
            {"const_mean_unique_addrs_per_warp",ratio(const_sum,constant)},
            {"atomg_samples",atomg},{"redg_samples",redg},{"atoms_samples",atoms}};
        auto total_stats=aggregate(cfg,all);
        for (auto key : {"mean_sectors_per_req","mean_expected_sectors_per_req","mean_lines_per_req","mean_cta_unique_lines"})
            result[key]=total_stats[key];
        result["cross_cta_line_sharing_ratio"]=total_stats["cross_cta_sharing_ratio"];
        const char* names[]={"global_read","global_write","ldgsts","local_read","local_write","atomg","redg"};
        for (unsigned space=0;space<SpaceCount;++space) result["by_space"][names[space]]=aggregate(cfg,1u<<space);
        auto working_set=[&](std::string prefix,const Json& metrics) {
            for (auto key : {"unique_lines","mean_cta_unique_lines","cross_cta_sharing_ratio"}) result[prefix+key]=metrics.at(key);
        };
        working_set("global_write_",result["by_space"]["global_write"]);
        working_set("read_",aggregate(cfg,read_mask));
        result["local_mean_cta_unique_lines"]=aggregate(cfg,(1u<<LocalRead)|(1u<<LocalWrite))["mean_cta_unique_lines"];
        working_set("wave_",aggregate(cfg,all,true));
        working_set("wave_read_",aggregate(cfg,read_mask,true));
        working_set("wave_write_",aggregate(cfg,1u<<GlobalWrite,true));
        result["wave_sampled_ctas"]=std::count_if(sampled.begin(),sampled.end(),[](uint32_t cta){return cta<32;});
        for (size_t index=0;index<l1_global_read.size();++index) {
            auto key=std::to_string(l1_k[index])+"k";
            const auto& gr=l1_global_read[index]; const auto& lr=l1_local_read[index];
            result["l1_global_read_hit_rates"][key]=ratio(gr.hits,gr.accesses);
            result["l1_local_read_hit_rates"][key]=ratio(lr.hits,lr.accesses);
            result["l1_hit_rates"][key]=ratio(gr.hits+lr.hits,gr.accesses+lr.accesses);
        }
        for (uint32_t slot=0;slot<64;++slot) {
            uint64_t cta=slot<32 ? slot : 32+uint64_t(slot-32)*cfg.tail_stride;
            if (cta>=cfg.grid_ctas) break;
            auto total=cfg.cta_total_mem_ops[slot];
            auto captured=packets.count(cta) ? packets.at(cta) : 0;
            result["cta_total_mem_ops"].push_back(total);
            result["sampling_completeness"].push_back({{"cta_id",cta},{"captured",captured},
                {"fraction",total ? ratio(captured,total) : 1.0},{"truncated",captured<total}});
        }
        for (size_t index=0;index<4;++index) {
            result["wave_l2_hit_rates"][std::to_string(l2_m[index])+"m"]=ratio(wave_l2[index].hits,wave_l2[index].accesses);
            result["l2_hit_rates"][std::to_string(l2_m[index])+"m"]=ratio(l2[index].hits,l2[index].accesses);
        }
        auto hotspots=[&](const std::string& prefix,const auto& counts,const char* unique_key) {
            std::array<double,4> top{};
            double sum=0,squares=0;
            for (const auto& item : counts) {
                double count=item.second; sum+=count; squares+=count*count;
                for (auto& value : top) if (count>value) std::swap(count,value);
            }
            result[prefix+unique_key]=counts.size();
            result[prefix+"effective_hotspots"]=ratio(sum*sum,squares);
            result[prefix+"top1_share"]=ratio(top[0],sum);
            result[prefix+"top4_share"]=ratio(top[0]+top[1]+top[2]+top[3],sum);
        };
        auto weighted=[&](const auto& targets) {
            std::unordered_map<uint64_t,double> counts;
            for (const auto& cta : targets) for (const auto& entry : cta.second)
                counts[entry.first]+=cta_weight(cfg,cta.first)*entry.second;
            return counts;
        };
        hotspots("global_atomic_",weighted(word_targets),"unique_addrs");
        hotspots("global_atomic_sector_",weighted(sector_targets),"unique");
        hotspots("shared_atomic_",shared_targets,"unique_addrs");
        uint64_t global_max_progress = 1;
        const unsigned phase_slots = cfg.grid_ctas > 32 && std::any_of(phases.begin(), phases.end(),
            [](const Phase& phase) { return phase.cta < 32; }) ? 32 : 64;
        for (const auto& entry : word_targets) {
            auto slot=sample_slot(cfg,entry.first);
            if (slot<phase_slots) global_max_progress=std::max(global_max_progress,cfg.sampled_progress[slot]);
        }
        std::array<std::unordered_map<uint64_t,uint64_t>,16> owners;
        Targets addr_ctas;
        for (const auto& phase : phases) {
            auto slot = sample_slot(cfg,phase.cta);
            if (slot >= phase_slots) continue;
            unsigned bin = std::min(15u, (unsigned)(ratio(phase.progress, global_max_progress) * 16.0));
            owners[bin][phase.addr] |= uint64_t(1) << slot;
            addr_ctas[phase.addr] |= uint64_t(1) << slot;
        }
        double pairs = 0, possible = 0;
        for (size_t bin = 0; bin < 16; ++bin) for (const auto& entry : owners[bin]) {
            int count = __builtin_popcountll(entry.second);
            pairs += double(count) * (count - 1);
            possible += double(count) * (__builtin_popcountll(addr_ctas.at(entry.first)) - 1);
        }
        result["atomic_phase_overlap"] = ratio(pairs, possible);
        return result;
    }
};
