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
    using Ways = std::array<uint64_t, 8>;
    std::unordered_map<uint64_t, Ways> sets;
    uint64_t hits = 0, accesses = 0;

    void access(uint64_t line, uint32_t bytes, uint32_t owner) {
        auto& ways = sets[(uint64_t(owner) << 32) | (line % (bytes / (128 * 8)))];
        auto found = std::find(ways.begin(), ways.end(), line + 1);
        hits += found != ways.end();
        ++accesses;
        std::move_backward(ways.begin(), found == ways.end() ? ways.end()-1 : found, found == ways.end() ? ways.end() : found+1);
        ways.front() = line + 1;
    }
};

struct MemorySummary {
    using Targets = std::unordered_map<uint64_t, uint64_t>;
    struct Phase { uint32_t cta; uint64_t addr, progress; };
    Targets global_targets, shared_targets;
    std::vector<Phase> phases;
    std::unordered_set<uint64_t> lines, small_pages, large_pages;
    std::unordered_map<uint32_t, std::unordered_set<uint64_t>> cta_lines;
    std::unordered_set<uint32_t> sampled;
    std::unordered_map<uint32_t,uint32_t> packets;
    std::array<CacheEstimate,4> l1, l2, wave_l2;
    const static constexpr uint32_t l1_k[] = {32,64,100,128}, l2_m[] = {16,32,48,72};
    uint64_t global=0, local=0, async=0, reads=0, writes=0, shared=0, constant=0;
    uint64_t sectors_sum=0, expected_sectors_sum=0, lines_sum=0, waves_sum=0, waves_max=0, const_sum=0;
    uint64_t atomg=0, redg=0, atoms=0;

    void add(const MemPacket& packet) {
        auto flags = packet.flags;
        sampled.insert(packet.cta_id);
        ++packets[packet.cta_id];
        std::set<uint64_t> sectors, request_lines, addresses;
        std::array<std::set<uint64_t>,32> banks;
        for (unsigned lane=0; lane<32; ++lane) {
            if (!(packet.active_mask & (1u << lane))) continue;
            auto addr = packet.addrs[lane];
            addresses.insert(addr);
            if (flags & (FLAG_ATOMIC | FLAG_RED))
                ++((flags & FLAG_SHARED) ? shared_targets : global_targets)[addr];
            if (flags & FLAG_SHARED) banks[(addr >> 2) & 31].insert(addr >> 2);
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
            if (flags & (FLAG_ATOMIC | FLAG_RED)) {
                if (flags & FLAG_RED) ++redg; else ++atomg;
                for (auto addr : addresses) phases.push_back({packet.cta_id,addr,packet.progress});
            }
            sectors_sum+=sectors.size(); lines_sum+=request_lines.size();
            auto active_bytes=uint64_t(__builtin_popcount(packet.active_mask))*packet.size_bytes;
            expected_sectors_sum+=std::max<uint64_t>(1,(active_bytes+31)/32);
            for (auto line : request_lines) {
                lines.insert(line); cta_lines[packet.cta_id].insert(line);
                small_pages.insert(line/32); large_pages.insert(line/16384);
                for (size_t index=0;index<4;++index) {
                    l1[index].access(line,l1_k[index]*1024,packet.cta_id);
                    l2[index].access(line,l2_m[index]*1024*1024,0);
                    if (packet.cta_id<32) wave_l2[index].access(line,l2_m[index]*1024*1024,0);
                }
            }
        }
    }

    static double ratio(double numerator, double denominator) { return denominator ? numerator/denominator : 0; }

    Json finish(const SummaryConfig& cfg) const {
        uint64_t sum_unique=0;
        for (const auto& item : cta_lines) sum_unique+=item.second.size();
        Json result={{"global_samples",global},{"local_samples",local},{"ldgsts_samples",async},
            {"read_samples",reads},{"write_samples",writes},{"mean_sectors_per_req",ratio(sectors_sum,reads+writes)},
            {"mean_expected_sectors_per_req",ratio(expected_sectors_sum,reads+writes)},
            {"mean_lines_per_req",ratio(lines_sum,reads+writes)},{"sampled_ctas",sampled.size()},
            {"mean_cta_unique_lines",ratio(sum_unique,sampled.size())},{"global_unique_lines",lines.size()},
            {"cross_cta_line_sharing_ratio",ratio(sum_unique,lines.size())},{"unique_4k_pages",small_pages.size()},
            {"unique_2m_pages",large_pages.size()},{"spatial_locality_ratio",ratio(lines.size(),32.*small_pages.size())},
            {"shared_samples",shared},{"mean_bank_conflict_wavefronts",ratio(waves_sum,shared)},
            {"max_bank_conflict_wavefronts",waves_max},{"const_samples",constant},
            {"const_mean_unique_addrs_per_warp",ratio(const_sum,constant)},
            {"atomg_samples",atomg},{"redg_samples",redg},{"atoms_samples",atoms}};
        std::unordered_set<uint64_t> wave_lines;
        uint64_t wave_sum=0, wave_ctas=0;
        for (auto cta : sampled) if (cta<32) {
            ++wave_ctas;
            auto found=cta_lines.find(cta);
            if (found==cta_lines.end()) continue;
            wave_sum+=found->second.size();
            wave_lines.insert(found->second.begin(),found->second.end());
        }
        result["wave_sampled_ctas"]=wave_ctas;
        result["wave_unique_lines"]=wave_lines.size();
        result["wave_mean_cta_unique_lines"]=ratio(wave_sum,wave_ctas);
        result["wave_cross_cta_sharing_ratio"]=ratio(wave_sum,wave_lines.size());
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
            result["l1_hit_rates"][std::to_string(l1_k[index])+"k"]=ratio(l1[index].hits,l1[index].accesses);
            result["l2_hit_rates"][std::to_string(l2_m[index])+"m"]=ratio(l2[index].hits,l2[index].accesses);
        }
        auto hotspots=[&](const std::string& prefix,const Targets& counts) {
            std::array<uint64_t,4> top{};
            double sum=0,squares=0;
            for (const auto& item : counts) {
                auto count=item.second; sum+=count; squares+=double(count)*count;
                for (auto& value : top) if (count>value) std::swap(count,value);
            }
            result[prefix+"unique_addrs"]=counts.size();
            result[prefix+"effective_hotspots"]=ratio(sum*sum,squares);
            result[prefix+"top1_share"]=ratio(top[0],sum);
            result[prefix+"top4_share"]=ratio(top[0]+top[1]+top[2]+top[3],sum);
        };
        hotspots("global_atomic_",global_targets); hotspots("shared_atomic_",shared_targets);
        uint64_t global_max_progress = 1;
        const unsigned phase_slots = cfg.grid_ctas > 64 && std::any_of(phases.begin(), phases.end(),
            [](const Phase& phase) { return phase.cta < 32; }) ? 32 : 64;
        for (size_t slot = 0; slot < phase_slots; ++slot)
            global_max_progress = std::max(global_max_progress, cfg.sampled_progress[slot]);
        std::array<std::unordered_map<uint64_t,uint64_t>,16> owners;
        uint64_t all_atomic_ctas = 0;
        for (const auto& phase : phases) {
            auto slot = sample_slot(cfg,phase.cta);
            if (slot >= phase_slots) continue;
            unsigned bin = std::min(15u, (unsigned)(ratio(phase.progress, global_max_progress) * 16.0));
            owners[bin][phase.addr] |= uint64_t(1) << slot;
            all_atomic_ctas |= uint64_t(1) << slot;
        }
        int total_ctas = __builtin_popcountll(all_atomic_ctas);
        double pairs = 0, possible = 0;
        for (size_t bin = 0; bin < 16; ++bin) for (const auto& entry : owners[bin]) {
            int count = __builtin_popcountll(entry.second);
            pairs += double(count) * (count - 1);
            possible += double(count) * std::max(0, total_ctas - 1);
        }
        result["atomic_phase_overlap"] = ratio(pairs, possible);
        return result;
    }
};
