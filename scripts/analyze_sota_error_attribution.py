#!/usr/bin/env python3
"""Replay the frozen SOTA kernels and audit work, service rate and memory roofs offline."""
import argparse
import csv
import io
import json
import math
import sys

from parse_sota_deep_profile import METRICS, OUTPUT as DEEP, PIPE_INST, STALLS
from parse_sota_ncu import CASES
from run_sota_blind_eval import CACHE, CSV as BLIND, FIELDS, HW, MODEL, OUT, SPEC, verify_pin

sys.path.insert(0, str(MODEL.parent))
import vprof


CSV = OUT / 'sota_error_attribution.csv'
REPORT = OUT.parent / 'SOTA_ERROR_ATTRIBUTION.md'
GROUPS = {
    'tensor': (['tensor'], ['tensor']), 'fma': (['fp32'], ['fma']),
    'alu_uniform': (['integer'], ['alu', 'uniform']), 'lsu': (['shared', 'global'], ['lsu']),
    'xu': (['sfu'], ['xu']), 'cbu': (['control', 'barrier'], ['cbu']),
    'remainder': (['other'], ['adu', 'fp64', 'uncovered']),
}
PATHS = {
    'cutlass': 'The K mainloop is the only HMMA back edge. The predicated entry EXIT cuts off setup and the branched epilogue (0x2f50); zero modeled FP32 is not zero executed FMA.',
    'marlin': 'The HMMA interval spans stripe computation AND conditional reduction/writeback: 0x4200 can jump to 0x6a00. Mutually exclusive paths and the 0x4c50 lock poll all get one body weight; neither reduction frequency nor spin trips are recovered.',
    'flash_attn2': 'The short HMMA interval overlaps, but does not contain, the 600-instruction KV back edge (0x38c0–0x5e30; 128 HMMA, 34 MUFU). Repeated softmax/rescaling and the output path are not priced by their trips; modeled FP32 and SFU are both zero.',
}
MECHANISMS = {
    'cutlass': 'Omitted setup/epilogue work vs higher modeled cycles/warp-inst; overlap adds compute/memory cycles.',
    'marlin': 'Overweighted stripe/reduction paths vs lower modeled cycles/warp-inst; barrier pressure without a drain charge.',
    'flash_attn2_s1024': 'Missing repeated softmax work vs higher modeled cycles/warp-inst; L2, not DRAM, sets the transfer roof.',
    'flash_attn2_s4096': 'Missing repeated softmax work offsets only part of the false DRAM roof.',
}


def read_cases(path):
    with path.open(newline='') as handle:
        records = list(csv.DictReader(handle))
    rows = {row['case']: row for row in records}
    if len(rows) != len(records) or rows.keys() != CASES.keys():
        raise ValueError(f'{path}: expected six distinct manifest cases')
    return rows


def same(label, actual, expected, tolerance=0):
    if not math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0):
        raise ValueError(f'{label}: {actual} != {expected}')


def loop_audit(section, spec, mix):
    regions = vprof.loop_regions(section)
    counts = vprof.classify(section['opcodes'])
    body = min((region for region in regions if any(inst['opcode'].startswith('HMMA') for inst in region)), key=len)
    body_mix = vprof.classify([inst['opcode'] for inst in body])
    start, end = body[0]['pc'], body[-1]['pc']
    outside = [inst for inst in section['instructions'] if not start <= inst['pc'] <= end]
    first_exit = next(index for index, inst in enumerate(outside) if inst['opcode'] == 'EXIT')
    prefix = vprof.classify([inst['opcode'] for inst in outside[:first_exit + 1]])
    weight = spec['warp_hmma_count'] / body_mix['tensor']
    warps = spec['grid_ctas'] * math.ceil(spec['threads_per_cta'] / 32)
    for key in mix:
        estimate = spec['warp_hmma_count'] if key == 'tensor' else body_mix[key] * weight + prefix[key] * warps
        same(f'loop reconstruction/{key}', estimate, mix[key])
    return dict(back_edges=len(regions), back_edge_intervals=';'.join(
        f"{region[0]['pc']:#x}-{region[-1]['pc']:#x}" for region in regions),
        selected_loop=f'{start:#x}-{end:#x}', static_total=sum(counts.values()), static_inside=len(body),
        static_outside=len(outside), static_outside_charged=first_exit + 1, first_outside_exit=hex(outside[first_exit]['pc']),
        body_hmma=body_mix['tensor'], body_weight=weight, outside_weight=warps)


def replay(library, shape, hardware, blind):
    spec = vprof.load_spec(SPEC, library, shape)
    sections = vprof.parse_sass((CACHE / f'{library}.sass').read_text())
    section = vprof.select_section(sections, spec['kernel_key'])
    cache = CACHE / f'{library}.res'
    if not cache.is_file():
        raise FileNotFoundError(cache)
    resources = vprof.parse_resources(None, cache)[section['name']].copy()
    resources['shared_bytes'] += spec['dynamic_shared_bytes']
    transactions = vprof.global_transaction_model(spec)
    mix, _ = vprof.warp_instruction_mix(spec, section, transactions['logical_bytes_per_warp'])
    model = vprof.model(library, shape, hardware, spec, section, resources)
    if mix != model['dynamic_instruction_counts']:
        raise ValueError('instruction mix differs from model')
    replayed = dict(vprof_cycles=model['predicted_cycles'], vprof_warp_inst=sum(mix.values()),
                    vprof_tensor_inst=mix['tensor'], **{key: model[key] for key in FIELDS})
    for key, value in replayed.items():
        if str(value) != blind[key]:
            raise ValueError(f'{blind["case"]}: frozen {key} differs: {value} vs {blind[key]}')
    device = hardware['device']
    occupancy = vprof.occupancy(spec, resources, device['sm_count'], device)
    active_sms = min(device['sm_count'], spec['grid_ctas'])
    active_warps = min(occupancy['active_warps_per_sm'], spec['grid_ctas'] * occupancy['warps_per_cta'] / active_sms)
    return dict(case=blind['case'], **replayed, **loop_audit(section, spec, mix), active_sms=active_sms,
                vprof_active_warps=active_warps, vprof_shared_conflict_factor=model['shared_bank_conflict_factor'],
                **{f'vprof_{key}': value for key, value in mix.items()})


def instruction_audit(row, deep, blind):
    for metric in PIPE_INST:
        pipe = metric.removeprefix('sm__inst_executed_pipe_').split('.')[0]
        row[f'pipe_{pipe}'] = int(deep[metric])
    measured = int(deep['sm__inst_executed.sum'])
    predicted = row['vprof_warp_inst']
    same('blind/deep warp instructions', measured, int(blind['ncu_warp_inst']))
    same('blind/deep tensor instructions', row['pipe_tensor'], int(blind['ncu_tensor_inst']))
    pipe_sum = sum(int(deep[key]) for key in PIPE_INST)
    same('pipe coverage', 100 * pipe_sum / measured, float(deep['pipe_sum_coverage_pct']), 1e-10)
    row.update(ncu_warp_inst=measured, warp_inst_error_pct=100 * (predicted - measured) / measured,
               pipe_uncovered=measured - pipe_sum, pipe_sum_coverage_pct=float(deep['pipe_sum_coverage_pct']),
               thread_pred_on_ratio=float(deep['thread_pred_on_ratio']))
    for group, (categories, pipes) in GROUPS.items():
        row[f'delta_{group}'] = sum(row[f'vprof_{key}'] for key in categories) - sum(row[f'pipe_{key}'] for key in pipes)
    same('pipe delta closure', sum(row[f'delta_{group}'] for group in GROUPS), predicted - measured)

    cycles, reference = row['vprof_cycles'], int(blind['ncu_cycles'])
    pred_cpi, ref_cpi = cycles / predicted, reference / measured
    work = (predicted - measured) * (pred_cpi + ref_cpi) / 2
    service = (pred_cpi - ref_cpi) * (predicted + measured) / 2
    same('count/rate closure', work + service, cycles - reference, 1e-7)
    deep_cycles = int(deep['gpc__cycles_elapsed.max'])
    row.update(ncu_blind_cycles=reference, ncu_deep_cycles=deep_cycles, cycle_error_pct=100 * (cycles - reference) / reference,
               deep_cycle_error_pct=100 * (cycles - deep_cycles) / deep_cycles, vprof_cycles_per_warp_inst=pred_cpi,
               ncu_blind_cycles_per_warp_inst=ref_cpi, work_effect_cycles=work, service_effect_cycles=service,
               error_cancellation_detected=work * service < 0,
               cancellation_mechanism=MECHANISMS.get(row['case'], MECHANISMS.get(deep['library'])) if work * service < 0 else 'None')


def hardware_audit(row, deep, hardware):
    for metric in METRICS:
        if not math.isfinite(float(deep[metric])) or float(deep[metric]) < 0:
            raise ValueError(f'{row["case"]}: invalid {metric}')
    row.update(ncu_warps_active_pct=float(deep['sm__warps_active.avg.pct_of_peak_sustained_active']),
               ncu_issue_active_pct=float(deep['sm__issue_active.avg.pct_of_peak_sustained_elapsed']),
               smem_bank_conflict_ratio=float(deep['smem_bank_conflict_ratio']))
    max_warps = hardware['device'].get('max_warps_per_sm', 48)
    row['ncu_active_warps'] = row['ncu_warps_active_pct'] * max_warps / 100
    row['delta_active_warps'] = row['vprof_active_warps'] - row['ncu_active_warps']
    for pipe in ('tensor', 'fma', 'alu', 'lsu', 'xu'):
        if pipe in ('lsu', 'xu'):
            key = f'sm__inst_executed_pipe_{pipe}.avg.pct_of_peak_sustained_active'
        else:
            suffix = '_v2' if pipe == 'tensor' else ''
            key = f'sm__pipe_{pipe}_cycles_active{suffix}.avg.pct_of_peak_sustained_elapsed'
        row[f'ncu_{pipe}_pct'] = float(deep[key])
    for metric in STALLS:
        reason = metric.removeprefix('smsp__warp_issue_stalled_').split('_per_warp_active')[0]
        row[f'stall_{reason}_pct'] = float(deep[metric])
    row['stall_sum_pct'] = float(deep['stall_sum_pct'])
    for tier, metric in [('l2', 'lts__t_bytes.sum'), ('dram', 'dram__bytes.sum')]:
        row[f'ncu_{tier}_bytes'] = int(deep[metric])
        row[f'delta_{tier}_bytes'] = row[f'{tier}_traffic_bytes'] - row[f'ncu_{tier}_bytes']
    row['ncu_l2_sector_hit_pct'] = float(deep['lts__t_sector_hit_rate.pct'])
    row['l2_hit_gap_pp'] = 100 * row['l2_estimated_hit_rate'] - row['ncu_l2_sector_hit_pct']


def sensitivity(row, hardware):
    """One-input-at-a-time perturbations of the six unskewed tensor cases; positive = model high."""
    alpha = row['overlap_alpha']
    tensor, simt = row['tensor_cycles'], row['simt_compute_cycles']
    rates = hardware['v7_microbench']['streaming_bandwidth']
    l2_rate = rates['l2_resident_read']['effective_bytes_per_gpc_cycle'] * min(1, row['active_sms'] / 128)
    dram_rate = rates['dram_dominated_read']['effective_bytes_per_gpc_cycle']

    def cycles(simt_budget, l2_bytes, dram_bytes):
        compute = max(tensor, simt_budget) + alpha * min(tensor, simt_budget)
        l2, dram = l2_bytes / l2_rate, dram_bytes / dram_rate
        throughput = max(l2, dram, row['lsu_sector_cycles'])
        dominant = max(compute + row['barrier_drain_cycles'], l2, dram, row['critical_path_cycles'],
                       row['lsu_sector_cycles'] + row['exposed_latency_cycles'])
        return dominant + alpha * min(compute, throughput) + row['wave_overhead_cycles']

    l2, dram = row['l2_traffic_bytes'], row['dram_traffic_bytes']
    baseline = cycles(simt, l2, dram)
    same('frozen budget reconstruction', baseline, row['vprof_cycles'], 0.002)
    scale = (row['ncu_warp_inst'] - row['pipe_tensor']) / (row['vprof_warp_inst'] - row['vprof_tensor'])
    row['fixed_mix_count_effect_cycles'] = baseline - cycles(simt * scale, l2, dram)
    row['traffic_effect_cycles'] = baseline - cycles(simt, row['ncu_l2_bytes'], row['ncu_dram_bytes'])
    row['compute_memory_overlap_charge_cycles'] = alpha * min(row['compute_cycles'], row['throughput_cycles'])
    row['tensor_simt_overlap_charge_cycles'] = alpha * min(tensor, simt)


def analyze():
    verify_pin(MODEL)
    verify_pin(HW)
    hardware = json.loads(HW.read_text())
    deep, blind = read_cases(DEEP), read_cases(BLIND)
    rows = []
    for case, (library, shape) in CASES.items():
        if (deep[case]['library'], deep[case]['shape']) != (library, shape):
            raise ValueError(f'{case}: deep profile identity mismatch')
        row = replay(library, shape, hardware, blind[case])
        instruction_audit(row, deep[case], blind[case])
        hardware_audit(row, deep[case], hardware)
        sensitivity(row, hardware)
        rows.append(row)
    return rows


def table(headers, records):
    def line(cells):
        return '| ' + ' | '.join(map(str, cells)) + ' |'
    return '\n'.join([line(headers), line(['---'] * len(headers)), *(line(record) for record in records)])


def pipe_cells(row):
    for categories, pipes in GROUPS.values():
        measured = '+'.join(f"{row[f'pipe_{key}']:,}" for key in pipes)
        modeled = '+'.join(f"{row[f'vprof_{key}']:,.0f}" for key in categories)
        yield f'{measured} / {modeled}'


def top_stalls(row):
    reasons = [(value, key[6:-4]) for key, value in row.items() if key.startswith('stall_') and
               key not in ('stall_sum_pct', 'stall_selected_pct')]
    return ', '.join(f'{reason} {value:.2f}' for value, reason in sorted(reasons, reverse=True)[:3])


def render_report(rows):
    sections = [
        '# SOTA error cancellation on AD102 / 周期误差抵消归因',
        '**Result / 结论.** All six HMMA counts match, but none of the six total warp counts do. '
        'CUTLASS drops the epilogue, Marlin multiplies conditional reduction paths, and FlashAttention-2 drops repeated softmax work. '
        'The small cycle errors are not evidence of a correct instruction mix. 张量指令数由几何参数锚定；总周期接近，不代表执行路径正确。',
        'Cycle error uses the original blind launch (`sota_blind_results.csv`); pipes, stalls and bytes use the separate deep launch '
        '(`sota_deep_profile_ncu.csv`). Warp and tensor totals agree across launches; times differ. Both cycle denominators and errors '
        'are in `sota_blind/sota_error_attribution.csv`. Unless noted, Δ = VProf − NCU. 两次采集不可混用时间分母。',
        '## 1. Per-pipe instructions / 分管线指令',
        'Each cell is **NCU / VProf**, in executed warp instructions; `+` preserves the individual counters/categories in heading order. '
        'Groups are bookkeeping proxies, not an opcode-to-pipe oracle. In particular, uniform and packed FP instructions can land in '
        'VProf `other`; `LDGSTS` is `shared`, `BAR` is `control`, and `DEPBAR` is `barrier`. '
        'Uncovered = measured warp total minus the nine measured pipes. The seven signed group deltas in the CSV close exactly to Δwarp. '
        '覆盖率以 warp 指令为分母；pred-on 是活跃线程指令中谓词为真的比例，不是 warp 执行概率。',
        table(['Case', 'Tensor / tensor', 'FMA / fp32', 'ALU+uniform / integer', 'LSU / shared+global',
               'XU / sfu', 'CBU / control+barrier', 'ADU+FP64+uncovered / other', 'Coverage %', 'Pred-on ratio'],
              ((row['case'], *pipe_cells(row), f"{row['pipe_sum_coverage_pct']:.2f}", f"{row['thread_pred_on_ratio']:.4f}") for row in rows)),
        '## 2. Hardware bottleneck and stalls / 硬件压力与停顿',
        table(['Case', 'Warps/active SM V / NCU', 'Occ. %', 'Issue %', 'Tensor / FMA / ALU %', 'LSU / XU %',
               'SMEM conflicts/wavefront', 'Top three non-selected-state stalls (% per active warp)'],
              ((row['case'], f"{row['vprof_active_warps']:.0f} / {row['ncu_active_warps']:.3f}", f"{row['ncu_warps_active_pct']:.2f}",
                f"{row['ncu_issue_active_pct']:.2f}", ' / '.join(f'{row[f"ncu_{pipe}_pct"]:.2f}' for pipe in ('tensor', 'fma', 'alu')),
                f"{row['ncu_lsu_pct']:.2f} / {row['ncu_xu_pct']:.2f}", f"{row['smem_bank_conflict_ratio']:.5f}", top_stalls(row)) for row in rows)),
        'NCU warps/active SM = occupancy × 48. Issue and tensor/FMA/ALU cycle activity use elapsed denominators; LSU/XU are '
        '**instruction throughput relative to peak during active cycles**, not cycles busy. The CSV retains all 13 scheduler states, '
        'including selected and not_selected, without renormalizing. Math-pipe throttle leads in every case; Marlin also shows substantial '
        'barrier pressure. Neither high activity nor a stall percentage is an additive kernel cycle cost. 活跃 warp 数与预测接近；能驻留不等于能发射。',
        '## 3. Error-cancellation matrix / 误差抵消矩阵',
        table(['Case', 'Cycle Δ% (blind)', 'Warp Δ%', 'Count work / service residual (cycles)', 'Compute count effect / C↔M charge (cycles)',
               'Memory/L2 sign: Δ L2 / DRAM bytes; cycle effect', 'Latency/barrier: service sign; modeled drain / NCU barrier stall', 'Cancellation'],
              ((row['case'], f"{row['cycle_error_pct']:+.2f}", f"{row['warp_inst_error_pct']:+.2f}",
                f"{row['work_effect_cycles']:+,.0f} / {row['service_effect_cycles']:+,.0f}",
                f"{row['fixed_mix_count_effect_cycles']:+,.0f} / {row['compute_memory_overlap_charge_cycles']:+,.0f}",
                f"{row['delta_l2_bytes']:+,.0f} / {row['delta_dram_bytes']:+,.0f}; {row['traffic_effect_cycles']:+,.0f}",
                f"{row['service_effect_cycles']:+,.0f}; {row['barrier_drain_cycles']:.0f} / {row['stall_barrier_pct']:.2f}%",
                row['error_cancellation_detected']) for row in rows)),
        '**Exact cancellation test.** Write cycles = warp count W × effective cycles/warp-inst R (kernel elapsed time divided by chip-wide instructions, '
        'not instruction latency). Work = ΔW × mean(R); service = ΔR × mean(W), using the two endpoints. These signed terms sum exactly to the blind '
        'cycle error before rounding. Service is the exact sign of the combined non-count term; aggregate counters cannot separate its compute, memory '
        'and latency signs. Barrier evidence is shown as modeled drain / NCU barrier stall. `error_cancellation_detected` means work and service signs '
        'oppose, **not** that the net error is small. Service includes mix, parallelism, memory, waits and fixed costs; it is not a separately '
        'measured stall. 这是总误差的代数分解，不是硬件因果分解。',
        '**Model sensitivities, not additional summands.** Count effect = frozen cycles minus cycles with measured non-tensor count at fixed modeled '
        'non-tensor mix. All SIMT limits scale linearly in that experiment; missing opcode classes are not restored. C↔M charge = 0.25 × min(compute, '
        'throughput), positive relative to full overlap, not a measured overlap error. Traffic effect = frozen minus cycles after replacing only L2/DRAM '
        'byte volumes in their throughput roofs, retaining issue, injection rate, hit-dependent latency and overlap rules. A positive byte error on a '
        'losing roof need not cost a single cycle. `?` means the sign of net latency error is unidentifiable: exposed latency competes in a roof and '
        'is not automatically added. 四个观测维度不能当成四项独立的实测时钟相加。',
        '**Budgets behind the signs / 模型预算与实测命中率.** All cycle columns are VProf, not NCU timings. Hit compares estimated byte residency '
        'with measured **sector** hit %, not two identical counters; the raw 100.04% reading is retained.',
        table(['Case', 'Tensor / SIMT cycles', 'Exposed / wave cycles', 'L2 bytes V / NCU', 'DRAM bytes V / NCU', 'Hit % V / NCU'],
              ((row['case'], f"{row['tensor_cycles']:,.0f} / {row['simt_compute_cycles']:,.0f}",
                f"{row['exposed_latency_cycles']:,.0f} / {row['wave_overhead_cycles']:,.0f}",
                f"{row['l2_traffic_bytes']:,.0f} / {row['ncu_l2_bytes']:,}", f"{row['dram_traffic_bytes']:,.0f} / {row['ncu_dram_bytes']:,}",
                f"{100 * row['l2_estimated_hit_rate']:.2f} / {row['ncu_l2_sector_hit_pct']:.2f}") for row in rows)),
        '## SASS evidence / 回边与路径',
        table(['Case', 'Detected back edges (inclusive PCs)', 'Shortest HMMA interval', 'Inside / outside', 'Outside kept through EXIT',
               'HMMA in body', 'Body / outside weights (chip-wide)'],
              ((row['case'], f"{row['back_edges']}: {row['back_edge_intervals']}", row['selected_loop'],
                f"{row['static_inside']} / {row['static_outside']}", f"{row['static_outside_charged']} @ {row['first_outside_exit']}",
                row['body_hmma'], f"{row['body_weight']:,.0f} / {row['outside_weight']:,}") for row in rows)),
        'Back edges include the terminal branch-to-self; these are lexical PC intervals, not measured trip counts. Body weight = manifest HMMA / static '
        'body HMMA. Outside weight = launched warps, only up to the first lexical EXIT (predicated in all three). The script reconstructs every VProf '
        'category from these weights. Aggregate counters cannot identify execution counts at individual PCs. 回边不等于实测循环次数。',
        *[f'- **{library}:** {note}' for library, note in PATHS.items()],
        '## Interpretation / 分案例解释',
        '- **CUTLASS:** The tensor anchor survives the early EXIT but epilogue FMA does not. At m1024 the fixed-mix count deficit costs only 339 modeled '
        'cycles, while the model charges 11,627 cycles for incomplete compute/memory overlap. At m2048 excess predicted DRAM is below the L2 roof; it '
        'does not explain the +17.33% error. 漏算非张量指令与偏高的单位指令耗时相抵。',
        '- **Marlin:** The same padded MMA geometry gives both batches the same modeled mix. At fixed mix, the ~70% excess work adds only ~1.5k modeled '
        'cycles: tensor dominates and only a quarter of SIMT is charged alongside it. Barrier stalls are 9.77% / 10.31%, modeled drain is zero, and '
        'both launches read/write zero measured DRAM bytes. Synchronization is a candidate for the remaining underestimate, not a measured missing-cycle '
        'total. 归约分支重复计费，但同步代价可能低估。',
        '- **FlashAttention-2:** At s1024 missing repeated FMA/XU work coexists with an explicit +52,024-cycle overlap charge; excess DRAM bytes are '
        'non-binding. At s4096 the 0% modeled hit versus 95.52% measured puts 2.249 GB on DRAM instead of 0.137 GB. Substituting measured tier bytes '
        'alone removes 4.162M cycles, almost the entire net overprediction despite the instruction deficit. 短序列两项抵消；长序列缓存层级错判主导总误差。',
        '## Four blind spots and v8.0 priorities / 四个盲区与修正顺序',
        '1. **P0, path weights.** `fast_profiler/vprof.py:120` (`loop_regions`) slices lexical back edges; `:465`, `:476`, `:491` and `:503` '
        '(`warp_instruction_mix`) pick one interval, multiply it, truncate outside at EXIT, then reset tensor count. Build a control-flow graph with '
        'conditional exits and weights for K tiles, stripe reductions and causal KV tiles. Validate per-PC/block counts on held-out shapes.',
        '2. **P0, residency.** `resident_hit_rate` (`:408`) interpolates warm streaming samples by footprint; `multi_regime_cycles` (`:568`, `:575`) '
        'turns that scalar into DRAM bytes. Model KV tile reuse distance and scheduling order. Test fixed traffic with shuffled tile order and warm/cold '
        'runs; validate L2 **and** DRAM bytes before cycles.',
        '3. **P1, pipe service.** `classify`/`_classify` (`:236`, `:253`) group opcode names, not AD102 issue pipes; `occupancy` (`:398`) gives a '
        'residency ceiling and `multi_regime_cycles` (`:535`, `:547`, `:553`) converts it and coarse pipe maxima into service. Split uniform, packed '
        'math, conversion and LSU classes; validate issue-active and pipe throughput across residency sweeps, not just total warps.',
        '4. **P1, overlap and synchronization.** `multi_regime_cycles` (`:556`, `:560`, `:583`, `:588`, `:597`, `:613`) uses fixed overlap, '
        'residency-divided latency, optional staged rounds (absent here), and fixed wave costs. Model async producer/consumer and lock dependencies. '
        'Vary stage depth and stripe splits at fixed MMA work; validate barrier/scoreboard trends separately from wall time.',
        'Reproduce / 复核: `python3 scripts/analyze_sota_error_attribution.py --check`. No model fitting or frozen-file edits.',
    ]
    return '\n\n'.join(sections) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare both regenerated artifacts without writing')
    args = parser.parse_args()
    rows = analyze()
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    for path, content in ((CSV, buffer.getvalue()), (REPORT, render_report(rows))):
        data = content.encode('utf-8')
        if args.check:
            if not path.is_file() or path.read_bytes() != data:
                raise SystemExit(f'{path}: missing or stale; regenerate without --check')
        else:
            path.write_bytes(data)
    for row in rows:
        print('{case}: {back_edges} back edges, shortest HMMA {selected_loop}; {static_inside} inside, '
              '{static_outside} outside ({static_outside_charged} charged); {cancellation_mechanism}'.format(**row))
    for library, note in PATHS.items():
        print(f'{library}: {note}')


if __name__ == '__main__':
    main()
