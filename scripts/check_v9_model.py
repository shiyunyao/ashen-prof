#!/usr/bin/env python3
"""Offline Stage 2 contract and physics checks; does not require CUDA."""

import copy
import json
import math
import sys
from statistics import median
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_profiler._v9_calibration import KIB, interpolate
from fast_profiler.vprof_v9 import load_hw_v9, predict_kernel
from fast_profiler._v9_schedule import critical_service, ready_queue_cycles, simulate_128sm_schedule
from fast_profiler.vprof_v9 import _account, _raw_interval, _traffic
from collections import Counter


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    hw = load_hw_v9()
    data = json.loads((ROOT/'results/hw_params_4090_v9_2.json').read_text())
    assert hw['clock_mhz'] == median(metrics['sm__cycles_elapsed.avg.per_second']['value']/1e6
                                     for metrics in data['ncu'].values() if 'sm__cycles_elapsed.avg.per_second' in metrics)
    assert hw['clock_mhz_std'] > 0 and hw['l1_lat'] >= 25
    assert load_hw_v9(ROOT/'results/hw_params_4090_v9.json')['l1_lat'] == 35
    for population in (.5, 1, 1.5, 2, 16):
        def rho(count):
            return 1-1/sum(math.perm(count, busy)/2**busy for busy in range(count+1))
        low = math.floor(population)
        expected = rho(low)+(population-low)*(rho(low+1)-rho(low))
        assert math.isclose(ready_queue_cycles(10, 30, population), 10/expected)
    assert simulate_128sm_schedule(None, 1, 1, 1, [0,20], [0,1], 15) == 20
    banks = dict(hw['bank_curve'])
    assert banks[1] == 1 and math.isclose(banks[32], 32, abs_tol=.05)
    mixed = {'executed_opcodes': {'HMMA.1688.F32': 8, 'HMMA.16816.F32': 4}, 'total_warp_insts': 12}
    counts, issued, *_ = _account({'dynamic_summary': mixed}, 1, 1, False)
    assert counts['tensor_fp16'] == 8 and issued == 12
    for sectors, expected, locality, scatter in [(4, 4, 0, 0), (8, 8, 0, 0), (16, 16, 0, 0),
                                                (6, 4, 0, .5), (8, 4, 0, 1), (32, 4, 0, 1), (32, 4, .5, .5)]:
        memory = dict(mean_sectors_per_req=sectors, mean_expected_sectors_per_req=expected,
                      mean_lines_per_req=sectors, spatial_locality_ratio=locality)
        traffic = _traffic({'memory_summary': memory}, hw, Counter(lsu_global=1), Counter(), True,
                           1, 32, 1, 32*KIB, 'cold', hw['clock_mhz'])
        effective_bw = traffic['pred_dram_bytes'] / traffic['dram_bw']
        stride = interpolate(hw['dram_stride_curve'], sectors/expected)
        factor = stride*(1-scatter) + hw['random_factor']*scatter
        assert math.isclose(effective_bw, hw['dram_read_bpc']*factor)
    memory = {'by_space': {'global_read': {'mean_sectors_per_req': 1}, 'local_write': {'mean_sectors_per_req': 16}},
              'l1_global_read_hit_rates': {'4k': 0., '8k': 1.}, 'l1_local_read_hit_rates': {'4k': 1.}}
    traffic = _traffic({'memory_summary': memory}, hw, Counter(lsu_global=1, lsu_local=1), Counter(lsu_local_writes=1),
                       True, 2, 32, 2, 8*KIB, 'warm', hw['clock_mhz'])
    assert traffic['pred_l1_sectors']==34 and traffic['pred_l2_read_bytes']==64 and traffic['pred_l2_write_bytes']==1024
    assert traffic['pred_dram_read_bytes']==0 and traffic['pred_l2_hit_rate']==1
    assert critical_service(80, 4, 1) == 80 and critical_service(80, 4, 2) == 40
    assert critical_service(80, 5, 2) == 80
    chain = {'bb_start_pcs': [32, 0], 'dynamic': {'bb_warp_exec': [0, 100]},
             'cfg_analysis': {'blocks': {'0': [0, 16], '32': [32]}, 'raw_dependencies': [(0, 16, 'R0')]},
             'pc_units': {'0': 'int32'}}
    assert _raw_interval(chain, hw, Counter()) == hw['latency']['int32']/2
    chain['dynamic']['bb_warp_exec'].reverse()
    assert _raw_interval(chain, hw, Counter()) == 0
    cases = json.loads((ROOT/'results/v9_0/stage1_collision_check.json').read_text())['cases']
    predicted = {name: predict_kernel(item, hw) for name, item in cases.items()}
    require(len(cases) == 25, f'expected 25 cases, got {len(cases)}')
    require(all(item['status'] == ('unsupported' if name == 'canary_persistent_queue' else 'ok') and
                (item['predicted_cycles'] is None if name == 'canary_persistent_queue' else
                 math.isfinite(item['predicted_cycles'])) for name, item in predicted.items()),
            'a saved Stage 1 summary did not predict cleanly')
    refusal = predicted['canary_persistent_queue']
    require(refusal['status'] == 'unsupported' and refusal['predicted_cycles'] is None, 'unsupported canary was predicted')

    def greater(names):
        values = [predicted[name]['predicted_cycles'] for name in names]
        require(all(a > b for a, b in zip(values, values[1:])), f'expected strict physical ordering: {names} -> {values}')

    greater(['atomg_hotspot_1', 'atomg_hotspot_4', 'atomg_hotspot_16', 'atomg_hotspot_256', 'atomg_uniform'])
    require(predicted['atomg_hotspot_1']['predicted_cycles'] > predicted['atomg_staggered']['predicted_cycles'], 'atomic phase overlap direction failed')
    require(predicted['atomg_hotspot_1']['predicted_cycles'] >= predicted['redg_hotspot_1']['predicted_cycles'], 'RED advantage missing')
    stride = [predicted[f'mem_stride_{value}_16m']['predicted_cycles'] for value in (1, 8, 32)]
    require(stride[2] >= stride[1] > stride[0], f'sector traffic ordering failed: {stride}')
    shared = [predicted[f'mem_shared_stride_{value}']['predicted_cycles'] for value in (1, 8, 32)]
    require(shared[0] < shared[1] < shared[2], f'shared bank-conflict direction failed: {shared}')
    require(predicted['ctrl_lane_divergent_loop']['predicted_cycles'] > predicted['ctrl_fixed_loop']['predicted_cycles'], 'divergence direction failed')
    require(predicted['sync_bar_staggered']['predicted_cycles'] > predicted['sync_bar_aligned']['predicted_cycles'], 'barrier skew direction failed')
    require(predicted['mem_const_divergent']['predicted_cycles'] > predicted['mem_const_uniform']['predicted_cycles'], 'constant divergence direction failed')
    require(predicted['mem_local_spill_large']['predicted_cycles'] > predicted['mem_local_spill_small']['predicted_cycles'], 'local spill direction failed')

    base = copy.deepcopy(cases['mem_stride_1_16m'])
    base['dynamic_summary'].pop('executed_opcodes', None)
    base['dynamic_summary'].pop('opcode_lanes', None)
    base['dynamic_summary']['unit_dynamic_counts'] = {'fp32': 1000000}
    base['dynamic_summary']['total_warp_insts'] = 1000000
    base['launch']['block_dim'] = [128, 1, 1]
    base['launch']['grid_dim'] = [1024, 1, 1]
    base['resources']['num_regs'] = 16
    base['static'] = {'unit_counts': {'fp32': 1}, 'unsupported_opcodes': {}}
    fp = predict_kernel(base, hw)
    base['dynamic_summary']['unit_dynamic_counts'] = {'fp64': 1000000}
    d_fp = predict_kernel(base, hw)['predicted_cycles']/fp['predicted_cycles']
    require(d_fp >= 30, f'FP64 pipe not close to AD102 1:64 cliff: {d_fp}')

    tensor = copy.deepcopy(base)
    tensor['dynamic_summary'].update(unit_dynamic_counts={'tensor_fp16': 1000000}, total_warp_insts=1000000)
    hmma = predict_kernel(tensor, hw)
    tensor['dynamic_summary'].update(unit_dynamic_counts={'tensor_int8': 1000000})
    imma = predict_kernel(tensor, hw)
    require(hmma['predicted_cycles']/imma['predicted_cycles'] > 1.5, 'IMMA throughput advantage missing')

    waves = []
    for grid in (255, 256, 257):
        item = copy.deepcopy(base)
        item['launch']['grid_dim'] = [grid, 1, 1]
        item['launch']['block_dim'] = [128, 1, 1]
        item['launch']['dynamic_shared_bytes'] = 44*KIB
        item['resources']['static_shared_bytes'] = 0
        waves.append(predict_kernel(item, hw, dse_overrides={'dynamic_shared_bytes': 44*KIB, 'grid_ctas': grid})['predicted_cycles'])
    require(waves[2] > waves[1] and abs(waves[1]-waves[0])/max(waves[:2]) < .03,
            f'partial-wave cliff missing: {waves}')

    front, back = copy.deepcopy(cases['skew_front']), copy.deepcopy(cases['skew_back'])
    front['dynamic']['cta_work_insts'] = list(range(1, 513))
    back['dynamic']['cta_work_insts'] = list(reversed(front['dynamic']['cta_work_insts']))
    skew = [predict_kernel(item, hw)['predicted_cycles'] for item in (front, back)]
    require(skew[0] != skew[1], f'ordered heavy-tail scheduler had no effect: {skew}')
    state = cases['mem_stride_8_16m']
    require(predict_kernel(state, hw, l2_state='cold')['pred_dram_bytes'] >
            predict_kernel(state, hw, l2_state='warm')['pred_dram_bytes'], 'L2 cold state did not add DRAM traffic')
    unknown = copy.deepcopy(state)
    unknown['static']['unsupported_opcodes'] = {'XYZ.UNKNOWN': 1}
    out = predict_kernel(unknown, hw)
    require(out['unsupported_opcodes'] and out['confidence'] == 'low', 'unknown opcode was silently accepted')
    for count, validity in [(4,'degraded_unknown_opcode'), (5,'unsupported')]:
        unknown['dynamic_summary']['executed_opcodes'] = {'NOP': 100-count, 'XYZ.UNKNOWN': count}
        out = predict_kernel(unknown, hw)
        assert out['dse_validity']==validity and out['confidence']=='low'
        assert (out['predicted_cycles'] is None)==(count==5)
        assert any('XYZ.UNKNOWN' in reason for reason in out['dse_validity_reasons'])

    fallback = {'mode': 'static_fallback', 'launch': {'grid_dim': [128,1,1], 'block_dim': [128,1,1]},
                'resources': {'registers': 16}, 'static': {'unit_counts': {'fp32': 4}, 'instruction_count': 4,
                'unsupported_opcodes': {}}, 'cfg_analysis': {}, 'dse_validity': 'reusable',
                'unknown_dynamic_fields': ['memory_address_locality']}
    out = predict_kernel(fallback, hw)
    require(out['status'] == 'ok' and out['confidence'] == 'low' and out['is_static_fallback'], 'static fallback failed')

    print('case | measured CTA cycles | predicted grid cycles | ratio')
    rows = {row['case']: row for axis in json.loads((ROOT/'results/hw_params_4090_v9.json').read_text())['axes'].values() for row in axis['cases']}
    for name, out in predicted.items():
        if name not in rows or out['predicted_cycles'] is None:
            continue
        measured = rows[name]['cycles_mean']
        grid = out['predicted_cycles']
        ratio = grid/measured if measured else float('inf')
        print(f'{name} | {measured:.1f} | {grid:.1f} | {ratio:.2f}')
        require(.02 < ratio < 100, f'{name} outside sanity range: {ratio}')
    print('v9 checks passed')


KIB = 1024
if __name__ == '__main__':
    main()
