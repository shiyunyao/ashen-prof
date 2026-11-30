"""Convert Phase 1 observations to service units; no kernel dispatch lives here."""

import json
import math
from pathlib import Path
from statistics import median, pstdev


ROOT = Path(__file__).resolve().parents[1]
KIB = 1024
MIB = KIB ** 2
SM_COUNT = 128
L2_BYTES = 72 * MIB
CARVEOUTS = (0, 8*KIB, 16*KIB, 32*KIB, 64*KIB, 100*KIB)
KNOBS = {'sm_count', 'l2_cache_bytes', 'dram_bw_scale', 'l2_bw_scale',
         'carveout_shared_bytes', 'max_regs_per_thread', 'tensor_throughput_scale',
         'clock_mhz', 'l2_state', 'grid_ctas_override', 'grid_ctas', 'dynamic_shared_bytes'}


def clip(value):
    return min(1., max(0., value))


def interpolate(curve, point):
    """Piecewise linear interpolation with constant extrapolation at both ends."""
    left, low = curve[0]
    for right, high in curve[1:]:
        if point <= right:
            return low + clip((point - left) / (right - left)) * (high - low)
        left, low = right, high
    return low


def overrides(values):
    values = dict(values or {})
    if unknown := values.keys() - KNOBS:
        raise ValueError(f'unknown DSE knobs: {sorted(unknown)}')
    if 'grid_ctas_override' in values:
        values.setdefault('grid_ctas', values.pop('grid_ctas_override'))
    for key, value in values.items():
        if key == 'l2_state':
            valid = value in ('cold', 'warm')
        elif key == 'carveout_shared_bytes':
            valid = value in CARVEOUTS
        elif key in ('dynamic_shared_bytes', 'sm_count', 'grid_ctas', 'max_regs_per_thread', 'l2_cache_bytes'):
            valid = isinstance(value, int) and value >= (0 if key == 'dynamic_shared_bytes' else 1)
        else:
            valid = math.isfinite(value) and value > 0
        if not valid:
            raise ValueError(f'invalid {key}: {value!r}')
    return values


def load_hw_v9(path=ROOT / 'results/hw_params_4090_v9_2.json', hw_overrides=None):
    data = json.loads(Path(path).read_text())
    axes = data['axes']
    rows = {row['case']: row for axis in axes.values() for row in axis['cases']}
    anchors = data['ncu']
    clocks = [axis['sm_mhz_after'] for axis in axes.values()]
    measured_clocks = [metrics['sm__cycles_elapsed.avg.per_second']['value']/1e6 for metrics in anchors.values()
                       if 'sm__cycles_elapsed.avg.per_second' in metrics] or clocks
    clock = median(measured_clocks)

    def metric(name, key):
        return anchors[name][key]['value']

    def per_cycle(name, key):
        return metric(name, key) / metric(name, 'sm__cycles_elapsed.avg')

    def span(name):
        return rows[name]['cta_cycles_per_outer_iteration']

    def sm_rate(name):
        """Warp instructions per busy SM cycle; do not count more than one resident wave."""
        row = rows[name]
        resident = min(row['grid'] / SM_COUNT, row['active_ctas_per_sm'])
        lanes = 32 if row['metadata']['work_unit'] == 'lane_ops' else 1
        return row['work_items'] / (lanes * row['grid']) * resident / row['cycles_mean']

    def chip_rate(name):
        return rows[name]['work_items'] / rows[name]['cycles_mean']

    def physical_bw(name):
        metrics = anchors.get(name, {})
        if not {'dram__bytes_read.sum', 'dram__bytes_write.sum', 'sm__cycles_elapsed.avg'} <= metrics.keys():
            return bandwidth(name)/(clock*1e6)
        return sum(metrics[f'dram__bytes_{direction}.sum']['value'] for direction in ('read', 'write')) / metrics['sm__cycles_elapsed.avg']['value']

    pipes = [('fp32', 'fp32_fma', 4), ('fp64', 'fp64_fma', 1/16),
             ('int32', 'int32_mad', 2), ('dp4a', 'dp4a_s8', 2), ('sfu', 'sfu_ex2', 1/2),
             ('tensor_fp16', 'hmma_fp16', None), ('tensor_bf16', 'hmma_bf16', None),
             ('tensor_tf32', 'hmma_tf32', None), ('tensor_fp8', 'qmma_fp8', None),
             ('tensor_int8', 'imma_s8', None)]
    rates, latency, efficiency = {}, {}, {}
    reference = rows['hmma_fp16_ilp4']
    tensor_rate = reference['work_items'] / (SM_COUNT * anchors['hmma_fp16_ilp4']['sm__cycles_elapsed.avg']['value'])
    for unit, stem, peak in pipes:
        measured = (sm_rate(stem + '_ilp8') if peak else
                    tensor_rate * reference['cycles_mean'] / rows[stem + '_ilp4']['cycles_mean'])
        rates[unit] = min(peak or measured, measured)
        efficiency[unit] = rates[unit] / (peak or measured)
        chain = rows[stem + '_ilp1']
        chains = chain['grid'] * chain['block'] / (32 if chain['metadata']['work_unit'] == 'warp_mma' else 1)
        latency[unit] = chain['cycles_mean'] / (chain['work_items'] / chains)
    rates.update(uniform=4, tensor_other=min(rate for unit, rate in rates.items() if unit.startswith('tensor')))
    latency.update(uniform=latency['int32'], tensor_other=max(latency.values()))

    loop_overhead = max(0., 1/sm_rate('mem_shared_stride_4') - 4)
    bank_curve = [(waves, float(waves) if waves < 4 else max(waves, 1/sm_rate(f'mem_shared_stride_{waves}') - loop_overhead))
                  for waves in (1, 2, 4, 8, 16, 32)]
    single = {unit: max(1 / rate, latency[unit] / 8) for unit, rate in rates.items()}
    single.update(tensor_fp16=1 / sm_rate('hmma_fp16_warps_8'), lsu_shared=bank_curve[0][1])
    overlap = {}
    for left, first, right, second in [('tensor_fp16', 'hmma', unit, label) for unit, label in
                                       [('fp32', 'fp32'), ('int32', 'int32'), ('sfu', 'sfu'), ('lsu_shared', 'shared')]] + [
                                       ('fp32', 'fp32', 'int32', 'int32'), ('fp32', 'fp32', 'sfu', 'sfu')]:
        pair = 1 / sm_rate(f'mix_{first}_{second}')
        overlap[left, right] = clip((single[left] + single[right] - pair) / min(single[left], single[right]))

    def bandwidth(name):
        return rows[name]['items_per_second']

    stream = [(size * MIB, bandwidth(f'mem_read_{size}m')) for size in (4, 32, 48, 64, 72, 80, 96, 128, 256)]
    peak = max(rate for size, rate in stream)
    dram = stream[-1][1]
    knee = next(size for size, rate in stream if rate == peak)
    residency = [(size/L2_BYTES, 1. if size <= knee else clip((1/dram - 1/rate) / (1/dram - 1/peak)))
                 for size, rate in stream]
    vector = [(fraction, per_cycle(name, 'lts__t_bytes.sum') if name in anchors else peak/(clock*1e6))
              for fraction, kind in [(0., 'read'), (.5, 'rw'), (1., 'write')]
              for name in [f'mem_l2_vec_{kind}_16m']]
    writeback = [(0., 0.)]
    for size in (16, 32, 48, 64, 72, 96, 256):
        name = f'mem_write_{size}m'
        if 'lts__t_sectors_op_write.sum' in anchors.get(name, {}):
            fraction = metric(name, 'dram__bytes_write.sum') / max(1., 32*metric(name, 'lts__t_sectors_op_write.sum'))
            writeback.append((size*MIB/L2_BYTES, max(writeback[-1][1], clip(fraction))))
    stride_rates = {1: 1.}
    for stride in (2, 4, 8, 16, 32):
        name = f'mem_stride_{stride}_256m'
        if name in anchors and 'mem_stride_1_256m' in anchors:
            amp = min(8, stride)
            stride_rates[amp] = min(stride_rates.get(amp, math.inf), physical_bw(name)/physical_bw('mem_stride_1_256m'))
    contig = [(chains, bandwidth(f'mem_mshr_contig_{chains}')) for chains in (1, 2, 4, 8)]
    chase = json.loads((ROOT / 'results/hw_params_4090.json').read_text())['measured_pointer_chase']

    def chase_latency(level):
        return chase[level]['clock_cycles'] / chase[level]['iterations']
    atomic = [(targets, chip_rate(f'atomg_hotspot_{targets}')) for targets in (1, 4, 16, 256)]
    uniform_targets = rows['atomg_uniform']['metadata']['param']
    atomic.append((uniform_targets, chip_rate('atomg_uniform')))
    carve_bw = [rows[f'mem_carveout_{pct}']['work_items'] / (rows[f'mem_carveout_{pct}']['grid'] * rows[f'mem_carveout_{pct}']['cycles_mean']) for pct in (0, 50, 100)]
    hw = dict(sm_count=SM_COUNT, l2_cache_bytes=L2_BYTES, dram_bw_scale=1., l2_bw_scale=1.,
              tensor_throughput_scale=1., clock_mhz=clock, clock_mhz_std=pstdev(measured_clocks),
              boost_mhz=(min(clocks), max(clocks)),
              rates=rates, latency=latency, peak_efficiency=efficiency, overlap=overlap,
              l2_bw=vector[0][1]*clock*1e6, l2_bw_bpc_curve=vector,
              l2_ldgsts_bpc=per_cycle('mem_l2_ldgsts_16m', 'lts__t_bytes.sum') if 'mem_l2_ldgsts_16m' in anchors else vector[0][1],
              dram_stride_curve=sorted(stride_rates.items()), l2_writeback_curve=writeback if len(writeback)>1 else [(0.,0.),(1.,0.),(256*MIB/L2_BYTES,1.)],
              l1_lat=max(25., metric('mem_l1_lat_32k', 'sm__cycles_elapsed.avg')/rows['mem_l1_lat_32k']['metadata']['iters']-latency['int32']) if 'mem_l1_lat_32k' in anchors else 35.,
              dram_bw=[(0., dram), (0.5, bandwidth('mem_rw_256m')), (1., bandwidth('mem_write_256m'))],
              dram_read_bpc=physical_bw('mem_read_256m'), dram_write_bpc=physical_bw('mem_write_256m'),
              stream_bw=stream, residency=residency, random_factor=physical_bw('mem_mshr_random_8') / physical_bw('mem_read_256m'),
              shared_lat=chase_latency('shared_memory'),
              dram_lat=chase_latency('dram'), l2_lat=chase_latency('l2'),
              mshr_curve=contig, mshr_slots=(vector[0][1]/SM_COUNT)*chase_latency('l2')/128.,
              bank_curve=bank_curve, const_curve=[(1, 1/sm_rate('mem_const_uniform')), (32, 1/sm_rate('mem_const_divergent'))],
              texture_cost=(1/sm_rate('mem_tex_1d'), 1/sm_rate('mem_tex_1d_sampled')),
              local_cost=tuple(1/(2*sm_rate('mem_local_spill_' + size)) for size in ('small', 'large')),
              carve_bw=carve_bw, bar=span('sync_bar_aligned'), bar_skew=span('sync_bar_staggered')-span('sync_bar_aligned'),
              membar=(span('sync_membar_block'), span('sync_membar_global')), atomic=atomic,
              stagger_gain=chip_rate('atomg_staggered') / atomic[-2][1],
              red_gain=[(1, chip_rate('redg_hotspot_1')/atomic[0][1]),
                        (uniform_targets, chip_rate('redg_uniform')/atomic[-1][1])],
              shared_atomic=[(targets, chip_rate(f'atoms_hotspot_{targets}') / SM_COUNT) for targets in (1, 32)])
    for op, sector in [('atomg', 'atom'), ('redg', 'red')]:
        curve = []
        for hotspots in (1, 2, 4, 16, 64, 256, 32768):
            name = f'{op}_h{hotspots}_c6'
            if name in anchors:
                curve.append((hotspots, rows[name]['work_items']/metric(name, 'sm__cycles_elapsed.avg')))
        hw[op+'_curve'] = curve or [(targets, rate*(interpolate(hw['red_gain'], targets) if op=='redg' else 1.))
                                     for targets, rate in atomic]
        name = f'{op}_h32768_c1'
        hw[op+'_c1_uniform_rate'] = (rows[name]['work_items'] / (metric(name, 'sm__cycles_elapsed.avg') if name in anchors
                                      else rows[name]['ms_mean']*clock*1000) if name in rows else hw[op+'_curve'][-1][1])
        name = f'{op}_h4_c6'
        hw[op+'_sector_1sec_rate'] = per_cycle(name, f'lts__t_sectors_op_{sector}.sum') if name in anchors else hw[op+'_curve'][0][1]
    hw.update(overrides(hw_overrides))
    return hw
