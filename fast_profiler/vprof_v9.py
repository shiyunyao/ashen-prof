"""Stage 2 AD102 interval model. Timings are grid cycles, not a sum of CTA spans."""

import math
from collections import Counter

from fast_profiler._v9_calibration import KIB, MIB, KNOBS, CARVEOUTS, clip, interpolate, load_hw_v9, overrides
from fast_profiler._v9_schedule import critical_service, cta_weights, simulate_128sm_schedule
from fast_profiler.isa_sm89 import GROUPS, classify_opcode, effective_resources, tensor_shape_rate_scale


def _account(summary, original, warps, static):
    dynamic = summary.get('dynamic_summary', {})
    factor = warps if static else 1/original
    units = (summary.get('static', {}).get('unit_counts', {}) if static else dynamic.get('unit_dynamic_counts', {}))
    issued = factor * (sum(units.values()) if static else dynamic.get('total_warp_insts', sum(units.values())))
    ops = summary.get('static_opcodes') if static else dynamic.get('executed_opcodes')
    counts = Counter({unit: value*factor for unit, value in units.items()})
    uf = counts['uniform']
    details = Counter()
    unknown = dict(summary.get('static', {}).get('unsupported_opcodes', {}))
    unknown.update(summary.get('unsupported_opcodes', {}))
    unknown.update({unit: units[unit] for unit in units if unit not in GROUPS and unit not in ('tensor_tf32', 'tensor_bf16')})
    if ops is not None:
        counts.clear()
        for opcode, executions in ops.items():
            spec = classify_opcode(opcode)
            work = executions*factor
            counts[spec.unit] += work / tensor_shape_rate_scale(opcode) if spec.unit.startswith('tensor_') else work
            if not spec.supported:
                unknown.setdefault(opcode, executions)
            if spec.unit in ('lsu_local', 'lsu_global') and spec.base.startswith('ST'):
                details[spec.unit + '_writes'] += work
            if spec.unit == 'lsu_ldgsts' and 'BYPASS' in opcode:
                details['async_bypass'] += work
            if spec.unit == 'sync_membar' and not set(opcode.split('.')).intersection({'CTA', 'BLOCK'}):
                details['global_fence'] += work
            if spec.unit == 'int32' and spec.base in ('IMAD', 'IMUL', 'XMAD'):
                details['int_mul'] += work
            if spec.base == 'TEX':
                details['sampled_tex'] += work
            if spec.base == 'WARPSYNC':
                details['warp_bar'] += work
    return counts, issued, uf, details, ops is not None, unknown


def _sample_curve(memory, key, capacity, scale):
    curve = sorted((int(name[:-1])*scale, value) for name, value in memory.get(key, {}).items())
    return clip(interpolate(curve, capacity)) if curve else 0.


def _traffic(summary, hw, counts, details, exact, grid, threads, resident, capacity, state, clock):
    memory = summary.get('memory_summary', {})
    resources = summary.get('resources', {})
    sms = min(grid, hw['sm_count'])
    concurrent = min(grid, resident*sms)
    local = counts['lsu_local']
    global_ops = counts['lsu_global']
    async_ops = counts['lsu_ldgsts']
    atom = counts['atomic_global'] + counts['red_global']
    texture = counts['lsu_tex']
    requests = global_ops + local + async_ops + atom + texture
    read_samples = memory.get('read_samples', 0)
    write_samples = memory.get('write_samples', 0)
    ordinary_writes = max(0, write_samples-memory.get('atomg_samples', 0)-memory.get('redg_samples', 0))
    sampled_writes = ordinary_writes/max(1, ordinary_writes+read_samples)
    gw = details['lsu_global_writes'] if exact else global_ops*sampled_writes
    lw = details['lsu_local_writes'] if exact else local*sampled_writes
    bypass = details['async_bypass'] if exact else async_ops
    lines = max(1., memory.get('mean_lines_per_req', 0))
    sectors = memory.get('mean_sectors_per_req') or 4
    width = 32*sectors
    l1_hit = _sample_curve(memory, 'l1_hit_rates', capacity, KIB)
    stack = max(resources.get(key, 0) for key in ('local_size_bytes', 'local_mem_bytes', 'stack_frame_bytes'))
    local_sm = stack * threads * concurrent/sms
    local_hit = min(1., capacity/local_sm) if local_sm else l1_hit
    l1_reads = global_ops-gw + async_ops-bypass + texture
    cta_unique = 128 * memory.get('mean_cta_unique_lines', 0)
    if 0 < cta_unique * resident <= capacity and l1_reads:
        l1_hit = max(l1_hit, 1 - cta_unique/max(cta_unique, l1_reads*width))
    l2_requests = gw + atom + bypass + l1_reads*(1-l1_hit) + local*(1-local_hit)
    l2_bytes = grid*l2_requests*width
    sampled = memory.get('sampled_ctas', 0)
    shared_ratio = max(1., memory.get('cross_cta_line_sharing_ratio', 0))
    mean_lines = max(memory.get('mean_cta_unique_lines', 0), memory.get('global_unique_lines', 0)/max(1, sampled))
    per_cta = 128*mean_lines/shared_ratio if mean_lines else requests*width
    unique = per_cta*grid
    wave_per_cta = per_cta
    wave_sample = memory.get('wave_unique_lines', 0) > 0
    if wave_sample:
        wave_per_cta = 128 * memory['wave_mean_cta_unique_lines'] / max(1., memory['wave_cross_cta_sharing_ratio'])
    wave = min(unique, concurrent*(wave_per_cta + stack*threads))
    l2_size = hw['l2_cache_bytes']
    reuse = _sample_curve(memory, 'wave_l2_hit_rates' if wave_sample and memory.get('wave_l2_hit_rates')
                          else 'l2_hit_rates', l2_size, MIB)
    resident_wave = interpolate(hw['residency'], wave/l2_size)
    resident_total = interpolate(hw['residency'], unique/l2_size)
    hit = resident_wave
    floor = unique if state == 'cold' else unique*(1-resident_total)
    dram = min(l2_bytes, max(floor, l2_bytes*(1-hit)))
    frac = dram/l2_bytes if l2_bytes else 0.
    write_fraction = (gw+lw*(1-local_hit)+atom)/l2_requests if l2_requests else 0.
    amplification = sectors / max(1., memory.get('mean_expected_sectors_per_req') or 4.)
    scatter = clip((amplification-1)/7) * (1-clip(memory.get('spatial_locality_ratio', 0)))
    dram_rate = (interpolate(hw['dram_bw'], write_fraction)*hw['dram_bw_scale'] / (clock*1e6)
                 * (1-scatter*(1-hw['random_factor'])))
    latency = hw['l2_lat']*(1-frac) + hw['dram_lat']*frac
    loads = global_ops-gw + local-lw + texture + counts['atomic_global']
    load_misses = (global_ops-gw+texture)*(1-l1_hit) + (local-lw)*(1-local_hit) + counts['atomic_global']
    spaces = dict(global_read=global_ops-gw, global_write=gw, local_read=local-lw, local_write=lw,
                  ldgsts=async_ops, shared=counts['lsu_shared'], const=counts['lsu_const'], tex=texture,
                  atomg=counts['atomic_global'], redg=counts['red_global'], atoms=counts['atomic_shared']+counts['red_shared'])
    return dict(pred_l1_sectors=requests*sectors*grid, pred_l2_bytes=l2_bytes, pred_dram_bytes=dram,
                pred_l2_hit_rate=1-frac if l2_bytes else 0., l1_capacity=capacity, l1_hit_rate=l1_hit,
                working_set_bytes=unique, concurrent_working_set_bytes=wave,
                warp_requests={key: value*grid for key, value in spaces.items()},
                dram_bw=dram/dram_rate, l2_bw=l2_bytes*clock*1e6/(hw['l2_bw']*hw['l2_bw_scale']),
                load_lat=latency, loads=loads, load_misses=load_misses, local_hit=local_hit, async_ops=async_ops,
                width=width, lines=lines, sectors=sectors, requests=requests, misses=l2_requests)


def _raw_interval(summary, hw, counts):
    """Longest forward RAW chain in a block, in cycles per instruction on that path's block."""
    cfg = summary.get('cfg_analysis', {})
    edges = cfg.get('raw_dependencies', ())
    types = summary.get('pc_units', {})
    latency = hw['latency']
    scalar_work = sum(counts[unit] for unit in latency)
    mean = sum(counts[unit]*cost for unit, cost in latency.items())/max(1, scalar_work)
    depth = {}
    for source, dest, _ in edges:
        unit = types.get(source, types.get(str(source)))
        cost = latency.get(unit, mean if unit is None else 1.)
        depth[dest] = max(depth.get(dest, 0.), depth.get(source, 0.) + cost)
    blocks = sorted(cfg.get('blocks', {}).values(), key=lambda block: block[0])
    executions = summary.get('dynamic', {}).get('bb_warp_exec', [])
    starts = summary.get('bb_start_pcs')
    if starts is None and executions:
        candidate = [block[0] for block in blocks]
        issued = summary.get('dynamic_summary', {}).get('total_warp_insts')
        if sum(len(block)*count for block, count in zip(blocks, executions)) == issued:
            starts = candidate[:len(executions)]
    weights = dict(zip(starts or [], executions))
    weighted = [(block, weights.get(block[0], 0) if weights else 1) for block in blocks]
    return (sum(count * max(depth.get(pc, 0.) for pc in block) for block, count in weighted) /
            max(1, sum(count*len(block) for block, count in weighted)))


def _atomics(summary, hw, counts, grid):
    memory = summary.get('memory_summary', {})
    lanes = summary.get('dynamic_summary', {}).get('active_lane_efficiency')
    active = 32 * (clip(lanes) if lanes is not None else 1.)
    updates = Counter({unit: counts[unit]*active for unit in ('atomic_shared', 'red_shared', 'atomic_global', 'red_global')})
    dyn = summary.get('dynamic_summary', {})
    if dyn.get('opcode_lanes'):
        updates.clear()
        original = math.prod(summary['launch']['grid_dim'])
        for op, value in dyn['opcode_lanes'].items():
            updates[classify_opcode(op).unit] += value/original
    hotspots = max(1., memory.get('global_atomic_effective_hotspots', 1))
    rate = interpolate(hw['atomic'], hotspots)
    phase = clip(memory.get('atomic_phase_overlap', 1))
    rate = min(hw['atomic'][-1][1], rate*(phase + (1-phase)*hw['stagger_gain']))
    red_rate = rate * interpolate(hw['red_gain'], hotspots)
    shared_rate = interpolate(hw['shared_atomic'], memory.get('shared_atomic_effective_hotspots', 1))
    return ((updates['atomic_global']/rate + updates['red_global']/red_rate)*grid,
            (updates['atomic_shared']+updates['red_shared'])/shared_rate)


def _services(summary, hw, counts, issued, uniform, traffic, details, exact, slots, warps, grid):
    memory = summary.get('memory_summary', {})
    raw = _raw_interval(summary, hw, counts)
    bank = interpolate(hw['bank_curve'], memory.get('mean_bank_conflict_wavefronts', 1))
    shared = counts['lsu_shared']*bank
    const = counts['lsu_const']*interpolate(hw['const_curve'], memory.get('const_mean_unique_addrs_per_warp', 1))
    sampled = details['sampled_tex'] if exact else counts['lsu_tex']/2
    texture = (counts['lsu_tex']-sampled)*hw['texture_cost'][0]+sampled*hw['texture_cost'][1]
    local_hit = traffic['local_hit']
    local = counts['lsu_local']*(local_hit*hw['local_cost'][0]+(1-local_hit)*hw['local_cost'][1])
    wavefronts = max(1., traffic['sectors']/4, traffic['lines'])
    lsu = wavefronts*(traffic['requests']-counts['lsu_local']-counts['lsu_tex']) + shared+local+const+texture
    skew = max(1., summary.get('within_cta_warp_work_skew') or 1.)
    bar = (counts['sync_bar']-details['warp_bar'])/warps * (hw['bar']+hw['bar_skew']*(1-1/skew)) if warps > 1 else 0.
    global_fence = details['global_fence'] if exact else counts['sync_membar']
    membar = ((counts['sync_membar']-global_fence)*hw['membar'][0]+global_fence*hw['membar'][1])/warps
    atomic, atoms = _atomics(summary, hw, counts, grid)
    service, exposed = [0.], [0.]
    mix = hw['overlap']
    issue = max((issued-uniform)/4, counts['uniform']/hw['rates']['uniform'])
    for size in range(1, slots+1):
        resident = warps*size
        pipes = {unit: count / (rate * (hw['tensor_throughput_scale'] if unit.startswith('tensor') else 1))
                 for unit, rate in hw['rates'].items()
                 if (count := counts[unit])}
        tensor = sum(value for unit, value in pipes.items() if unit.startswith('tensor'))
        fp32, fp64, sfu = (pipes.get(unit, 0.) for unit in ('fp32', 'fp64', 'sfu'))
        if exact and counts['int32']:
            int_mul = (details['int_mul'] + counts['dp4a']) / hw['rates']['int32']
            int_alu = max(0., counts['int32'] - details['int_mul']) / hw['rates']['int32']
            integer = max(int_mul, int_alu)
        else:
            integer = pipes.get('int32', 0.) + pipes.get('dp4a', 0.)
        scalar = fp64+fp32+sfu - min(fp32,sfu)*mix['fp32','sfu']
        tensor_gain = (fp32*mix['tensor_fp16','fp32']+sfu*mix['tensor_fp16','sfu'])/max(1., scalar)
        math_pipe = scalar+tensor - min(scalar,tensor)*clip(tensor_gain)
        int_gain = (fp32*mix['fp32','int32']+tensor*mix['tensor_fp16','int32'])/max(1., math_pipe)
        math_pipe += integer - min(integer,math_pipe)*clip(int_gain)
        compute = max(issue, math_pipe, critical_service(issued*raw/warps, warps, size), pipes.get('uniform', 0.))
        core = max(compute, lsu, tensor+shared-min(tensor,shared)*mix['tensor_fp16','lsu_shared'], atoms)
        loads, async_ops = traffic['loads'], traffic['async_ops']
        sched_warps = max(1., resident/4)
        between = compute/max(1., loads+async_ops)
        independent = min(hw['mshr_slots'], sched_warps*(1+between/traffic['load_lat']) + async_ops/max(1., loads))
        fraction = 1/max(1., independent)
        active_schedulers = min(4, warps)
        misses_per_scheduler = traffic['load_misses'] / active_schedulers
        concurrency = min(hw['mshr_slots']/active_schedulers, sched_warps)
        scoreboard = max(0., misses_per_scheduler*traffic['load_lat']/concurrency - between*loads)
        slots_used = min(hw['mshr_slots'], resident*(1+async_ops/max(1., loads)))
        outstanding = traffic['pred_dram_bytes']/grid/traffic['width']*hw['dram_lat']/slots_used
        latency = max(scoreboard, outstanding-core, 0.)
        sync_bar, sync_membar = bar/size, membar/size
        service.append(max(1., core+latency+sync_bar+sync_membar))
        exposed.append(fraction)
    components = dict(compute=compute, issue=issue, tensor=tensor, fp64=fp64, sfu=sfu, lsu=lsu, lsu_shared=shared,
                      latency_exposed=latency, sync_bar=sync_bar, sync_membar=sync_membar, atomic_shared=atoms)
    return service, exposed, components, atomic


def predict_kernel(summary, hw, *, l2_state=None, clock_mhz=None, dse_overrides=None, allow_unsupported=False):
    """Predict one enriched v1 kernel. Per-call knobs take precedence over loader defaults."""
    config = dict(hw)
    config.update(overrides({key: value for key, value in [('clock_mhz', clock_mhz), ('l2_state', l2_state)] if value is not None}))
    config.update(overrides(dse_overrides))
    state, clock = config.get('l2_state', 'warm'), config['clock_mhz']
    mode = summary.get('mode', 'dynamic')
    static = mode == 'static_fallback'
    validity = summary.get('dse_validity', 'reusable')
    knob = dict(summary.get('knob_validity', {}))
    aliases = dict(dram_bw_scale='dram_bw', l2_bw_scale='dram_bw', carveout_shared_bytes='carveout',
                   max_regs_per_thread='registers', tensor_throughput_scale='tensor_rate', dynamic_shared_bytes='carveout',
                   grid_ctas='sm_count', grid_ctas_override='sm_count', l2_state='l2_cache_bytes')
    for key in KNOBS:
        knob.setdefault(key, knob.get(aliases.get(key, key), validity == 'reusable'))
    result = dict(status='unsupported', predicted_cycles=None, predicted_ms=None, clock_mhz=clock, l2_state=state,
                  boost_ms_range=None, dse_validity=validity, dse_validity_reasons=list(summary.get('dse_validity_reasons', [])),
                  knob_validity=knob, mode=mode, is_static_fallback=static, confidence='low',
                  unknown_dynamic_fields=list(summary.get('unknown_dynamic_fields', [])),
                  unsupported_opcodes={**summary.get('static', {}).get('unsupported_opcodes', {}), **summary.get('unsupported_opcodes', {})})
    if validity == 'unsupported' and not allow_unsupported:
        return result
    launch = summary['launch']
    original, threads = (math.prod(launch[key]) for key in ('grid_dim', 'block_dim'))
    grid, warps = config.get('grid_ctas', original), math.ceil(threads/32)
    counts, issued, uniform, details, exact, unknown = _account(summary, original, warps, static)
    result['unsupported_opcodes'] = unknown
    resources = summary.get('resources', {})
    regs = resources.get('num_regs', resources.get('registers', 0))
    limit = config.get('max_regs_per_thread', regs)
    carve = config.get('carveout_shared_bytes')
    shared = config.get('dynamic_shared_bytes', launch.get('dynamic_shared_bytes', 0))
    parsed = dict(registers=min(regs, limit), static_shared_bytes=resources.get('static_shared_bytes', 0))
    required = parsed['static_shared_bytes'] + shared
    effective_carve = None
    if carve is not None:
        effective_carve = next((size for size in CARVEOUTS if size >= max(16*KIB, carve, required+1024)), CARVEOUTS[-1])
    occ = effective_resources(parsed, shared, effective_carve, threads_per_block=threads)
    slots = occ['active_blocks_per_sm']
    if not slots:
        result.update(dse_validity='unsupported', knob_validity=dict.fromkeys(knob, False))
        result['dse_validity_reasons'].append('launch exceeds AD102 residency limits')
        return result
    sms = min(grid, config['sm_count'])
    resident = min(slots, math.ceil(grid/sms))
    reservation = resident*occ['allocated_shared_bytes_per_block'] if carve is None else max(16*KIB, carve, required)
    capacity = max(16*KIB, 128*KIB-reservation)
    traffic = _traffic(summary, config, counts, details, exact, grid, threads, resident, capacity, state, clock)
    service, exposed, components, atomic = _services(summary, config, counts, issued, uniform, traffic, details, exact, resident, warps, grid)
    bins = summary.get('dynamic', {}).get('cta_work_insts', [])
    weights = cta_weights(bins, original, grid)
    memory = max(traffic['l2_bw'], traffic['dram_bw'])
    cycles = simulate_128sm_schedule(weights, grid, sms, resident, service, exposed, memory/grid, atomic/grid)
    local_floor = service[-1]*grid/sms
    ideal = max(local_floor, memory)+min(local_floor, memory)*exposed[-1]
    components = {key: value*grid/sms for key, value in components.items()}
    components.update(atomic_global=atomic, l2_bw=traffic['l2_bw'], dram_bw=traffic['dram_bw'],
                      tail_wave_loss=max(0., cycles-max(atomic, ideal)))
    reasons = result['unknown_dynamic_fields']
    if not exact:
        reasons.extend(['predicated_off_by_unit', 'opcode_scope_and_direction'])
    if limit < regs:
        reasons.append('register_cap_recompilation_spills')
        result['knob_validity']['max_regs_per_thread'] = False
    result.update({key: traffic[key] for key in ('pred_l1_sectors', 'pred_l2_bytes', 'pred_dram_bytes', 'pred_l2_hit_rate',
                  'l1_capacity', 'l1_hit_rate', 'working_set_bytes', 'concurrent_working_set_bytes', 'warp_requests')})
    result.update(status='ok', predicted_cycles=cycles, predicted_ms=cycles/(clock*1000),
                  boost_ms_range=[cycles/(freq*1000) for freq in reversed(config['boost_mhz'])],
                  pred_warp_insts=issued*grid, pred_active_blocks_per_sm=slots, pred_active_warps_per_sm=slots*warps,
                  component_cycles=components, dominant_bottleneck=max(components, key=components.get),
                  confidence='low' if static or unknown or validity == 'unsupported' or limit < regs else
                  'medium' if reasons or validity == 'schedule_sensitive' else 'high')
    return result
