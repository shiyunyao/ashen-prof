"""Stage 2 AD102 interval model. Timings are grid cycles, not a sum of CTA spans."""

import math
from collections import Counter

from fast_profiler._v9_calibration import KIB, MIB, KNOBS, CARVEOUTS, clip, interpolate, load_hw_v9, overrides
from fast_profiler._v9_schedule import ready_queue_cycles, cta_weights, simulate_128sm_schedule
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
                details['unknown_execs'] += work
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
    else:
        details['unknown_execs'] = sum(counts[unit] for unit in units if unit in unknown)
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
    spaces = dict(global_read=global_ops-gw, global_write=gw, local_read=local-lw, local_write=lw,
                  ldgsts=async_ops, tex=texture, atomg=counts['atomic_global'], redg=counts['red_global'])
    def sampled(space, key, default):
        return memory.get('by_space', {}).get(space, {}).get(key) or memory.get(key) or default

    sectors = {space: sampled('global_read' if space=='tex' else space, 'mean_sectors_per_req', 4) for space in spaces}
    volume = {space: count*sectors[space]*grid for space, count in spaces.items()}
    lines = sum(count*sampled('global_read' if space=='tex' else space, 'mean_lines_per_req', 1)
                for space, count in spaces.items())/max(1., requests)
    l1_key = 'l1_global_read_hit_rates' if memory.get('l1_global_read_hit_rates') else 'l1_hit_rates'
    l1_hit = _sample_curve(memory, l1_key, capacity/resident, KIB)
    stack = max(resources.get(key, 0) for key in ('local_size_bytes', 'local_mem_bytes', 'stack_frame_bytes'))
    local_sm = stack * threads * concurrent/sms
    local_hit = (_sample_curve(memory, 'l1_local_read_hit_rates', capacity/resident, KIB)
                 if local and memory.get('l1_local_read_hit_rates') else min(1., capacity/local_sm) if local_sm else l1_hit)
    read_cta_bytes = 128*memory.get('read_mean_cta_unique_lines', memory.get('mean_cta_unique_lines', 0))
    write_cta_bytes = 128*memory.get('global_write_mean_cta_unique_lines', 0)
    per_cta_read_bytes = 32*(volume['global_read']+volume['tex'])/grid
    if 0 < (read_cta_bytes+write_cta_bytes)*resident <= capacity and per_cta_read_bytes > 0:
        l1_hit = max(l1_hit, clip(1.-read_cta_bytes/max(read_cta_bytes, per_cta_read_bytes)))
    cached = volume['global_read']+volume['tex']+volume['ldgsts']-bypass*grid*sectors['ldgsts']
    read = 32*(cached*(1-l1_hit)+bypass*grid*sectors['ldgsts']+volume['local_read']*(1-local_hit))
    write = 32*(volume['global_write']+volume['local_write'])
    l2_bytes = read+write+32*(volume['atomg']+volume['redg'])

    def footprint(prefix, ctas, fallback):
        mean_lines = memory.get(prefix+'mean_cta_unique_lines', 0)
        sharing = prefix+'cross_cta_sharing_ratio' if prefix else 'cross_cta_line_sharing_ratio'
        ratio = max(1., memory.get(sharing, 1.))
        wave_key = {'': 'wave_cross_cta_sharing_ratio', 'read_': 'wave_read_cross_cta_sharing_ratio',
                    'global_write_': 'wave_write_cross_cta_sharing_ratio'}.get(prefix)
        if ctas == grid and wave_key:
            ratio = max(ratio, memory.get(wave_key, 1.))
        return 128*ctas*mean_lines/ratio if mean_lines else fallback

    local_ws = concurrent*max(stack*threads, 128*memory.get('local_mean_cta_unique_lines', 0)) if local else 0.
    total = footprint('', grid, 32*sum(volume.values()))
    read_volume = sum(volume[key] for key in ('global_read','ldgsts','tex'))
    read_unique = footprint('read_', grid, min(total, 32*read_volume))
    write_unique = footprint('global_write_', grid, min(total, 32*volume['global_write']))
    dirty_ws = write_unique + (local_ws if lw else 0.)
    unique = min(total, read_unique+write_unique+32*(volume['atomg']+volume['redg'])) + local_ws
    wave = min(unique, footprint('wave_', concurrent, total*concurrent/grid) + local_ws)
    if 'wave_read_mean_cta_unique_lines' in memory and not atom:
        wave = min(wave, footprint('wave_read_', concurrent, read_unique*concurrent/grid) +
                   footprint('wave_write_', concurrent, write_unique*concurrent/grid) + local_ws)
    l2_size = hw['l2_cache_bytes']
    resident_wave = interpolate(hw['residency'], wave/l2_size)
    resident_total = interpolate(hw['residency'], unique/l2_size)
    compulsory = (read_unique + (local_ws if local>lw else 0.))*(1. if state=='cold' else 1.-resident_total)
    dram_read = min(read, max(compulsory, read*(1.-resident_wave)))
    dram_write = write*max(interpolate(hw['l2_writeback_curve'], dirty_ws/l2_size), 1.-resident_total)
    dram = dram_read+dram_write
    l2_rate = interpolate(hw['l2_bw_bpc_curve'], write/max(1e-9, l2_bytes))*hw['l2_bw_scale']
    amplification = sectors['global_read']/sampled('global_read', 'mean_expected_sectors_per_req', 4.)
    stride = interpolate(hw['dram_stride_curve'], amplification)
    locality = clip(memory.get('spatial_locality_ratio', 0.))
    amp_frac = clip(amplification-1.)
    random_penalty = amp_frac*(1.-locality)
    factor = stride*(1.-random_penalty) + hw['random_factor']*random_penalty
    dram_cycles = (dram_read/max(1e-6, hw['dram_read_bpc']*factor) +
                   dram_write/max(1e-6, hw['dram_write_bpc']))/hw['dram_bw_scale']
    latency = hw['l2_lat']+(hw['dram_lat']-hw['l2_lat'])*dram_read/max(1e-9, read)
    loads = global_ops-gw + local-lw + texture + counts['atomic_global']
    load_misses = (global_ops-gw+texture)*(1-l1_hit) + (local-lw)*(1-local_hit) + counts['atomic_global']
    avg_sectors = sum(volume.values())/max(1e-9, requests*grid)
    spaces.update(shared=counts['lsu_shared'], const=counts['lsu_const'], atoms=counts['atomic_shared']+counts['red_shared'])
    return dict(pred_l1_sectors=sum(volume[key] for key in ('global_read','global_write','ldgsts','local_read','local_write','tex')),
                pred_l2_bytes=l2_bytes, pred_dram_bytes=dram, pred_l2_read_bytes=read, pred_l2_write_bytes=write,
                pred_dram_read_bytes=dram_read, pred_dram_write_bytes=dram_write,
                pred_l2_hit_rate=clip(1.-dram_read/l2_bytes) if l2_bytes else 0., l1_capacity=capacity, l1_hit_rate=l1_hit,
                working_set_bytes=unique, concurrent_working_set_bytes=wave,
                warp_requests={key: value*grid for key, value in spaces.items()},
                dram_bw=dram_cycles, l2_bw=l2_bytes/l2_rate,
                load_lat=latency, loads=loads, load_misses=load_misses, local_hit=local_hit, async_ops=async_ops,
                atomic_sector_tx={op:volume[op] for op in ('atomg','redg')},
                lines=lines, sectors=avg_sectors, requests=requests)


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


def _atomics(summary, hw, counts, grid, resident, sector_tx):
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
    phase = clip(memory.get('atomic_phase_overlap', 1))
    stagger = phase + (1-phase)*hw['stagger_gain']
    concurrency = min(resident, grid/hw['sm_count'])
    aggregate = word = sector = 0.
    for op, unit in [('atomg','atomic_global'), ('redg','red_global')]:
        curve = hw[op+'_curve']
        targets, uniform = curve[-1]
        uniform = interpolate([(1,hw[op+'_c1_uniform_rate']), (6,uniform)], concurrency)
        rate = interpolate([*curve[:-1], (targets,uniform)], hotspots)
        work = updates[unit]*grid
        aggregate += work/min(uniform, rate*stagger)
        word += work*memory.get('global_atomic_top1_share', 0.)/(curve[0][1]*stagger)
        sector += sector_tx[op]*memory.get('global_atomic_sector_top1_share', 0.)/(hw[op+'_sector_1sec_rate']*stagger)
    shared_rate = interpolate(hw['shared_atomic'], memory.get('shared_atomic_effective_hotspots', 1))
    return (max(aggregate, word, sector),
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
    atomic, atoms = _atomics(summary, hw, counts, grid, slots, traffic['atomic_sector_tx'])
    mlp = summary.get('cfg_analysis', {}).get('bb_load_mlp', {})
    weights = list(zip(summary.get('bb_start_pcs', []), summary.get('dynamic', {}).get('bb_warp_exec', [])))
    if not weights:
        weights = [(start, 1) for start in mlp]
    mlp_per_warp = (sum(count*mlp.get(start, mlp.get(str(start), 1.)) for start, count in weights)
                    /max(1, sum(count for _, count in weights))) or 1.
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
        compute = ready_queue_cycles(max(issue, math_pipe), issued*raw/4, resident/4)
        core = max(compute, lsu, tensor+shared-min(tensor,shared)*mix['tensor_fp16','lsu_shared'], atoms)
        loads, async_ops = traffic['loads'], traffic['async_ops']
        active_schedulers = min(4, resident)
        sched_warps = resident/active_schedulers
        in_flight = min(hw['mshr_slots']/active_schedulers, sched_warps*mlp_per_warp + async_ops/max(1., loads))
        load_work = (loads-traffic['load_misses'])*hw['l1_lat'] + traffic['load_misses']*traffic['load_lat']
        overlap_core = core*(1.-1./max(1., sched_warps))
        latency = max(0., load_work/(active_schedulers*in_flight)-overlap_core)
        sync_bar, sync_membar = bar/size, membar/size
        service.append(max(1., core+latency+sync_bar+sync_membar))
        exposed.append(latency/service[-1])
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
    if unknown:
        total_execs = sum(summary['dynamic_summary']['executed_opcodes'].values())/original if exact and not static else issued
        share = details['unknown_execs']/max(1/original, total_execs)
        result['dse_validity_reasons'].append('unknown opcodes: ' + ', '.join(sorted(unknown)))
        if not static and share >= .05:
            validity = 'unsupported'
        elif validity != 'unsupported':
            validity = 'degraded_unknown_opcode'
        result.update(dse_validity=validity, knob_validity=dict.fromkeys(knob, False))
        if validity == 'unsupported' and not allow_unsupported:
            return result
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
    ideal = max(local_floor, memory)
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
                  'pred_l2_read_bytes', 'pred_l2_write_bytes', 'pred_dram_read_bytes', 'pred_dram_write_bytes',
                  'l1_capacity', 'l1_hit_rate', 'working_set_bytes', 'concurrent_working_set_bytes', 'warp_requests')})
    result.update(status='ok', predicted_cycles=cycles, predicted_ms=cycles/(clock*1000),
                  boost_ms_range=[cycles/(freq*1000) for freq in reversed(config['boost_mhz'])],
                  pred_warp_insts=issued*grid, pred_active_blocks_per_sm=slots, pred_active_warps_per_sm=slots*warps,
                  component_cycles=components, dominant_bottleneck=max(components, key=components.get),
                  confidence='low' if static or unknown or validity == 'unsupported' or limit < regs else
                  'medium' if reasons or validity == 'schedule_sensitive' else 'high')
    return result
