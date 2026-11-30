"""Stage 1 NVBit dynamic summary runner and static fallback."""

import json
import os
import subprocess
from collections import Counter
import math
from pathlib import Path

from fast_profiler import isa_sm89


ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'nvbit_summary/build/nvbit_summary.so'
UNKNOWN_DYNAMIC_FIELDS = [
    'loop_trip_counts', 'active_lane_masks', 'memory_address_locality',
    'shared_bank_conflicts', 'atomic_hotspot_contention', 'cta_work_distribution',
]


def _analyze_function(function):
    sass = function.get('sass', [])
    if isinstance(sass, list):
        sass = '\n'.join(sass)
    specs = [spec for line in sass.splitlines()
             if (spec := isa_sm89.classify_instruction(line)) is not None]
    static = isa_sm89.analyze_sass_section(sass)
    cfg = isa_sm89.build_cfg_and_deps(sass)
    return specs, static, cfg


def _loop_reasons(cfg):
    return [reason for key, reason in [('persistent_queue_loops', 'persistent queue loop in CFG'),
                                        ('spin_loops', 'cross-CTA spin-lock / polling loop in CFG')] if cfg.get(key)]


def _enrich(document):
    functions = document.setdefault('functions', {})
    analyzed = {}
    for key, function in functions.items():
        specs, static, cfg = _analyze_function(function)
        function['static_analysis'] = static
        function['cfg'] = cfg
        analyzed[str(key)] = (specs, static, cfg)

    for kernel in document.get('kernels', []):
        key = str(kernel.get('func_id', kernel.get('function_id', '')))
        specs, static, cfg = analyzed.get(key, ([], {}, {}))
        dynamic = kernel.setdefault('dynamic', {})
        bb_counts = dynamic.get('bb_warp_exec', [])
        active = dynamic.get('bb_active_lanes', [])
        function = functions.get(key, {})
        bb_sizes = function.get('bb_sizes', [])
        dynamic_warp = 0
        dynamic_lanes = 0
        units = Counter()
        work_by_pc = Counter()
        offsets = {spec.pc: index for index, spec in enumerate(specs)}
        starts = function.get('bb_start_pcs')
        instruction_index = 0
        for block_id, size in enumerate(bb_sizes):
            if starts is not None:
                instruction_index = offsets[starts[block_id]] if size else 0
            block_specs = specs[instruction_index:instruction_index + size]
            instruction_index += size
            count = bb_counts[block_id] if block_id < len(bb_counts) else 0
            lane_count = active[block_id] if block_id < len(active) else 0
            dynamic_warp += size * count
            dynamic_lanes += size * lane_count
            for spec in block_specs:
                units[spec.unit] += count
                work_by_pc[spec.pc] += count
        if not bb_sizes:
            dynamic_warp = sum(bb_counts)
            dynamic_lanes = sum(active)
        pred_warp = sum(dynamic.get('pred_on_warps', []))
        pred_units = Counter()
        executed_opcodes, opcode_lanes = Counter(), Counter()
        pred_values = iter(dynamic.get('pred_on_warps', []))
        lane_values = iter(dynamic.get('pred_on_lanes', []))
        lanes_by_pc = {}
        for block_id, size in enumerate(bb_sizes):
            start = offsets[starts[block_id]] if starts is not None and size else sum(bb_sizes[:block_id])
            for spec in specs[start:start + size]:
                lanes_by_pc[spec.pc] = active[block_id] if block_id < len(active) else 0
        for spec in specs:
            executed = work_by_pc[spec.pc]
            lanes = lanes_by_pc.get(spec.pc, 0)
            if spec.is_predicated:
                executed = next(pred_values, 0)
                lanes = next(lane_values, 0)
                pred_units[spec.unit] += executed
            executed_opcodes[spec.opcode] += executed
            opcode_lanes[spec.opcode] += lanes
        launch = kernel.get('launch', kernel)
        block = launch.get('block_dim', [1, 1, 1])
        threads = int(block[0]) * int(block[1]) * int(block[2])
        resources = kernel.get('resources', {})
        if 'num_regs' in resources:
            effective = isa_sm89.effective_resources(
                {'registers': resources['num_regs'],
                 'static_shared_bytes': resources.get('static_shared_bytes', 0)},
                launch.get('dynamic_shared_bytes', 0), threads_per_block=threads)
        else:
            effective = None
        reasons = _loop_reasons(cfg)
        if dynamic_warp and any(
            20 * sum(work_by_pc[pc] for block in loop['blocks'] for pc in cfg['blocks'][block]) >= dynamic_warp
            for loop in cfg.get('timing_sensitive_loops', [])
        ):
            reasons.append('timing-sensitive loop accounts for >=5% of executed instructions')
        unsupported = bool(reasons)
        memory = dynamic.get('memory_summary', {})
        sharing = memory.get('cross_cta_line_sharing_ratio', 0.0) or 0.0
        if 0 < memory.get('global_atomic_effective_hotspots', 0) < 64:
            reasons.append('global atomic hotspot')
        if sharing >= 2:
            reasons.append('strong cross-CTA line contention')
        validity = 'unsupported' if unsupported else 'schedule_sensitive' if reasons else 'reusable'
        cta_work = dynamic.get('cta_work_insts', [])
        cta_total = sum(cta_work)
        cta_mean = cta_total / len(cta_work) if cta_work else 0.0
        cta_variance = sum((value - cta_mean) ** 2 for value in cta_work) / len(cta_work) if cta_work else 0.0
        cta_stats = {
            'bins': len(cta_work),
            'min': min(cta_work) if cta_work else None,
            'mean': cta_mean if cta_work else None,
            'max': max(cta_work) if cta_work else None,
            'cv': math.sqrt(cta_variance) / cta_mean if cta_mean else None,
            'center_of_mass': (sum((index + 0.5) * value for index, value in enumerate(cta_work)) /
                               (len(cta_work) * cta_total)) if cta_total else None,
        }
        warp_work = [value for value in dynamic.get('warp_work_in_cta', []) if value > 0]
        warp_mean = sum(warp_work) / len(warp_work) if warp_work else 0.0
        warp_skew = max(warp_work) / warp_mean if warp_mean else None
        kernel.update({
            'static': static,
            'dynamic_summary': {
                'total_warp_insts': dynamic_warp,
                'pred_on_warp_insts': pred_warp,
                'pred_on_lane_insts': sum(dynamic.get('pred_on_lanes', [])),
                'active_lane_efficiency': dynamic_lanes / (dynamic_warp * 32)
                if dynamic_warp else None,
                'unit_dynamic_counts': dict(units),
                'predicated_unit_counts': dict(pred_units),
                'executed_opcodes': dict(executed_opcodes),
                'opcode_lanes': dict(opcode_lanes),
                'dynamic_data_available': bool(bb_sizes and bb_counts),
            },
            'cfg_analysis': cfg,
            'bb_start_pcs': starts if starts is not None else [
                specs[sum(bb_sizes[:index])].pc if size else None for index, size in enumerate(bb_sizes)],
            'pc_units': {spec.pc: spec.unit for spec in specs},
            'cta_work_stats': cta_stats,
            'within_cta_warp_work_skew': warp_skew,
            'memory_summary': memory,
            'effective_resources': effective,
            'dse_validity': validity,
            'dse_validity_reasons': reasons,
            'knob_validity': {name: not unsupported and (not reasons or name == 'tensor_rate' and
                              not any('tensor' in unit and count for unit, count in units.items())) for name in
                              ('sm_count', 'l2_cache_bytes', 'dram_bw', 'carveout',
                               'registers', 'tensor_rate', 'clock_mhz')},
        })
    document['schema_version'] = 'v1'
    return document


def run_stage1(cmd, out_json, profile_from_start=False, max_mem_packets=65536, env=None, mem_sample_stride=1):
    """Run a command under NVBit, then enrich its bounded JSON summary."""
    output = Path(out_json).resolve()
    if not TOOL.is_file():
        raise FileNotFoundError(f'NVBit tool is not built: {TOOL}')
    output.parent.mkdir(parents=True, exist_ok=True)
    child_env = os.environ.copy()
    if env:
        child_env.update({str(key): str(value) for key, value in env.items()})
    child_env.update({
        'CUDA_INJECTION64_PATH': str(TOOL),
        'V9_SUMMARY_OUT': str(output),
        'V9_PROFILE_FROM_START': '1' if profile_from_start else '0',
        'V9_MAX_MEM_PACKETS': str(max_mem_packets),
        'V9_MEM_SAMPLE_STRIDE': str(max(1, int(mem_sample_stride))),
    })
    child_env['PATH'] = '/usr/local/cuda/bin:' + child_env.get('PATH', '')
    child_env['NVDISASM'] = '/usr/local/cuda/bin/nvdisasm'
    child_env['NOBANNER'] = '1'
    output.unlink(missing_ok=True)
    subprocess.run(cmd, env=child_env, check=True)
    if not output.is_file():
        raise RuntimeError(f'NVBit summary was not written: {output}')
    document = _enrich(json.loads(output.read_text()))
    output.write_text(json.dumps(document, indent=2, allow_nan=False) + '\n')
    return document


def summarize_static_fallback(sass_text, resources, grid_dim, block_dim,
                              dynamic_shared_bytes=0):
    """Build an explicitly low-confidence static-only summary."""
    static = isa_sm89.analyze_sass_section(sass_text)
    cfg = isa_sm89.build_cfg_and_deps(sass_text)
    parsed_resources = dict(resources)
    parsed_resources.setdefault('static_shared_bytes', 0)
    parsed_resources.setdefault('registers', 0)
    specs = [spec for line in isa_sm89._lines(sass_text)
             if (spec := isa_sm89.classify_instruction(line)) is not None]
    effective = isa_sm89.effective_resources(
        parsed_resources, dynamic_shared_bytes,
        threads_per_block=int(block_dim[0]) * int(block_dim[1]) * int(block_dim[2]))
    return {
        'schema_version': 'v1', 'mode': 'static_fallback',
        'launch': {'grid_dim': list(grid_dim), 'block_dim': list(block_dim),
                   'dynamic_shared_bytes': dynamic_shared_bytes},
        'static': static, 'cfg_analysis': cfg, 'effective_resources': effective,
        'resources': parsed_resources, 'static_opcodes': dict(Counter(spec.opcode for spec in specs)),
        'pc_units': {spec.pc if spec.pc is not None else index * 16: spec.unit for index, spec in enumerate(specs)},
        'unknown_dynamic_fields': list(UNKNOWN_DYNAMIC_FIELDS), 'confidence': 'low',
        'dse_validity': 'unsupported' if _loop_reasons(cfg) else 'reusable',
        'dse_validity_reasons': _loop_reasons(cfg),
    }
