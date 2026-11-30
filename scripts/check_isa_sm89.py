"""Run Phase 1 ISA checks, including the installed CUDA binaries and caches."""

from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_profiler.isa_sm89 import (analyze_sass_section, build_cfg_and_deps, classify_instruction,
                                    classify_opcode, effective_resources, parse_resource_usage, tensor_shape_rate_scale)
from audit_sm89_isa import BINARIES, DUMP


class IsaChecks(unittest.TestCase):
    def test_tensor_shape_rate(self):
        for opcode, scale in {'HMMA.1688.F32': 2., 'HMMA.16816.F32': 1., 'HMMA.16816.F16': 2.,
                              'HMMA.1688.F16': 4., 'HMMA.1688.F32.BF16': 2., 'HMMA.884.F32': 8.,
                              'HMMA.1688.F32.TF32': 1., 'HMMA.1684.F32.TF32': 2., 'IMMA.16832.S8': 1.,
                              'IMMA.16816.S32.S8.S8': 2., 'QMMA.16832.F32.E4M3.E4M3': 1.}.items():
            with self.subTest(opcode=opcode):
                self.assertEqual(tensor_shape_rate_scale(opcode), scale)

    def test_pipes_and_precision(self):
        for opcode, unit, precision in (
            ('DFMA', 'fp64', 'fp64'), ('DADD', 'fp64', 'fp64'), ('DMUL', 'fp64', 'fp64'),
            ('F2F.F64.F32', 'fp64', 'fp64'), ('IMMA.16832.S32.S8.S8', 'tensor_int8', 'int8'),
            ('QMMA.16832.F32.E4M3.E4M3', 'tensor_fp8', 'fp8'), ('HMMA.16816.F32', 'tensor_fp16', 'fp16'),
            ('HMMA.16816.F32.BF16', 'tensor_bf16', 'bf16'), ('HMMA.1688.F32.TF32', 'tensor_tf32', 'tf32'),
            ('IDP.4A.S8.S8', 'dp4a', 'int8'), ('MUFU.EX2', 'sfu', 'fp32')):
            with self.subTest(opcode=opcode):
                spec = classify_opcode(opcode)
                self.assertEqual((spec.pipe, spec.precision, spec.bytes_per_lane, spec.supported), (unit, precision, 0, True))

    def test_memory(self):
        for op, unit, space, width, result, strong in (
            ('ATOMG.E.ADD.STRONG.GPU', 'atomic_global', 'global', 4, True, True),
            ('ATOMS.POPC.INC', 'atomic_shared', 'shared', 4, True, True),
            ('RED.E.ADD.F32.FTZ.RN.STRONG.GPU', 'red_global', 'global', 4, False, True),
            ('LDL.LU', 'lsu_local', 'local', 4, True, False), ('STL.U16', 'lsu_local', 'local', 2, False, False),
            ('LDGSTS.E.BYPASS.LTC128B.128', 'lsu_ldgsts', 'ldgsts', 16, False, False),
            ('LDC.64', 'lsu_const', 'constant', 8, True, False), ('TEX.B', 'lsu_tex', 'texture', 4, True, False),
            ('LDG.E.VOLATILE.S8', 'lsu_global', 'global', 1, True, True),
            ('STG.E.MMIO', 'lsu_global', 'global', 4, False, True)):
            with self.subTest(op=op):
                spec = classify_opcode(op)
                self.assertEqual((spec.pipe, spec.memory_space, spec.bytes_per_lane, spec.has_return_value,
                                  spec.is_strong_memory), (unit, space, width, result, strong))

    def test_sync_and_control(self):
        for opcode in ('BAR.SYNC', 'BAR.ARV', 'DEPBAR.LE', 'MEMBAR.GL', 'WARPSYNC'):
            self.assertTrue(classify_opcode(opcode).is_sync)
        self.assertTrue(classify_opcode('MEMBAR.GL').is_strong_memory)
        for opcode in ('BSSY', 'BSYNC'):
            self.assertTrue(classify_opcode(opcode).is_control)

    def test_lines_and_unknowns(self):
        spec = classify_opcode('NOTREAL.X')
        self.assertEqual((spec.unit, spec.supported), ('unknown', False))
        for guard in ('@P6', '@!P0', '@UP3', '@!UP2'):
            spec = classify_instruction(f' /*00a0*/ {guard} LDL.LU R0, [R1] ; /* 0x1234 */')
            self.assertEqual((spec.pc, spec.predicate, spec.is_predicated, spec.operands), (160, guard, True, 'R0, [R1]'))
        stats = analyze_sass_section('Function : foo\n/*0000*/ @P0 NOTREAL.X R2 ;\n/*0010*/ NOP ;\n /* 0x00000000 */')
        self.assertEqual(stats['unsupported_opcodes'], {'NOTREAL.X': 1})
        self.assertEqual((stats['coverage_ratio'], stats['confidence_penalty']), (.5, .5))

    def test_resources(self):
        parsed = parse_resource_usage('Common:\n CONSTANT[4]:999\n Function foo:\n REG:12 STACK:8 LOCAL:24\n'
                                      ' CONSTANT[1]:6 SHARED:50 CONSTANT[2]:7 SAMPLER:2 SURFACE:3 TEXTURE:5\n'
                                      ' Function bar:\n REG:20')
        self.assertEqual(parsed['foo'], dict(registers=12, stack_frame_bytes=8, local_mem_bytes=24,
                                             constant_bytes_by_bank={1: 6, 2: 7}, constant_bytes_total=13,
                                             static_shared_bytes=50, sampler=2, surface=3, texture=5))
        self.assertEqual(parsed['bar']['constant_bytes_total'], 0)

    def test_real_resources(self):
        sources = [path.read_text() for path in (ROOT / 'fast_profiler').glob('cache_*/*.res')]
        sources.extend(subprocess.check_output([DUMP, '-arch', 'sm_89', '-res-usage', ROOT / path], text=True)
                       for path in BINARIES)
        for text in sources:
            parsed = parse_resource_usage(text)
            self.assertTrue(parsed)
            for name, row in re.findall(r'^ Function (.*):\n([^\n]+)', text, re.M):
                fields = {key: int(value) for key, value in re.findall(r'(\w+(?:\[\d+\])?):(\d+)', row)}
                for field, key in [('REG', 'registers'), ('STACK', 'stack_frame_bytes'), ('LOCAL', 'local_mem_bytes'),
                                   ('SHARED', 'static_shared_bytes'), ('SAMPLER', 'sampler'), ('SURFACE', 'surface'), ('TEXTURE', 'texture')]:
                    self.assertEqual(parsed[name][key], fields.get(field, 0))
                banks = {int(key[9:-1]): value for key, value in fields.items() if key.startswith('CONSTANT[')}
                self.assertEqual(parsed[name]['constant_bytes_by_bank'], banks)
                self.assertEqual(parsed[name]['constant_bytes_total'], sum(banks.values()))

    def test_occupancy(self):
        resources = dict(registers=33, static_shared_bytes=0, threads_per_block=96)
        result = effective_resources(resources)
        self.assertEqual(result['allocated_registers_per_block'], 1280 * 3)
        self.assertEqual(result['active_blocks_per_sm'], 16)
        self.assertEqual(effective_resources(resources, 1, 8192)['active_blocks_per_sm'], 7)
        self.assertEqual(effective_resources(resources, 101377)['active_blocks_per_sm'], 0)
        self.assertEqual(effective_resources(dict(resources, registers=255), threads_per_block=257)['active_blocks_per_sm'], 0)
        self.assertEqual(effective_resources(dict(resources, registers=0), threads_per_block=1)['active_blocks_per_sm'], 24)
        with self.assertRaises(ValueError):
            effective_resources(dict(registers=0, static_shared_bytes=0))

    def test_loops(self):
        loads = build_cfg_and_deps('LDG R0,[R4];\nIMAD R2,R0,R4,R5;\nLDG R3,[R2];\nLDG R6,[R7];')
        self.assertEqual(loads['bb_load_mlp'], {0: 1.5})
        body = '/*0010*/ LDG.E.STRONG.GPU R1, [UR2];\n/*0020*/ ISETP.NE.AND P0, PT, R1, RZ, PT;\n'
        code = '/*0000*/ MOV R2, RZ;\n' + body + '/*0030*/ @!P0 BRA 0x10;\n/*0040*/ EXIT;'
        cfg = build_cfg_and_deps(code)
        self.assertEqual(cfg['spin_loops'], [dict(header=16, latch=16, blocks=[16], is_spin_wait=True)])
        self.assertIn((16, 32, 'R1'), cfg['raw_dependencies'])
        self.assertIn((32, 48, 'P0'), cfg['raw_dependencies'])
        self.assertIn((16, 64, 'fallthrough'), cfg['edges'])
        self.assertIn((64, None, 'exit'), cfg['edges'])
        for modified in (code.replace('STRONG.', ''), code.replace('@!P0 ', ''),
                         code.replace('/*0030*/', '/*0028*/ HMMA.16816.F32 R4, R8, R12, R4;\n/*0030*/')):
            self.assertFalse(build_cfg_and_deps(modified)['spin_loops'])
        symbolic = build_cfg_and_deps('''
.L_entry:
LDG.E.STRONG R1, [R2];
ISETP.NE.AND P0, PT, R1, RZ, PT;
@!P0 BRA .L_entry;
EXIT;
''')
        self.assertTrue(symbolic['spin_loops'])
        marlin = (ROOT / 'fast_profiler/cache_sota_blind/marlin.sass').read_text().split('Function :')[1]
        self.assertTrue(build_cfg_and_deps(marlin.split('\n', 1)[1])['spin_loops'])

    def test_persistent_queue_and_dense_workloads(self):
        sass = subprocess.check_output([DUMP, '-sass', ROOT / 'microbench/v9_ad102_bench'], text=True)
        functions = re.split(r'^\s*Function : ', sass, flags=re.M)
        queue = next(function for function in functions if function.startswith('_Z5benchI5Queue'))
        queue_cfg = build_cfg_and_deps(queue)
        self.assertTrue(queue_cfg['persistent_queue_loops'])
        self.assertTrue(queue_cfg['timing_sensitive_loops'])
        for path in ('cutlass.sass', 'flash_attn2.sass'):
            section = (ROOT / 'fast_profiler/cache_sota_blind' / path).read_text()
            configs = [build_cfg_and_deps(function) for function in re.split(r'^\s*Function : ', section, flags=re.M)[1:]]
            self.assertTrue(configs)
            self.assertFalse(any(cfg['persistent_queue_loops'] or cfg['spin_loops'] for cfg in configs), path)

    def test_calls_and_dependencies(self):
        cfg = build_cfg_and_deps('UMOV UR63, 5;\nMOV R255, UR63;\n@P6 MOV R255, R1;\nSTG [R255], R255;\n'
                                 'CALL 0x60;\nEXIT;\nRET;')
        self.assertIn((0, 96, 'call'), cfg['edges'])
        self.assertIn((0, 80, 'fallthrough'), cfg['edges'])
        self.assertEqual(cfg['raw_dependencies'], [(0, 16, 'UR63'), (16, 48, 'R255'), (32, 48, 'R255')])


if __name__ == '__main__':
    unittest.main()
