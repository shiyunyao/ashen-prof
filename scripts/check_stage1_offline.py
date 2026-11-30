"""Stage 1 regression checks: disassembly only, no CUDA launches."""

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_profiler import isa_sm89
from fast_profiler.stage1_summary import _enrich, summarize_static_fallback


def enrich(sass, counts, name='anonymous', memory=None):
    blocks = isa_sm89.build_cfg_and_deps(sass)['blocks']
    starts = list(reversed(blocks))
    function = {'sass': sass, 'bb_start_pcs': starts, 'bb_sizes': [len(blocks[pc]) for pc in starts]}
    dynamic = {'bb_warp_exec': [counts.get(pc, 0) for pc in starts],
               'cta_work_insts': [1, 3], 'warp_work_in_cta': [2, 6, 0], 'memory_summary': memory or {}}
    return _enrich({'functions': {'0': function}, 'kernels': [{'name': name, 'func_id': '0',
                                                               'dynamic': dynamic}]})['kernels'][0]


class Stage1(unittest.TestCase):
    def test_queue(self):
        dump = subprocess.check_output(['/usr/local/cuda/bin/cuobjdump', '-sass',
                                        ROOT / 'microbench/v9_ad102_bench'], text=True)
        sections = re.split(r'^\s*Function : ', dump, flags=re.M)
        queue = next(section.split('\n', 1)[1] for section in sections if section.startswith('_Z5benchI5Queue'))
        result = enrich(queue, {0: 1})
        self.assertTrue(result['cfg_analysis']['persistent_queue_loops'])
        self.assertEqual(result['dse_validity'], 'unsupported')
        self.assertFalse(any(result['knob_validity'].values()))
        for section in sections:
            if section.startswith('_Z5benchI6Atomic'):
                self.assertFalse(isa_sm89.build_cfg_and_deps(section)['timing_sensitive_loops'])

    def test_marlin(self):
        section = (ROOT / 'fast_profiler/cache_sota_blind/marlin.sass').read_text().split('Function :')[1]
        result = enrich(section, {0: 100000, isa_sm89.build_cfg_and_deps(section)['spin_loops'][0]['header']: 1})
        self.assertEqual(result['dse_validity'], 'unsupported')

    def test_threshold(self):
        sass = '/*0000*/ NOP;\n/*0010*/ LDG.E.STRONG R1,[R2];\n/*0020*/ ISETP.NE.AND P0, PT, R1, RZ, PT;\n/*0030*/ @P0 BRA 0x10;\n/*0040*/ EXIT;'
        self.assertEqual(enrich(sass, {0: 57, 16: 1})['dse_validity'], 'unsupported')
        for count in (57, 58):
            reasons = enrich(sass, {0: count, 16: 1})['dse_validity_reasons']
            self.assertEqual(any('>=5%' in reason for reason in reasons), count == 57)
        for opcode in ('ATOMG.E.CAS', 'ATOMG.E.EXCH'):
            spin = sass.replace('LDG.E.STRONG R1,[R2]', opcode + ' R1,[R2],R3').replace(
                '/*0030*/', '/*0028*/ NANOSLEEP 64;\n/*0030*/')
            for result in (enrich(spin, {0: 10000}), summarize_static_fallback(spin, {}, [1]*3, [32,1,1])):
                self.assertTrue(result['cfg_analysis']['spin_loops'])
                self.assertEqual(result['dse_validity'], 'unsupported')
                self.assertIn('cross-CTA spin-lock / polling loop in CFG', result['dse_validity_reasons'])

    def test_work_and_memory(self):
        memory = {'global_atomic_effective_hotspots': 4, 'cross_cta_line_sharing_ratio': 1}
        result = enrich('/*0000*/ EXIT;', {0: 1}, memory=memory)
        stats = result['cta_work_stats']
        self.assertEqual((stats['bins'], stats['min'], stats['mean'], stats['max'], stats['cv'],
                          stats['center_of_mass']), (2, 1, 2, 3, .5, .625))
        self.assertEqual(result['within_cta_warp_work_skew'], 1.5)
        self.assertEqual(result['memory_summary'], memory)
        self.assertEqual(result['dse_validity'], 'schedule_sensitive')

    def test_static_fallback(self):
        result = summarize_static_fallback('/*0000*/ EXIT;', {'registers': 16}, (2, 3, 4), (32, 2, 1), 512)
        self.assertEqual(result['confidence'], 'low')
        self.assertIn('memory_address_locality', result['unknown_dynamic_fields'])
        self.assertEqual(result['launch']['dynamic_shared_bytes'], 512)
        self.assertEqual(result['static']['instruction_count'], 1)


if __name__ == '__main__':
    unittest.main()
