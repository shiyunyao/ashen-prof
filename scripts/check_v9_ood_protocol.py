"""CPU-only failure-path tests. No NCU process or experiment output is created."""

import csv
import io
import json
import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ood_v9_protocol as protocol
import run_v9_1_eval as eval91
import run_v9_2_eval as eval92
import run_v9_ood_ncu as ground
import run_v9_ood_predict as freeze


class ProtocolChecks(unittest.TestCase):
    def setUp(self):
        self.case = next(iter(protocol.CASES))
        self.pred = dict(domain='mainstream', launch=dict(grid_dim=[128,128,1], block_dim=[16,16,1]),
                         kernel_index=0, kernel_count=1, kernel_name=self.case, window_kernels=[self.case],
                         persistent_queue_loops=[], v9=dict(status='ok', predicted_cycles=125, pred_warp_insts=105,
                         pred_dram_bytes=0, pred_l1_sectors=10, pred_l2_hit_rate=0.81, dominant_bottleneck='dram_bw'),
                         v9_static=dict(status='ok', predicted_cycles=200),
                         v8_1=dict(status='unavailable', predicted_cycles=None, reason='no manifest'))

    def metrics(self, keys):
        text = io.StringIO()
        writer = csv.writer(text)
        writer.writerow(['ID','Kernel Name','Grid Size','Block Size','Metric Name','Metric Value'])
        for key in keys:
            value = {ground.HZ:'2,500,000,000', ground.CYCLES:100, ground.INST:100, ground.HIT:80}.get(key,0)
            writer.writerow([0,self.case,'(128, 128, 1)','(16, 16, 1)',key,value])
        return text.getvalue()

    def test_counter_validation(self):
        self.assertEqual(ground.parse_metrics(self.metrics(ground.METRICS), self.pred)[ground.HZ], 2.5e9)
        for keys in (ground.METRICS[:-1], [*ground.METRICS, ground.INST]):
            with self.assertRaises(ValueError):
                ground.parse_metrics(self.metrics(keys), self.pred)
        with self.assertRaises(ValueError):
            ground.parse_metrics(self.metrics(ground.METRICS).replace('(128, 128, 1)', '(1, 1, 1)'), self.pred)

    def test_timing_and_scoring(self):
        truth = dict(case=self.case, domain='mainstream', live_sm_mhz_after=2500, kernel_ms=1,
                     **ground.parse_metrics(self.metrics(ground.METRICS), self.pred))
        row = ground.compare(truth,self.pred)
        self.assertEqual(row['warp_inst_delta'],5)
        self.assertAlmostEqual(row['l2_hit_pct_delta'],1)
        self.assertIsNone(row['dram_bytes_error_pct'])
        self.assertEqual(ground.summary([row], 'v9'), ['1/1',25,25,25,25,1.25,0,1,0])
        self.assertIsNone(ground.compare(truth,dict(self.pred,kernel_count=2))['duration_delta_pct'])
        self.assertIn('0/1', ground.summary([row],'v8_1'))
        self.assertAlmostEqual(row['ncu_ms'],0.00004)
        lines = ground.report([row],dict(utc='test', device={}, frozen_commit='test', prediction_sha256='test',
                              frozen_files={}, prediction_wall_s=5), 'test', 10)
        self.assertIn('GeoMean factor', lines)
        self.assertIn(self.case, lines)

    def test_validation(self):
        row = dict(case=self.case, domain='mainstream', validated=True, checksum_hex='1234567890abcdef', kernel_ms=0.5)
        self.assertEqual(ground.validated(json.dumps(row), self.case), row)
        with self.assertRaises(ValueError):
            ground.validated(json.dumps(dict(row, validated=False)), self.case)

    def test_freeze_tampering(self):
        self.assertEqual(ground.PINS, freeze.PINS)
        with self.assertRaisesRegex(ValueError, 'freeze mismatch'):
            ground.verify_freeze()
        live_pins = protocol.hashes(ground.PINS)
        rows = {case:dict(self.pred, domain=domain) for case,domain in protocol.CASES.items()}
        queue = rows['ood_23_persistent_queue']
        queue.update(v9=dict(status='unsupported', predicted_cycles=None), persistent_queue_loops=[{'header':64}])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pred, manifest = root / 'predictions', root / 'manifest'
            protocol.publish(pred,protocol.json_text(rows))
            with self.assertRaises(FileExistsError):
                protocol.publish(pred,'replacement')
            metadata = dict(schema=1, frozen_commit='b5a7d4b', frozen_files=live_pins, legacy_files=protocol.LEGACY,
                            launch_policy='first_in_window', workload_and_harness=protocol.hashes(protocol.INPUTS),
                            prediction_sha256=protocol.digest(pred))
            protocol.publish(manifest,protocol.json_text(metadata))
            with (patch.multiple(protocol,PREDICTIONS=pred,MANIFEST=manifest),
                  patch.object(ground,'PINS',live_pins),
                  patch.object(ground,'collect') as collect):
                seal = protocol.digest(manifest)
                ground.verify_freeze(seal)
                with self.assertRaises(ValueError):
                    ground.verify_freeze('0'*64)
                pred.write_text('{}')
                with self.assertRaisesRegex(ValueError,'prediction SHA-256'):
                    ground.verify_freeze(seal)
                metadata['frozen_files'] = {}
                manifest.write_text(json.dumps(metadata))
                with self.assertRaises(ValueError):
                    ground.verify_freeze()
                collect.assert_not_called()

    def test_archived_seals(self):
        v90_manifest = json.loads(protocol.MANIFEST.read_text())
        protocol.verify({**protocol.LEGACY, **v90_manifest['workload_and_harness'], **eval91.HISTORY})
        self.assertEqual(protocol.digest(protocol.PREDICTIONS), v90_manifest['prediction_sha256'])
        self.assertEqual(v90_manifest['legacy_files'], protocol.LEGACY)
        self.assertEqual(v90_manifest['frozen_files'], eval91.PINS | {
            'fast_profiler/isa_sm89.py': '1e0c870a08e4765bd36ed539496ba808f2e5a3920b311702fbe355c42d86346f',
            'fast_profiler/_v9_calibration.py': '24ab791d519a17c86aa30fb6316d846964132b3e0601209f019be29cdbe261e7',
            'fast_profiler/vprof_v9.py': '9f2ee95d7c5492ed5f0d54b6b7f7fdcfd9bdfa4fe4efc60f7ecac346d6e2b51e',
            'nvbit_summary/build/nvbit_summary.so': '71fc1ddd4d69446cd0b3544ef74acd9e00893682e37a527386caf2b94fea8a65'})
        protocol.verify(eval91.HISTORY)
        v91_manifest = json.loads(eval91.MANIFEST.read_text())
        self.assertEqual(protocol.digest(eval91.BLIND_PRED), v91_manifest['prediction_sha256'])
        self.assertEqual(protocol.digest(eval91.OLD_PRED), v91_manifest['ood23_sha256'])
        protocol.verify(v91_manifest['workload_and_harness'])

        tracked = subprocess.check_output(['git', 'ls-tree', '-r', 'f65421a'], cwd=protocol.ROOT, text=True)
        commit_files = {}
        for line in tracked.splitlines():
            metadata, path = line.split('\t', 1)
            mode, kind, object_id = metadata.split()
            if kind == 'blob':
                content = subprocess.check_output(['git', 'show', f'f65421a:{path}'], cwd=protocol.ROOT)
                commit_files[path] = hashlib.sha256(content).hexdigest()
        for path, digest in v91_manifest['frozen_files'].items():
            if path in commit_files:
                self.assertEqual(commit_files[path], digest, f'{path} differs from f65421a')
        self.assertTrue(v91_manifest['frozen_files'])

        with self.assertRaisesRegex(ValueError, 'freeze mismatch'):
            eval91.verify_seal(protocol.digest(eval91.MANIFEST))

        eval92.verify_seal('4cefef4664b637f3d586e52832e38718d2ccafd85ebe9023b0526ea29b4a4e23')


if __name__ == '__main__':
    unittest.main()
