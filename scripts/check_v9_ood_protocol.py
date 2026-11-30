"""CPU-only failure-path tests. No NCU process or experiment output is created."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ood_v9_protocol as protocol
import run_v9_1_eval as eval91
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
        eval91.verify_seal(protocol.digest(eval91.MANIFEST))


if __name__ == '__main__':
    unittest.main()
