"""CPU-only verifier guards against stale/absent numerical repairs and v1 reuse."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import aviary.segments as segments

import test_verifier as fixture

audit = fixture.audit
ROOT = Path(__file__).resolve().parents[1]


class RepairIdentityTests(unittest.TestCase):
    def identity(self):
        with audit.numerical_repair_scope() as identity:
            return copy.deepcopy(identity)

    def protocol(self, identity):
        return {'protocol_version': 5, 'numerical_repair': identity,
                'numerical_repair_sha256': audit.sha(identity)}

    def test_verifier_and_runner_independently_agree_on_portable_identity(self):
        original = segments.scatter_reduce
        actual = self.identity()
        self.assertIs(segments.scatter_reduce, original)
        with fixture.runner.numerical_repair_scope() as expected:
            self.assertEqual(actual, expected)
        self.assertIs(segments.scatter_reduce, original)
        self.assertFalse(any('path' in key for key in actual))
        self.assertEqual(actual['adapter_sha256'], audit.file_sha(ROOT / 'scatter_extrema.py'))
        with audit.numerical_repair_scope(self.protocol(actual)):
            audit.require_repair_active()
        self.assertIs(segments.scatter_reduce, original)

    def test_missing_runtime_repair_rejects_forward_before_model_or_data(self):
        original = segments.scatter_reduce
        with self.assertRaisesRegex(AssertionError, 'not active'):
            audit.forward(None, None, None, 1, 'cpu')
        self.assertIs(segments.scatter_reduce, original)
        def impostor(*args, **kwargs):
            raise AssertionError('Must reject before calling the impostor')
        impostor.__roost_numerics_fix__ = audit.REPAIR_ID
        with patch.object(segments, 'scatter_reduce', impostor):
            with self.assertRaisesRegex(AssertionError, 'another numerical repair'):
                audit.require_repair_active()

    def test_changed_source_or_identity_is_rejected_and_scope_restored(self):
        original = segments.scatter_reduce
        identity = self.identity()
        for field in ('adapter_sha256', 'segments_source_sha256', 'original_scatter_source_sha256', 'torch_version', 'fix_id'):
            changed = copy.deepcopy(identity)
            changed[field] = 'changed'
            with self.subTest(field=field), self.assertRaises(AssertionError):
                with audit.numerical_repair_scope(self.protocol(changed)):
                    self.fail('Changed source must never enter the audit')
            self.assertIs(segments.scatter_reduce, original)
        protocol = self.protocol(identity)
        protocol['numerical_repair_sha256'] = '0' * 64
        with self.assertRaisesRegex(AssertionError, 'hash differs'):
            with audit.numerical_repair_scope(protocol):
                pass
        # Change only a temporary copy, never any released repair source.
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            changed_source = Path(temp) / 'scatter_extrema.py'
            changed_source.write_bytes((ROOT / 'scatter_extrema.py').read_bytes() + b'\n# changed test copy\n')
            with patch.object(audit, 'REPAIR_FILE', changed_source.resolve()):
                with self.assertRaisesRegex(AssertionError, 'identity differs'):
                    with audit.numerical_repair_scope(self.protocol(identity)):
                        pass
        self.assertIs(segments.scatter_reduce, original)

    def test_legacy_gap_or_missing_patch_rejected_before_dataset_access(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            directory = Path(temp)
            (directory / 'results.json.gz').write_bytes(b'Legacy fixture only')
            for fold in range(5):
                (directory / f'fold_{fold}').mkdir()
                (directory / f'fold_{fold}/completed.json').write_text('{}')
            for protocol in ({'protocol_version': 2, 'task': 'matbench_expt_gap'}, {'protocol_version': 3, 'task': 'matbench_expt_gap'}, {'protocol_version': 4, 'task': 'matbench_dielectric'}):
                fixture.runner.write_json(directory / 'protocol.json', protocol)
                with patch.object(audit, 'MatbenchBenchmark', side_effect=AssertionError('Premature dataset loading')):
                    with self.assertRaisesRegex(AssertionError, 'protocol version 5|numerical repair identity'):
                        audit.audit(directory, ROOT / 'run_task.py', ROOT / 'plans/matbench_expt_gap.json', 'cpu')

    def test_replay_device_is_not_silently_changed_and_scope_is_restored(self):
        # The v2 scope leaves tensor placement to the model/replay device; its
        # health probe is intentionally CPU-only and must not select CUDA.
        original = segments.scatter_reduce
        with patch.object(torch.cuda, 'is_available', side_effect=AssertionError('Unexpected CUDA probing')):
            with audit.numerical_repair_scope() as identity:
                actual = segments.scatter_reduce(torch.tensor([100., 0.]), torch.tensor([0, 0]), dim=0, reduce='amax')
                self.assertEqual(actual.device.type, 'cpu')
                self.assertEqual(identity['torch_version'], str(torch.__version__))
        self.assertIs(segments.scatter_reduce, original)


if __name__ == '__main__':
    unittest.main()
