"""Exercise the entire report/serialization path on synthetic CPU artifacts.

The selection helper is separately tested against real 2->3 epoch training in
test_verifier.py. Here only its expected budget is shortened when auditing
synthetic fixtures. The shortened protocol object is mapped to its formal
fixture identity during generation; the production hash guard is separately
tested in test_runner.py. Source/data/partition/refit/replay/scoring/report
checks remain real. No official data or experiment artifacts are used.
"""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from matbench.data_ops import score_array

import test_runner as fixtures
import test_verifier as independent

runner, audit = fixtures.runner, independent.audit
ROOT = Path(__file__).resolve().parents[1]


class Metadata(dict):
    __getattr__ = dict.__getitem__


class SyntheticTask:
    folds = list(range(5))
    folds_map = {fold: f'fold_{fold}' for fold in range(5)}

    def __init__(self, task_type):
        self.dataset_name = 'matbench_glass' if task_type == 'classification' else 'matbench_expt_gap'
        self.metadata = Metadata(input_type='composition', task_type=task_type, target='target', unit=None if task_type == 'classification' else 'arb', n_samples=40)
        self.df = pd.DataFrame({'composition': ['NaCl', 'Fe2O3', 'SiO2', 'Al2O3', 'TiO2', 'LiFePO4', 'CaO', 'MgO'] * 5,
            'target': [index % 2 if task_type == 'classification' else 0.25 + index % 7 for index in range(40)]}, index=[f'synthetic-{i}' for i in range(40)])
        self.validation = {str(fold): {'test': self.df.index[np.arange(40) % 5 == fold].tolist()} for fold in self.folds}
        self.results = {}

    def load(self):
        pass

    def get_train_and_val_data(self, fold):
        frame = self.df.loc[~self.df.index.isin(self.validation[str(fold)]['test'])]
        return frame.composition, frame.target

    def get_test_data(self, fold, include_target=False):
        frame = self.df.loc[self.validation[str(fold)]['test']]
        return (frame.composition, frame.target) if include_target else frame.composition

    def record(self, fold, predictions, params):
        inputs, targets = self.get_test_data(fold, True)
        self.results[self.folds_map[fold]] = {'data': dict(zip(inputs.index, predictions.tolist(), strict=True)),
            'scores': score_array(targets, predictions, self.metadata.task_type), 'parameters': params}

    @property
    def scores(self):
        names = next(iter(self.results.values()))['scores']
        return {name: {op: float(getattr(np, op)([row['scores'][name] for row in self.results.values()]))
            for op in ('mean', 'std', 'min', 'max')} for name in names}


class SyntheticBenchmark:
    is_valid = True
    is_recorded = True

    def __init__(self, task):
        self.tasks_map = {task.dataset_name: task}
        self.user_metadata = {}

    def validate(self):
        return {}

    def add_metadata(self, value):
        self.user_metadata.update(value)

    def to_file(self, path):
        Path(path).write_text(json.dumps({'synthetic': True, 'metadata': self.user_metadata, 'task': next(iter(self.tasks_map.values())).results}))


class FullAuditTests(unittest.TestCase):
    def test_full_five_fold_report_and_tampered_submission(self):
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        original_selection = audit.audit_selection
        for task_type, robust in (('regression', True), ('regression', False), ('classification', False)):
            with self.subTest(task_type=task_type, robust=robust), tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temporary:
                directory = Path(temporary).resolve()
                task = SyntheticTask(task_type)
                raw = directory / f'{task.dataset_name}.json.gz'
                raw.write_bytes(b'Synthetic test fixture, not an official dataset')
                benchmark = SyntheticBenchmark(task)
                with runner.numerical_repair_scope() as repair:
                    _, _, _, candidate, mini, args = fixtures.fixture(task_type, robust=robust)
                mini['candidates'] = [{**candidate, 'id': f'tiny-{i}'} for i in range(5 if task_type == 'classification' else 6)]
                mini['validation_fraction'] = .1
                mini['smoke'] = False
                args.output = directory / 'run'
                args.output.mkdir()
                args.task = task.dataset_name
                args.plan = directory / 'plan.json'
                args.smoke = False
                args.stage_one_epochs = args.max_epochs = args.members = args.smoke_candidates = None
                args.limit_train = 0
                args.smoke_refit_epoch_cap = 2
                args.feature_store = runner.FeatureStore(task.df.composition, directory / 'cache')
                plan = json.loads((ROOT / f'plans/{task.dataset_name}.json').read_text())
                plan.update(dict(task.metadata))
                plan['task'] = task.dataset_name
                plan['raw_dataset_sha256'] = audit.file_sha(raw)
                plan['execution'] = {'device': 'cpu', 'threads': torch.get_num_threads()}
                plan['numerical_repair'] = repair
                plan['numerical_repair_sha256'] = runner.digest(repair)
                plan['candidates'] = mini['candidates']
                plan['fixed_model_settings'].update(mini['fixed_model_settings'])
                plan['fixed_model_settings']['batch_size'] = mini['batch_size']
                runner.write_json(args.plan, plan)
                with patch.dict(os.environ, {'MATMINER_DATA': str(directory)}), runner.numerical_repair_scope():
                    protocol = runner.build_protocol(args, task)
                protocol_hash = runner.digest(protocol)
                runner.write_json(args.output / 'protocol.json', protocol)
                reduced = {**protocol, 'stage_one_epochs': 2, 'max_epochs': 3}
                original_digest = runner.digest
                def fixture_digest(value):
                    return protocol_hash if value is reduced else original_digest(value)
                with runner.numerical_repair_scope(), patch.object(runner, 'digest', side_effect=fixture_digest):
                    for fold in range(5):
                        folder = args.output / f'fold_{fold}'
                        folder.mkdir()
                        full, train, val = runner.fold_frames(task, fold, reduced, folder)
                        selection = runner.search_fold(fold, train, val, folder, reduced, protocol_hash, args)
                        runner.refit_fold(task, fold, full, selection, folder, reduced, protocol_hash, args)
                    with patch.object(runner, 'verify_selection', side_effect=lambda folder, p, h: runner.read_json(folder / 'selection.json')):
                        with patch.object(runner.MatbenchBenchmark, 'from_file', return_value=benchmark):
                            runner.finalize(benchmark, task, args.output, protocol, protocol_hash)
                def verify_short(folder, fold, _protocol, protocol_hash, *other):
                    return original_selection(folder, fold, reduced, protocol_hash, *other)
                factory = unittest.mock.Mock(return_value=benchmark)
                factory.from_file.return_value = benchmark
                with patch.object(audit, 'MatbenchBenchmark', factory), patch.object(audit, 'audit_selection', side_effect=verify_short), patch.dict(os.environ, {'MATMINER_DATA': str(directory)}):
                    report = audit.audit(args.output, ROOT / 'run_task.py', args.plan, 'cpu', directory / 'cache')
                    self.assertEqual(report['status'], 'passed')
                    self.assertEqual(report['protocol_version'], 5)
                    self.assertEqual(report['training_stability'], runner.training_stability_identity())
                    self.assertEqual(report['training_stability_sha256'], runner.digest(runner.training_stability_identity()))
                    self.assertEqual(report['numerical_repair'], repair)
                    self.assertEqual(report['numerical_repair_sha256'], runner.digest(repair))
                    self.assertEqual(report['test_samples'], 40)
                    self.assertEqual(len(report['folds']), 5)
                    self.assertEqual(report['scores'], task.scores)
                    self.assertEqual(report['raw_dataset_sha256'], audit.file_sha(raw))
                    self.assertIn('fold_4/refit/member_2/predictions.json', report['artifact_sha256'])
                    json.dumps(report, allow_nan=False)
                    frozen_plan_bytes = args.plan.read_bytes()
                    changed_plan = json.loads(frozen_plan_bytes)
                    changed_plan['numerical_repair']['adapter_sha256'] = '0' * 64
                    runner.write_json(args.plan, changed_plan)
                    try:
                        with self.assertRaisesRegex(AssertionError, 'Task plan numerical repair'):
                            audit.audit(args.output, ROOT / 'run_task.py', args.plan, 'cpu', directory / 'cache')
                    finally:
                        args.plan.write_bytes(frozen_plan_bytes)
                    first = next(iter(task.results['fold_0']['data']))
                    task.results['fold_0']['data'][first] += .01
                    with self.assertRaisesRegex(AssertionError, 'Submission predictions differ'):
                        audit.audit(args.output, ROOT / 'run_task.py', args.plan, 'cpu', directory / 'cache')


if __name__ == '__main__':
    unittest.main()
