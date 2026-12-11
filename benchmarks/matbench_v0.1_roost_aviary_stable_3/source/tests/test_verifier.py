"""Independent CPU audit checks on synthetic data; never scores real tasks."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Lattice, Structure
from sklearn.metrics import roc_auc_score

import test_runner as fixture_module

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('independent_task_verifier', ROOT / 'verify_task.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
runner = fixture_module.runner


class VerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)

    def test_independent_structure_projection_and_label_free_cache(self):
        first = Structure(Lattice.cubic(3), [{'Fe': 0.5, 'Co': 0.5}, 'O'], [[0, 0, 0], [0.5, 0.5, 0.5]])
        second = first.copy()
        second.scale_lattice(100)
        inputs = pd.Series([first, second, 'Fe0.5Co0.5O'], index=['a', 'b', 'c'])
        self.assertEqual(audit.elemental_payload(first), [[8, 0.5], [26, 0.25], [27, 0.25]])
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            store = runner.FeatureStore(inputs, temp)
            metadata = audit.check_input_cache(inputs, {'feature_cache': store.metadata()}, temp)
            self.assertEqual(metadata['n_samples'], 3)
            self.assertEqual(metadata['n_unique_compositions'], 1)
            independent = audit.IndependentGraphs(inputs)
            self.assertEqual(len(independent), 3)
            for index, material_id in enumerate(inputs.index):
                for expected, actual in zip(store.graph(material_id), independent[index][0], strict=True):
                    self.assertTrue(torch.equal(expected, actual))
            cache_file = Path(temp) / (metadata['input_sha256'] + '.npz')
            with np.load(cache_file) as data:
                arrays = {name: data[name] for name in data.files}
            arrays['targets'] = np.array([0, 1, 0])
            np.savez_compressed(cache_file, **arrays)
            with self.assertRaisesRegex(AssertionError, 'potentially labels'):
                audit.check_input_cache(inputs, {'feature_cache': store.metadata()}, temp)

    def test_rank_auc_ties_probability_semantics_and_metrics(self):
        targets = np.array([0, 1, 0, 1, 1, 0])
        predictions = np.array([.1, .4, .4, .9, .5, .5])
        result = audit.independent_scores(targets, predictions, True)
        self.assertAlmostEqual(result['rocauc'], roc_auc_score(targets, predictions), places=15)
        self.assertAlmostEqual(result['accuracy'], 4 / 6)
        self.assertAlmostEqual(result['f1'], .5)
        with self.assertRaisesRegex(AssertionError, 'not logits'):
            audit.independent_scores(targets, predictions * 3, True)
        protocol = {'selection_metric': {'name': 'rocauc', 'direction': 'max'}}
        score, bound = audit.check_validation_replay([0, 1], [0.1, 0.9], 1.0, protocol)
        self.assertEqual((score, bound), (1.0, 0.0))
        with self.assertRaisesRegex(AssertionError, 'rank-ambiguity'):
            audit.check_validation_replay([0, 1], [0.1, 0.9], .5, protocol)
        _, bound = audit.check_validation_replay([0, 1], [.5, .5], 1.0, protocol)
        self.assertEqual(bound, 1.0)
        scores = audit.independent_scores([0., 2., -4.], [1., 3., -2.], False)
        self.assertAlmostEqual(scores['mae'], 4 / 3)
        self.assertAlmostEqual(scores['rmse'], np.sqrt(2))
        self.assertEqual(scores['mape'], .5)

    def test_population_normalizer_and_classification_has_none(self):
        values = pd.Series([1., 2., 8.])
        normalizer = runner.Normalizer()
        normalizer.fit(torch.tensor(values.to_numpy(), dtype=torch.float32))
        audit.check_normalizer(normalizer.state_dict(), values, 'test')
        sample = dict(normalizer.state_dict())
        sample['std'] = torch.tensor(values.to_numpy(), dtype=torch.float32).std()
        with self.assertRaisesRegex(AssertionError, 'population'):
            audit.check_normalizer(sample, values, 'test')
        self.assertIsNone(audit.check_normalizer(None, values, 'classifier', True))
        with self.assertRaisesRegex(AssertionError, 'must not normalize'):
            audit.check_normalizer(normalizer.state_dict(), values, 'classifier', True)

    def test_independent_search_selection_and_all_member_replays(self):
        for task_type in ('regression', 'classification'):
            with self.subTest(task_type=task_type), tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp, runner.numerical_repair_scope() as repair:
                inputs, targets, _, _, protocol, args = fixture_module.fixture(task_type)
                protocol.update(protocol_version=5, numerical_repair=repair, numerical_repair_sha256=runner.digest(repair), runner_sha256=runner.file_digest(ROOT / 'run_task.py'))
                task = fixture_module.FakeTask(inputs, targets)
                folder = Path(temp) / 'fold_0'
                folder.mkdir()
                full, train, validation = runner.fold_frames(task, 0, protocol, folder)
                identity = runner.digest(protocol)
                selection = runner.search_fold(0, train, validation, folder, protocol, identity, args)
                verified, report = audit.audit_selection(folder, 0, protocol, identity,
                    train.material_id.tolist(), validation.material_id.tolist(), inputs.iloc[:32], targets, 'cpu')
                self.assertEqual(verified, selection)
                self.assertAlmostEqual(report['replayed_validation_score'], selection['validation_score'])
                completed = runner.refit_fold(task, 0, full, selection, folder, protocol, identity, args)
                member_predictions = []
                for index, member in enumerate(completed['members']):
                    member_dir = folder / 'refit' / f'member_{index}'
                    state = audit.load_checkpoint(member_dir / 'last.pt')
                    normalizer = audit.check_normalizer(state['normalizer'], targets, 'member', task_type == 'classification')
                    model = audit.model_from_checkpoint(state, selection['candidate'], protocol, 'cpu')
                    replay = audit.forward(model, normalizer, inputs.iloc[32:], protocol['batch_size'], 'cpu')
                    predicted = np.asarray(audit.read(member_dir / 'predictions.json')['predictions'])
                    np.testing.assert_array_equal(replay, predicted)
                    member_predictions.append(replay)
                    self.assertEqual(member['training_samples'], 32)
                    self.assertIsNone(state['best_epoch'])
                    if task_type == 'classification':
                        self.assertTrue(((replay > 0) & (replay < 1)).all())
                ensemble = np.asarray(audit.read(folder / 'predictions.json')['predictions'])
                np.testing.assert_array_equal(ensemble, np.stack(member_predictions).mean(axis=0))
                # The verifier independently recomputes rankings and rejects a
                # changed epoch even if runner selections had already succeeded.
                selection['selected_epoch'] = 99
                runner.write_json(folder / 'selection.json', selection)
                with self.assertRaisesRegex(AssertionError, 'Selected epoch'):
                    audit.audit_selection(folder, 0, protocol, identity,
                        train.material_id.tolist(), validation.material_id.tolist(), inputs.iloc[:32], targets, 'cpu')

    def test_missing_results_and_incomplete_run_rejected_before_loading_targets(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp, patch.object(audit, 'MatbenchBenchmark', side_effect=AssertionError('Premature dataset access')):
            path = Path(temp)
            with self.assertRaisesRegex(AssertionError, 'refusing premature scoring'):
                audit.audit(path, ROOT / 'run_task.py', ROOT / 'plans/matbench_glass.json', 'cpu')
            (path / 'results.json.gz').write_bytes(b'not a result')
            with self.assertRaisesRegex(AssertionError, 'Fold 0 is incomplete'):
                audit.audit(path, ROOT / 'run_task.py', ROOT / 'plans/matbench_glass.json', 'cpu')


if __name__ == '__main__':
    unittest.main()
