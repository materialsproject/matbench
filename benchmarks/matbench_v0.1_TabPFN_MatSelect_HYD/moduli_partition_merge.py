"""Merge disjoint inner-validation partitions; never score or select a model."""
import hashlib
import json
from pathlib import Path
import numpy as np


def merge_partitions(parts, manifest_file, output):
    assert len(parts) == 3 and not output.exists()
    manifest = json.loads(manifest_file.read_text())
    ids = np.asarray(manifest['training_ids'])
    positions = {v: i for i, v in enumerate(ids.tolist())}
    assert len(positions) == len(ids)
    predictions, keys, evidence = None, None, []
    covered, folds, proofs = set(), set(), []
    for part in parts:
        report = json.loads((part / 'result.json').read_text())
        assert report['experiment_succeeded'] and report['outer_fold'] == manifest['outer_fold']
        assert not report['outer_test_features_or_targets_loaded'] and not report['old_official_scores_loaded']
        (fold,) = report['partition_inner_folds']
        assert fold in range(3) and fold not in folds
        folds.add(fold)
        expected = np.asarray(manifest['inner_folds'][fold]['validation'])
        p = np.load(part / 'inner-predictions.npz')
        assert p['ids'].tolist() == ids[expected].tolist()
        assert set(p['ids']).isdisjoint(manifest['excluded_test_ids'])
        actual = [positions[v] for v in p['ids'].tolist()]
        assert not covered.intersection(actual)
        covered.update(actual)
        current_keys = p['keys'].tolist()
        assert len(current_keys) == len(set(current_keys)) == 4
        assert report['keys'] == current_keys
        assert p['predictions'].shape == (4, len(actual)) and np.isfinite(p['predictions']).all()
        if keys is None:
            keys = current_keys
            predictions = np.full((4, len(ids)), np.nan)
        assert current_keys == keys
        predictions[:, actual] = p['predictions']
        assert len(report['evidence']) == 1 and report['evidence'][0]['inner_fold'] == fold
        evidence.extend(report['evidence'])
        proofs.append(dict(inner_fold=fold, predictions_sha256=hashlib.sha256((part / 'inner-predictions.npz').read_bytes()).hexdigest()))
    assert folds == {0, 1, 2} and covered == set(range(len(ids))) and np.isfinite(predictions).all()
    output.mkdir()
    np.savez_compressed(output / 'inner-predictions.npz', ids=ids, keys=np.asarray(keys), predictions=predictions)
    report = dict(experiment_succeeded=True, stage='merged-inner-partitions', outer_fold=manifest['outer_fold'],
        outer_test_features_or_targets_loaded=False, old_official_scores_loaded=False, keys=keys,
        evidence=evidence, merge_only_no_training_scoring_or_selection=True, exact_partition_proofs=proofs)
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
