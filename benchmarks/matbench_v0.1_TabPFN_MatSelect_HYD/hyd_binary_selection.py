"""Assemble exact out-of-fold probabilities and freeze a single TRAIN recipe."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from hyd_binary_candidate import probabilities, read, save, sha
from hyd_binary_contract import select_training_only, validate_training

FEATURES = ('composition260', 'all370')


def configurations(contract):
    for feature in FEATURES:
        yield f'frozen-{feature}', dict(family='frozen', features=feature), [
            f'frozen-{feature}-e4', f'frozen-{feature}-e8']
        for index in range(len(contract['schedules'])):
            name = f'ft-{feature}-s{index}'
            yield name, dict(family='finetune', features=feature, index=index), [
                name + '-e4', name + '-e8']
    for index, config in enumerate(contract['mlp_configurations']):
        name = f'mlp-{index}'
        yield name, dict(family='mlp', features=config['features'], index=index), [name]


def frozen_selection(training, manifest_path, contract_path, candidates, output):
    manifest = read(manifest_path)
    contract = read(contract_path)
    assert sha(contract_path) == manifest['protocol_sha256']
    with np.load(training, allow_pickle=False) as loaded:
        data = dict(loaded)
    y = validate_training(data, manifest)
    configurations_by_name = dict((name, (config, keys)) for name, config, keys in configurations(contract))
    expected = {f'{name}-inner-{i}' for name in configurations_by_name for i in range(3)}
    assert {p.name for p in candidates.iterdir()} == expected
    predictions, evidence = {}, {}
    for name, (config, keys) in configurations_by_name.items():
        rows = {key: np.empty(len(y), dtype=float) for key in keys}
        for inner, split in enumerate(manifest['inner_folds']):
            directory = candidates / f'{name}-inner-{inner}'
            result, data_path = directory / 'result.json', directory / 'inner-probabilities.npz'
            job = read(result)
            assert job['experiment_succeeded'] and job['outer_test_features_or_targets_loaded'] is False
            assert job['task'] == manifest['task']['name'] and job['outer_fold'] == manifest['outer_fold']
            assert job['inner_fold'] == inner and job['candidate'] == config and job['keys'] == keys
            assert job['foundation_sha256'] == contract['foundation']['sha256']
            if config['family'] != 'frozen':
                proof, = job['evidence']
                assert proof['gradient_steps'] > 0 and proof['changed_parameter_tensors'] > 0
            else:
                assert job['evidence'] == []
            positions = split['validation']
            with np.load(data_path, allow_pickle=False) as predictions_file:
                assert set(predictions_file.files) == {'ids', 'keys', 'probabilities'}
                assert np.array_equal(predictions_file['ids'], data['ids'][positions])
                assert predictions_file['keys'].tolist() == keys
                values = predictions_file['probabilities']
                assert values.shape == (len(keys), len(positions))
                for key, value in zip(keys, values, strict=True):
                    rows[key][positions] = probabilities(value, len(positions))
            evidence[directory.name] = dict(probability_sha256=sha(data_path), result_sha256=sha(result))
        assert predictions.keys().isdisjoint(rows)
        predictions.update(rows)
    selected, scores = select_training_only(data, manifest, predictions)
    frozen_references = {}
    for key, p in predictions.items():
        if key.startswith('frozen-'):
            aucs = [float(roc_auc_score(y[f['validation']], p[f['validation']])) for f in manifest['inner_folds']]
            frozen_references[key] = dict(folds=aucs, mean_fold_rocauc=float(np.mean(aucs)))
    save(output, dict(task=manifest['task']['name'], outer_fold=manifest['outer_fold'],
         training_ids=manifest['training_ids'], excluded_test_ids=manifest['excluded_test_ids'],
         training_sha256=sha(training), training_manifest_sha256=sha(manifest_path),
         protocol_sha256=manifest['protocol_sha256'], selected=selected, all_inner_scores=scores,
         frozen_references_train_only=frozen_references, candidate_evidence=evidence,
         heldout_features_targets_scores_used_for_selection=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('training', 'manifest', 'contract', 'candidates', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    frozen_selection(args.training, args.manifest, args.contract, args.candidates, args.output)
