"""Refit one frozen recipe and replay all five models before held-out inference."""

import argparse
import re
from pathlib import Path

import numpy as np

from hyd_binary_candidate import (
    classifier_probabilities, features, mlp_predict, read, save, sha, train_mlp,
)
from hyd_binary_contract import probabilities, recipes, validate_training


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def checked_training(training_path, selection, manifest, protocol_sha):
    assert selection['training_sha256'] == sha(training_path)
    assert selection['protocol_sha256'] == manifest['protocol_sha256'] == protocol_sha
    for name in ('outer_fold', 'training_ids', 'excluded_test_ids'):
        assert selection[name] == manifest[name]
    assert selection['task'] == manifest['task']['name']
    assert selection['heldout_features_targets_scores_used_for_selection'] is False
    winner = selection['selected']
    assert recipes()[winner['index']] == winner['candidate']
    data = arrays(training_path)
    return data, validate_training(data, manifest)


def recipe_probability(recipe, checkpoint, foundation, x, y, probe, device='cuda'):
    if recipe['kind'] == 'mlp':
        return mlp_predict(checkpoint, probe, device)
    match = re.fullmatch(r'ft-(composition260|all370)-s([0-5])-e([48])', recipe['key'])
    assert match
    view, _, count = match.groups()
    p = classifier_probabilities(checkpoint, int(count), features(x, view), y, features(probe, view), device)
    if recipe['kind'] == 'finetune_blend':
        baseline = re.fullmatch(r'frozen-(composition260|all370)-e([48])', recipe['baseline_key'])
        assert baseline
        view, count = baseline.groups()
        baseline_p = classifier_probabilities(foundation, int(count), features(x, view), y,
                                               features(probe, view), device)
        weight = recipe['weight']
        p = weight * p + (1 - weight) * baseline_p
    return probabilities(p, len(probe))


def finalize(training, training_manifest, protocol_path, selection_path, model_dir, output):
    protocol, manifest, selection = map(read, (protocol_path, training_manifest, selection_path))
    assert selection['training_manifest_sha256'] == sha(training_manifest)
    data, y = checked_training(training, selection, manifest, sha(protocol_path))
    ids, x = data['ids'], data['x']
    a = np.arange(len(ids))
    b = np.linspace(0, len(ids)-1, 16, dtype=int)
    assert len(set(b)) == 16
    foundation = model_dir / protocol['foundation']['filename']
    assert sha(foundation) == protocol['foundation']['sha256']
    recipe = selection['selected']['candidate']
    output.mkdir()
    fit = output / 'fit'
    if recipe['kind'] == 'mlp':
        i = int(recipe['key'].removeprefix('mlp-'))
        _, proof = train_mlp(x, y, ids, a, b, protocol['mlp_configurations'][i], fit)
    else:
        from hyd_binary_training import fit_verified

        match = re.fullmatch(r'ft-(composition260|all370)-s([0-5])-e[48]', recipe['key'])
        assert match
        feature, schedule = match.groups()
        _, proof = fit_verified(features(x, feature), y, ids, a, b, protocol['schedules'][int(schedule)],
                                fit, foundation, probe_role='TRAIN_witness_only')
    checkpoint = fit / proof['checkpoint_file']
    assert sha(checkpoint) == proof['checkpoint_sha256']
    assert proof['gradient_steps'] > 0 and proof['changed_parameter_tensors'] > 0
    p = recipe_probability(recipe, checkpoint, foundation, x, y, x[b])
    np.savez_compressed(output / 'training-witness.npz', ids=ids[b], x=x[b], probabilities=p)
    save(output / 'result.json', dict(
        experiment_succeeded=True, stage='classification-final-fit',
        task=selection['task'], outer_fold=selection['outer_fold'], selected=selection['selected'],
        checkpoint_relative=str(checkpoint.relative_to(output)), checkpoint_sha256=sha(checkpoint),
        optimizer_retained=True, selection_sha256=sha(selection_path),
        training_sha256=selection['training_sha256'], witness_sha256=sha(output / 'training-witness.npz'),
        protocol_sha256=selection['protocol_sha256'],
        proof=proof, outer_test_features_or_targets_loaded=False))


def predict(bundle, model_root, output):
    request = read(bundle / 'manifest.json')
    assert request['phase'] == 'classification-predict'
    for name, digest in request['files'].items():
        assert Path(name).name == name and sha(bundle / name) == digest
    freeze_path = bundle / 'all-five-models-freeze.json'
    assert request['model_freeze_sha256'] == sha(freeze_path)
    frozen = read(freeze_path)
    assert frozen['training_checkpoint_count'] == 5
    protocol_path = bundle / 'classification-contract-freeze.json'
    protocol = read(protocol_path)
    assert frozen['protocol_sha256'] == request['protocol_sha256'] == sha(protocol_path)
    models = frozen['models']
    assert [model['outer_fold'] for model in models] == list(range(5))
    foundation = model_root / protocol['foundation']['filename']
    assert sha(foundation) == protocol['foundation']['sha256']
    rows, replays = [], []
    for fold, model in enumerate(models):
        train_path, selection_path, split_path = (bundle / f'{name}-{fold}.{ext}' for name, ext in (
            ('train', 'npz'), ('selection', 'json'), ('training-manifest', 'json')))
        selection, split = map(read, (selection_path, split_path))
        assert selection['training_manifest_sha256'] == sha(split_path)
        assert model['selection_sha256'] == sha(selection_path)
        assert model['selected'] == selection['selected'] and split['task']['name'] == request['task']
        data, y = checked_training(train_path, selection, split, sha(protocol_path))
        root = Path(request['model_roots'][fold]).resolve()
        receipt = root / 'result.json'
        checkpoint = root / model['checkpoint_relative']
        assert checkpoint.resolve().is_relative_to(root)
        assert sha(receipt) == model['result_sha256'] and sha(checkpoint) == model['checkpoint_sha256']
        witness_path = root / 'training-witness.npz'
        assert sha(witness_path) == model['witness_sha256']
        witness = arrays(witness_path)
        assert set(witness) == {'ids', 'x', 'probabilities'}
        x, ids = data['x'], data['ids']
        witness_rows = np.linspace(0, len(ids)-1, 16, dtype=int)
        assert np.array_equal(witness['ids'], ids[witness_rows])
        assert np.array_equal(witness['x'], x[witness_rows], equal_nan=True)
        recipe = selection['selected']['candidate']
        replay = recipe_probability(recipe, checkpoint, foundation, x, y, witness['x'])
        assert np.allclose(replay, witness['probabilities'], atol=1e-3, rtol=1e-4)
        replays.append(dict(fold=fold, passed=True, witness_rows=16,
                            max_difference=float(np.max(np.abs(replay - witness['probabilities'])))))
        test = arrays(bundle / f'test-{fold}.npz')
        assert set(test) == {'ids', 'x'} and test['ids'].tolist() == split['excluded_test_ids']
        p = recipe_probability(recipe, checkpoint, foundation, x, y, test['x'])
        rows.extend(dict(fold=fold, id=identifier, probability=float(pr))
                    for identifier, pr in zip(test['ids'], p, strict=True))
    assert len(rows) == len({row['id'] for row in rows}) == protocol['tasks'][request['task']]['n_samples']
    output.mkdir()
    save(output / 'test-probabilities.json', rows)
    save(output / 'result.json', dict(
        experiment_succeeded=True, stage='classification-predict', task=request['task'],
        model_freeze_sha256=sha(freeze_path), n_predictions=len(rows), gradient_updates=0,
        fresh_process_replays=replays, official_test_targets_loaded=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode, paths in (
        ('finalize', ('training', 'manifest', 'contract', 'selection', 'model', 'output')),
        ('predict', ('bundle', 'model', 'output')),
    ):
        phase = sub.add_parser(mode)
        for name in paths:
            phase.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'finalize':
        finalize(args.training, args.manifest, args.contract, args.selection, args.model, args.output)
    else:
        predict(args.bundle, args.model, args.output)
