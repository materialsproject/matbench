"""Prepare the two frozen Matbench classification tasks without scoring TEST."""

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold

import shutil
import subprocess
from functools import partial
from hyd_binary_candidate import read, sha, save as write_new
from hyd_binary_selection import configurations, frozen_selection

RUN = Path(__file__).resolve().parent
REGRESSION = RUN
CONTRACT = RUN / 'classification-contract-freeze.json'
TASK_DATA = {
    'matbench_expt_is_metal': ('mb-expt-is-metal-', '8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887'),
    'matbench_glass': ('mb-glass-', '36beb654e2a463ee2a6572105bea0ca2961eee7c7b26a25377bff2c3b338e53a'),
}


def write_array(path, **arrays):
    with path.open('xb') as f:
        np.savez_compressed(f, **arrays)


def prepare(task_name, output):
    plan = read(CONTRACT)
    assert sha(SPLITS) == plan['official_splits_sha256']
    assert sha(REGRESSION / 'hyd_regression_workflow.py') == plan['same_fixed_feature_functions_sha256']
    for name, digest in plan['source_sha256'].items():
        assert sha(RUN / name) == digest
    from hyd_binary_contract import labels01, validate_training
    from hyd_regression_workflow import construct_features

    prefix, expected = TASK_DATA[task_name]
    data_path = DATA / f'{task_name}.json.gz'
    assert sha(data_path) == expected
    contract_task = plan['tasks'][task_name]
    task = dict(name=task_name, input=contract_task['input_type'], target=contract_task['target'],
                rows=contract_task['n_samples'], id_prefix=prefix, id_width=4, data_sha256=expected,
                task_type='classification')
    raw = json.loads(gzip.decompress(data_path.read_bytes()))
    assert raw['columns'] == [task['input'], task['target']]
    assert len(raw['index']) == len(raw['data']) == task['rows']
    assert len(set(raw['index'])) == task['rows']
    ids, x, groups = construct_features(
        dict(index=raw['index'], data=[[r[0]] for r in raw['data']]), task)
    assert len(set(ids)) == len(ids) and np.isnan(x[:, 260:]).all()
    lookup = {identifier: i for i, identifier in enumerate(ids)}
    all_ids = set(lookup)
    folds = read(SPLITS)['splits'][task_name]
    assert set(folds) == {f'fold_{f}' for f in range(5)}
    prepared_folds, seen_test = [], set()
    for fold in range(5):
        frozen = folds[f'fold_{fold}']
        train_ids, test_ids = frozen['train'], frozen['test']
        train_set, test_set = set(train_ids), set(test_ids)
        assert len(train_set) == len(train_ids) and len(test_set) == len(test_ids)
        assert train_set.isdisjoint(test_set) and train_set | test_set == all_ids
        assert seen_test.isdisjoint(test_set)
        seen_test.update(test_set)
        a, b = (np.asarray([lookup[i] for i in names]) for names in (train_ids, test_ids))
        targets = [raw['data'][i][1] for i in a]
        assert all(type(value) is bool for value in targets), 'Expected native boolean targets'
        train = dict(ids=ids[a], x=x[a], groups=groups[a], y=labels01(targets))
        test = dict(ids=ids[b], x=x[b])
        inner_folds = [dict(train=fit.tolist(), validation=val.tolist()) for fit, val in
                       GroupKFold(3).split(train['x'], groups=train['groups'])]
        manifest = dict(task=task, outer_fold=fold, protocol_sha256=sha(CONTRACT),
                        training_ids=train_ids, excluded_test_ids=test_ids, inner_folds=inner_folds,
                        no_outer_test_in_training_bundle=True)
        validate_training(train, manifest)
        prepared_folds.append((manifest, train, test))
    assert seen_test == all_ids

    output.mkdir(parents=True)
    summaries = []
    for manifest, train, test in prepared_folds:
        fold = output / f'fold-{manifest["outer_fold"]}'
        fold.mkdir()
        write_new(fold / 'training-manifest.json', manifest)
        write_array(fold / 'training.npz', **train)
        write_array(fold / 'test-geometry-only.npz', **test)
        with np.load(fold / 'training.npz', allow_pickle=False) as loaded:
            validate_training(dict(loaded), manifest)
        with np.load(fold / 'test-geometry-only.npz', allow_pickle=False) as loaded:
            assert set(loaded.files) == {'ids', 'x'}
            assert loaded['ids'].tolist() == manifest['excluded_test_ids']
            assert np.array_equal(loaded['x'], test['x'], equal_nan=True)
        summaries.append(dict(fold=manifest['outer_fold'], train_rows=len(train['ids']),
                              heldout_rows=len(test['ids']), inner_validation_sizes=[
                                  len(split['validation']) for split in manifest['inner_folds']]))
    evidence = dict(
        task=task_name, checked_at_utc=datetime.now(timezone.utc).isoformat(),
        data_sha256=expected, official_splits_sha256=sha(SPLITS), contract_sha256=sha(CONTRACT),
        prepare_source_sha256=sha(Path(__file__)), rows=len(ids), folds=summaries,
        exact_official_test_id_partition=True, inner_group_split_and_class_presence_verified=True,
        no_test_labels_in_fold_bundles=True, geometry_columns_all_nan=True, heldout_scored=False,
        files={str(p.relative_to(output)): sha(p) for p in sorted(output.glob('fold-*/*'))})
    write_new(output / 'cpu-preflight.json', evidence)
    return evidence


def execute(script, mode=(), **paths):
    cmd = [sys.executable, '-B', str(RUN / script), *mode]
    for name, path in paths.items():
        cmd.extend(['--' + name, str(path)])
    subprocess.run(cmd, check=True)


def copy_input(path, destination, name=None):
    shutil.copyfile(path, destination / (name or path.name))


def digests(folder):
    return {p.name: sha(p) for p in folder.iterdir() if p.is_file()}


def train(task_name, root, model):
    # Each candidate process receives only its own outer training context.
    contract = read(CONTRACT)
    assert sha(model / contract['foundation']['filename']) == contract['foundation']['sha256']
    models, roots = [], []
    bundle = root / 'inference'
    bundle.mkdir()
    copy_input(CONTRACT, bundle)
    for fold in range(5):
        work = root / f'fold-{fold}'
        train_file = work / 'training.npz'
        manifest = work / 'training-manifest.json'
        candidates = work / 'candidates'
        candidates.mkdir()
        for name, config, keys in configurations(contract):
            for inner in range(3):
                label = f'{name}-inner-{inner}'
                source = work / label
                source.mkdir()
                copy_input(train_file, source)
                copy_input(CONTRACT, source)
                write_new(source / 'manifest.json', dict(
                    read(manifest), phase='classification-candidate', inner_fold=inner,
                    candidate=config, expected_probability_keys=keys, files=digests(source)))
                execute('hyd_binary_candidate.py', bundle=source, model=model, output=candidates / label)
        selection = work / 'selection.json'
        frozen_selection(train_file, manifest, CONTRACT, candidates, selection)
        final = work / 'final'
        execute('hyd_binary_finalize.py', ['finalize'], training=train_file, manifest=manifest,
                contract=CONTRACT, selection=selection, model=model, output=final)
        receipt = final / 'result.json'
        record = read(receipt)
        assert record['experiment_succeeded'] and record['outer_fold'] == fold
        models.append(dict(record, result_sha256=sha(receipt)))
        roots.append(str(final.resolve()))
        copy_input(train_file, bundle, f'train-{fold}.npz')
        copy_input(selection, bundle, f'selection-{fold}.json')
        copy_input(manifest, bundle, f'training-manifest-{fold}.json')
    freeze = bundle / 'all-five-models-freeze.json'
    write_new(freeze, dict(models=models, protocol_sha256=sha(CONTRACT), training_checkpoint_count=5))
    for f in range(5):
        copy_input(root / f'fold-{f}/test-geometry-only.npz', bundle, f'test-{f}.npz')
    write_new(bundle / 'manifest.json', dict(
        phase='classification-predict', model_roots=roots, task=task_name,
        protocol_sha256=sha(CONTRACT), model_freeze_sha256=sha(freeze), files=digests(bundle)))
    execute('hyd_binary_finalize.py', ['predict'], bundle=bundle, model=model, output=root / 'predictions')
    rows = read(root / 'predictions/test-probabilities.json')
    import matbench.data_ops
    from matbench import MatbenchBenchmark
    from matminer.datasets import load_dataset
    matbench.data_ops.load_dataset = partial(load_dataset, data_home=str(DATA), download_if_missing=False)
    benchmark = MatbenchBenchmark(subset=[task_name], autoload=False)
    task = getattr(benchmark, task_name)
    task.load()
    for fold in range(5):
        by_id = {row['id']: row['probability'] for row in rows if row['fold'] == fold}
        expected = task.get_test_data(fold, include_target=False).index.tolist()
        assert set(by_id) == set(expected)
        task.record(fold, [by_id[i] for i in expected], params=dict(
            selected=models[fold]['selected']['candidate'], protocol_sha256=sha(CONTRACT),
            probability_definition='P(True)', genuine_gradient_training=True))
    benchmark.add_metadata(dict(algorithm='TabPFN-MatSelect-HYD', attribution='Built with PriorLabs-TabPFN'))
    assert not benchmark.validate()
    benchmark.to_file(str(root / 'results.json.gz'))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=TASK_DATA)
    for key in ('data_dir', 'splits', 'output', 'model'):
        parser.add_argument('--' + key.replace('_', '-'), type=Path, required=key != 'model')
    args = parser.parse_args()
    DATA, SPLITS = args.data_dir.resolve(), args.splits.resolve()
    prepare(args.task, args.output)
    if args.model:
        train(args.task, args.output, args.model.resolve())
