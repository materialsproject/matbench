"""Prospective binary classification boundaries and probability-only selection.

This module has no dataset loader, GPU dispatch, TEST scoring or regression
fallback. False=0, True=1; native Matbench records P(True), not hard labels.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def labels01(values, both=True):
    values = np.asarray(values)
    assert values.ndim == 1 and values.dtype.kind in 'biu'
    assert set(values.tolist()).issubset({0, 1})
    if both:
        assert set(values.tolist()) == {0, 1}
    return values.astype(np.int64)


def probabilities(values, rows):
    values = np.asarray(values, dtype=float)
    assert values.shape == (rows,) and np.isfinite(values).all()
    assert ((values >= 0) & (values <= 1)).all()
    return values


def class_probability(classes, matrix):
    classes = labels01(classes)
    assert len(classes) == 2 and len(set(classes)) == 2
    matrix = np.asarray(matrix, dtype=float)
    assert matrix.ndim == 2 and matrix.shape[1] == 2
    assert np.isfinite(matrix).all() and ((matrix >= 0) & (matrix <= 1)).all()
    assert np.allclose(matrix.sum(axis=1), 1, rtol=0, atol=1e-7)
    return matrix[:, classes.tolist().index(1)]


def native_labels(probability):
    p = probabilities(probability, len(probability))
    return p > .5  # The pinned native Matbench uses strict >, including ties.


def validate_training(data, manifest):
    assert set(data) == {'ids', 'x', 'y', 'groups'}
    ids, x, y, groups = (np.asarray(data[k]) for k in ['ids', 'x', 'y', 'groups'])
    y = labels01(y)
    assert ids.ndim == groups.ndim == 1 and x.shape == (len(ids), 370)
    assert len(ids) == len(set(ids)) == len(y) == len(groups)
    assert ids.tolist() == manifest['training_ids']
    assert len(set(manifest['excluded_test_ids'])) == len(manifest['excluded_test_ids'])
    assert set(ids).isdisjoint(manifest['excluded_test_ids'])
    assert len(ids) + len(manifest['excluded_test_ids']) == manifest['task']['rows']
    assert len(manifest['inner_folds']) == 3
    seen = []
    for split in manifest['inner_folds']:
        a, b = (np.asarray(split[k]) for k in ['train', 'validation'])
        assert a.dtype.kind in 'iu' and b.dtype.kind in 'iu'
        assert len(a) == len(set(a)) and len(b) == len(set(b)) and len(a) and len(b)
        assert set(a).isdisjoint(b) and set(a) | set(b) == set(range(len(ids)))
        assert set(groups[a]).isdisjoint(groups[b])
        labels01(y[a]); labels01(y[b])
        seen.extend(b.tolist())
    assert sorted(seen) == list(range(len(ids)))
    return y


def recipes():
    ft = [f'ft-{features}-s{s}-e{n}' for features in ['composition260', 'all370']
          for s in range(6) for n in [4, 8]]
    frozen = [f'frozen-{features}-e{n}' for features in ['composition260', 'all370'] for n in [4, 8]]
    choices = []
    for key in ft:
        choices.append(dict(kind='finetune', key=key, weight=1.))
        for base in frozen:
            for weight in [.25, .5, .75]:
                choices.append(dict(kind='finetune_blend', key=key, baseline_key=base, weight=weight))
    choices.extend(dict(kind='mlp', key=f'mlp-{i}', weight=1.) for i in range(6))
    assert len(choices) == 318
    return choices


def select_training_only(data, manifest, predictions):
    y = validate_training(data, manifest)
    choices = recipes()
    wanted = {c['key'] for c in choices} | {c['baseline_key'] for c in choices if 'baseline_key' in c}
    assert set(predictions) == wanted
    p = {key: probabilities(value, len(y)) for key, value in predictions.items()}
    scores = []
    for index, choice in enumerate(choices):
        probability = p[choice['key']]
        if 'baseline_key' in choice:
            probability = choice['weight'] * probability + (1-choice['weight']) * p[choice['baseline_key']]
        folds = [float(roc_auc_score(y[s['validation']], probability[s['validation']])) for s in manifest['inner_folds']]
        scores.append(dict(index=index, candidate=choice, mean_fold_rocauc=float(np.mean(folds)), folds=folds))
    return max(scores, key=lambda c: (c['mean_fold_rocauc'], -c['index'])), scores
