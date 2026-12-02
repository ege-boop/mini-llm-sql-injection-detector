import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from sqli_utils import build_corpus, roc_auc, split_corpus


def test_roc_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(0, 1, 300), rng.normal(0.7, 1, 400)
    # lower is more attack-like -> label payloads 1 and flip the sign for sklearn
    expected = roc_auc_score([1] * 300 + [0] * 400, -np.concatenate([pos, neg]))
    assert roc_auc(pos, neg) == pytest.approx(expected)
    assert roc_auc(pos, neg, lower_is_positive=False) == pytest.approx(1 - expected)


def test_roc_auc_ties_and_nan():
    assert roc_auc([1, 1], [1, 1]) == pytest.approx(0.5)
    assert roc_auc([0.1, float('nan')], [5.0]) == pytest.approx(1.0)


def test_split_corpus():
    train, val = split_corpus('x' * 1000)
    assert len(train) == 900 and len(val) == 100


def test_build_corpus_excludes_holdout_family():
    payloads = pd.DataFrame({'query': [f'p{i}' for i in range(60)], 'family': ['a'] * 20 + ['b'] * 20 + ['boolean'] * 20})
    benign = pd.DataFrame({'query': [f'b{i}' for i in range(10)], 'is_sql': [True] * 7 + [False] * 3})
    corpus, holdout, benign_df = build_corpus(payloads, benign, seed=1, holdout_family='boolean', n_payloads=30)
    lines = corpus.strip().split('\n')
    assert len(lines) == 30 and not any(l in set(holdout['query']) for l in lines)
    assert len(holdout) == 20 and len(benign_df) == 10
