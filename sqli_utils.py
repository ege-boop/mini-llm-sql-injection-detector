"""Data helpers and the detector metric for the mini-GPT SQL-injection detector (no torch needed)."""
import numpy as np
import pandas as pd


def split_corpus(text, val_frac=0.1):
    """Contiguous train/validation split of the corpus text."""
    cut = int(len(text) * (1 - val_frac))
    return text[:cut], text[cut:]


def roc_auc(pos, neg, lower_is_positive=True):
    """ROC-AUC = P(a random positive scores 'more positive' than a random negative), ties count 1/2.

    Scores here are language-model surprise (NLL per character): the attack class is the one the model
    was trained on, so *lower* NLL means more attack-like (lower_is_positive=True). Pass
    lower_is_positive=False for scores where higher means more attack-like (e.g. string length).
    NaNs are ignored.
    """
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if lower_is_positive:
        pos, neg = -pos, -neg
    ranks = pd.Series(np.concatenate([pos, neg])).rank(method='average').to_numpy()   # ties get average rank
    n_pos, n_neg = len(pos), len(neg)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def load_pools(data_home='data'):
    """payload_pool.csv: columns `query`, `family`.  benign_pool.csv: columns `query`, `is_sql` (bool)."""
    payloads = pd.read_csv(f'{data_home}/payload_pool.csv', keep_default_na=False)
    benign = pd.read_csv(f'{data_home}/benign_pool.csv', keep_default_na=False)
    return payloads, benign


def build_corpus(payloads, benign, seed, holdout_family, n_payloads=6000):
    """Return (corpus, holdout_df, benign_df).

    corpus: `n_payloads` attack payloads, one per line, with `holdout_family` excluded entirely.
    holdout_df: all payloads of the held-out family (never used for training).
    benign_df: the negative class (shuffled): legitimate SQL (`is_sql` True) and ordinary form input.
    """
    train_pool = payloads[payloads.family != holdout_family]
    sample = train_pool.sample(min(n_payloads, len(train_pool)), random_state=seed)
    corpus = '\n'.join(sample['query'].astype(str)) + '\n'
    holdout_df = payloads[payloads.family == holdout_family].reset_index(drop=True)
    benign_df = benign.sample(frac=1, random_state=seed).reset_index(drop=True)
    return corpus, holdout_df, benign_df
