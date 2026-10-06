"""Stratified train/val/test split and classification metrics, from scratch."""
import numpy as np


def split_indices(labels, val_size=0.15, test_size=0.15, seed=42):
    """Stratified split -> (train_idx, val_idx, test_idx)."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    tr, va, te = [], [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.where(labels == c)[0])
        n_te, n_va = int(round(len(idx) * test_size)), int(round(len(idx) * val_size))
        te += idx[:n_te].tolist()
        va += idx[n_te:n_te + n_va].tolist()
        tr += idx[n_te + n_va:].tolist()
    for a in (tr, va, te):
        rng.shuffle(a)
    return np.array(tr), np.array(va), np.array(te)


def confusion_matrix(y_true, y_pred):
    """[[TN, FP], [FN, TP]]"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return np.array([[np.sum((y_true == 0) & (y_pred == 0)), np.sum((y_true == 0) & (y_pred == 1))],
                     [np.sum((y_true == 1) & (y_pred == 0)), np.sum((y_true == 1) & (y_pred == 1))]])


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def precision_recall_f1(y_true, y_pred):
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)
