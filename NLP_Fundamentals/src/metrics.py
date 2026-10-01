"""Evaluation helpers + a stratified train/test split, from scratch."""
import numpy as np


def train_test_split(texts, labels, test_size=0.25, seed=42):
    """Stratified: each class is split with the same ratio."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    train_idx, test_idx = [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.where(labels == c)[0])
        n_test = int(round(len(idx) * test_size))
        test_idx += idx[:n_test].tolist()
        train_idx += idx[n_test:].tolist()
    rng.shuffle(train_idx); rng.shuffle(test_idx)
    pick = lambda ids: ([texts[i] for i in ids], labels[ids])
    return (*pick(train_idx), *pick(test_idx))


def confusion_matrix(y_true, y_pred):
    """[[TN, FP], [FN, TP]]"""
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return np.array([[tn, fp], [fn, tp]])


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def precision_recall_f1(y_true, y_pred):
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
