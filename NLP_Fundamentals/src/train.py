"""Run:  python -m src.train        (from the project root)"""
import csv
import numpy as np
from pathlib import Path
import argparse

from logistic_regression import LogisticRegression
from metrics import (accuracy, 
                     confusion_matrix, 
                     precision_recall_f1,
                     train_test_split)

from vectorizers import CountVectorizer, TfidfVectorizer

DATASET_DIR = "./NLP_Fundamentals/dataset"


def init():
    parser = argparse.ArgumentParser(description="Sentiment analysis from scratch: compares Bag-of-Words and TF-IDF features with a NumPy logistic regression classifier.")
    parser.add_argument("--dataset_path",
                        type=Path,
                        default=DATASET_DIR,
                        help="Folder containing movie_reviews.csv (real dataset, created by "
                            "download_data.py) or toy_reviews.csv (small offline fallback). "
                            "Each CSV needs 'review' and 'label' (positive/negative) columns. "
                            f"Default: {DATASET_DIR}")
    
    return parser.parse_args()


def load_data(path):
    texts, labels = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            texts.append(row["review"])
            labels.append(1 if row["label"] == "positive" else 0)
    return texts, np.array(labels)


KW = dict(min_df=3, max_features=5000)   # keep dense matrices small


def evaluate(name, vectorizer, X_tr_txt, y_tr, X_te_txt, y_te):
    Xtr = vectorizer.fit_transform(X_tr_txt)      # fit on TRAIN only (no leakage)
    Xte = vectorizer.transform(X_te_txt)
    clf = LogisticRegression(lr=5.0, n_iters=500, l2=0.001).fit(Xtr, y_tr)
    pred = clf.predict(Xte)
    p, r, f1 = precision_recall_f1(y_te, pred)
    print(f"{name:<28} vocab={Xtr.shape[1]:<4} acc={accuracy(y_te, pred):.3f} "
          f"P={p:.3f} R={r:.3f} F1={f1:.3f}")
    return vectorizer, clf, pred


def main(dataset_path: str):
    dataset_path = Path(dataset_path)
    big, toy = dataset_path / "movie_reviews.csv", dataset_path / "toy_reviews.csv"
    data = big if big.exists() else toy             # run `python -m src.download_data` for BIG

    texts, y = load_data(data)
    print(f"dataset: {data.name} ({len(texts)} reviews)")
    if data == toy:
        print("(tiny toy data -> expect ~chance accuracy; run "
              "`python -m src.download_data` for the real dataset)")
    X_tr, y_tr, X_te, y_te = train_test_split(texts, y, test_size=0.25)
    print(f"train={len(X_tr)}  test={len(X_te)}\n")

    print("== Experiments ==")
    evaluate("BoW  (1-gram)",  CountVectorizer(**KW), X_tr, y_tr, X_te, y_te)
    evaluate("BoW  (1-2gram)", CountVectorizer(ngram_range=(1, 2), **KW), X_tr, y_tr, X_te, y_te)
    evaluate("TF-IDF (1-gram)", TfidfVectorizer(**KW), X_tr, y_tr, X_te, y_te)
    vec, clf, pred = evaluate("TF-IDF (1-2gram)",
                              TfidfVectorizer(ngram_range=(1, 2), **KW),
                              X_tr, y_tr, X_te, y_te)

    print("\nConfusion matrix [[TN FP] [FN TP]] for TF-IDF (1-2gram):")
    print(confusion_matrix(y_te, pred))

    # Interpretability: which terms push the prediction the most?
    order = np.argsort(clf.w_)
    print("\nMost NEGATIVE terms:", [vec.terms_[i] for i in order[:8]])
    print("Most POSITIVE terms:", [vec.terms_[i] for i in order[::-1][:8]])

    print("\n== Try your own sentences ==")
    samples = [
        "I loved this movie, absolutely brilliant",
        "This was a terrible waste of time",
        "The film was not good",
        "It was not boring at all",
    ]
    probs = clf.predict_proba(vec.transform(samples))
    for s, p in zip(samples, probs):
        print(f"{p:.2f} {'positive' if p >= .5 else 'negative'}  <- {s}")

    # Optional sanity check against scikit-learn
    try:
        from sklearn.linear_model import LogisticRegression as SkLR
        from sklearn.feature_extraction.text import TfidfVectorizer as SkTfidf
        from .preprocessing import tokenize
        from .vectorizers import make_ngrams
        sk_vec = SkTfidf(analyzer=lambda t: make_ngrams(tokenize(t), (1, 2)),
                         min_df=3, max_features=5000)
        sk = SkLR().fit(sk_vec.fit_transform(X_tr), y_tr)
        acc = sk.score(sk_vec.transform(X_te), y_te)
        print(f"\n[sanity] scikit-learn TF-IDF+LogReg accuracy: {acc:.3f}")
    except ImportError:
        pass


if __name__ == "__main__":
    args = init()
    main(args.dataset_path)
