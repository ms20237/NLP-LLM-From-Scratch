"""
Run the Project 1 experiments and write results.csv + REPORT.md.

Experiments: Bag-of-Words vs TF-IDF, unigrams vs bigrams, with/without stop words,
and a sweep over the regularisation strength C. Every configuration uses the same
stratified 80/20 split, and vectorizers are fit on the training portion only.

Usage:  python run_experiments.py --csv "IMDB Dataset.csv"

"""
import argparse
import os
import re
from datetime import date

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

PROBES = [
    "I really enjoyed this movie.",
    "What a boring, terrible waste of time.",
    "This movie was not good at all.",
    "It was not bad, actually quite great.",
]
DATASET_PATH = './NLP_Fundamentals/dataset/IMDB Dataset.csv'
OUTPUT_PATH = './NLP_Fundamentals/output'


def init():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", 
                        default=DATASET_PATH,
                        help="Path to the IMDB CSV (columns: review, sentiment).")
    
    parser.add_argument("--output_path", 
                        default=OUTPUT_PATH,
                        help="Directory to write results.csv.")

    return parser.parse_args()


def clean(text):
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def make_configs():
    base = dict(vec="tfidf", ngram=(1, 2), stop=True, C=1.0)
    configs = [
        dict(name="BoW, unigrams, stop words removed", **{**base, "vec": "bow", "ngram": (1, 1)}),
        dict(name="TF-IDF, unigrams, stop words removed", **{**base, "ngram": (1, 1)}),
        dict(name="TF-IDF, uni+bigrams, stop words removed (baseline)", **base),
        dict(name="TF-IDF, unigrams, keep stop words", **{**base, "ngram": (1, 1), "stop": False}),
        dict(name="TF-IDF, uni+bigrams, keep stop words", **{**base, "stop": False}),
    ]
    for C in (0.1, 10.0, 100.0):
        configs.append(dict(name=f"Baseline with C={C:g}", **{**base, "C": C}))
    return configs


def build(cfg):
    kw = dict(ngram_range=cfg["ngram"], stop_words="english" if cfg["stop"] else None,
              min_df=2, max_features=50_000)
    vec = CountVectorizer(**kw) if cfg["vec"] == "bow" else TfidfVectorizer(**kw)
    return vec, LogisticRegression(max_iter=2000, C=cfg["C"])


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main(dataset_path: str,
         output_path: str):
    df = pd.read_csv(dataset_path)
    df["label"] = (df["sentiment"] == "positive").astype(int)
    df["clean"] = df["review"].apply(clean)

    X_tr, X_te, y_tr, y_te, raw_tr, raw_te = train_test_split(df["clean"], df["label"], df["review"], test_size=0.2, random_state=42, stratify=df["label"])
    
    n_test = len(y_te)
    print(f"train={len(y_tr)} test={n_test}")

    rows, probe_rows, baseline = [], [], None
    for cfg in make_configs():
        vec, clf = build(cfg)
        Xtr = vec.fit_transform(X_tr)
        Xte = vec.transform(X_te)
        clf.fit(Xtr, y_tr)
        pred = clf.predict(Xte)
        acc, f1 = accuracy_score(y_te, pred), f1_score(y_te, pred)
        rows.append({
            "Experiment": cfg["name"], "Features": Xtr.shape[1],
            "Accuracy": round(acc, 4), "F1": round(f1, 4),
            "Train acc": round(accuracy_score(y_tr, clf.predict(Xtr)), 4),
        })
        probs = clf.predict_proba(vec.transform([clean(p) for p in PROBES]))[:, 1]
        probe_rows.append({"Experiment": cfg["name"],
                           **{f"P{i + 1}": f"{p:.2f}" for i, p in enumerate(probs)}})
        print(f"{acc:.4f}  {cfg['name']}")
        if "(baseline)" in cfg["name"]:
            baseline = (vec, clf, pred)

    res = pd.DataFrame(rows)

    os.makedirs(output_path, exist_ok=True)
    res.to_csv(f"{output_path}/results.csv", index=False)

    # Baseline analysis: top words and failure cases
    vec, clf, pred = baseline
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    top_pos = ", ".join(names[order[-15:]][::-1])
    top_neg = ", ".join(names[order[:15]])

    probs_te = clf.predict_proba(vec.transform(X_te))[:, 1]
    wrong = np.where(pred != y_te.values)[0]

    # most confident mistakes are the most informative failures
    wrong = wrong[np.argsort(-np.abs(probs_te[wrong] - 0.5))][:3]
    failures = []
    for i in wrong:
        txt = re.sub(r"<br\s*/?>", " ", raw_te.iloc[i])
        txt = txt[:350] + ("..." if len(txt) > 350 else "")
        true = "positive" if y_te.iloc[i] == 1 else "negative"
        failures.append(f"**True: {true} | Predicted: {'positive' if pred[i] == 1 else 'negative'} "
                        f"(P(pos)={probs_te[i]:.2f})**\n> {txt}")

    acc = dict(zip(res["Experiment"], res["Accuracy"]))
    a_bow = acc["BoW, unigrams, stop words removed"]
    a_tf = acc["TF-IDF, unigrams, stop words removed"]
    a_base = acc["TF-IDF, uni+bigrams, stop words removed (baseline)"]
    a_uni_keep = acc["TF-IDF, unigrams, keep stop words"]
    a_bi_keep = acc["TF-IDF, uni+bigrams, keep stop words"]
    best = res.loc[res["Accuracy"].idxmax()]
    se = np.sqrt(best["Accuracy"] * (1 - best["Accuracy"]) / n_test)


if __name__ == "__main__":
    args = init()
    main(args.dataset_path,
         args.output_path)