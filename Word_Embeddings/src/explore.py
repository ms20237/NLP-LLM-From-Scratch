"""Explore trained word vectors.

    python explore.py                      # default similarity / neighbours / analogy report
    python explore.py --words good movie   # nearest neighbours of your own words
    python explore.py --plot words.png     # 2-D PCA map of a few word groups
"""
import argparse
import numpy as np
from pathlib import Path
from wordvectors import WordVectors

ROOT = Path(__file__).resolve().parent.parent
PAIRS = [("king", "queen"), ("man", "woman"), ("cat", "dog"), ("cat", "car"),
         ("good", "great"), ("good", "bad"), ("city", "town"), ("city", "banana")]
NEIGHBOURS = ["king", "city", "president", "good", "money", "school", "water", "war"]
ANALOGIES = [("man", "woman", "king"), ("paris", "france", "london"), ("good", "better", "bad"),
             ("he", "she", "his")]
GROUPS = {
    "people": ["man", "woman", "boy", "girl", "king", "queen", "father", "mother"],
    "places": ["city", "town", "country", "state", "world", "house", "school", "church"],
    "time":   ["day", "year", "week", "month", "morning", "night", "hour", "time"],
    "adj":    ["good", "great", "bad", "terrible", "big", "small", "old", "young"],
}


def init():
    parser = argparse.ArgumentParser(description="Inspect trained Word2Vec vectors: similarities, neighbours, analogies, PCA plot.")
    parser.add_argument("--model_dir", 
                        type=Path, 
                        default=ROOT / "runs" / "w2v",
                        help="Folder with embeddings.npy and vocab.json (output of train.py).")
    
    parser.add_argument("--words", 
                        nargs="*", 
                        default=None, 
                        help="Show nearest neighbours of these words only.")
    
    parser.add_argument("--topn", 
                        type=int, 
                        default=5, 
                        help="Number of neighbours to show.")
    
    parser.add_argument("--plot", 
                        type=Path, 
                        default=None, 
                        help="Save a 2-D PCA scatter plot of word groups to this PNG.")
    
    return parser.parse_args()


def pca_2d(X):
    """Project to 2-D with PCA via SVD (no scikit-learn)."""
    Xc = X - X.mean(axis=0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ vt[:2].T


def plot(wv, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    words, labels = [], []
    for g, ws in GROUPS.items():
        for w in ws:
            if w in wv:
                words.append(w); labels.append(g)
    xy = pca_2d(np.stack([wv.unit[wv.stoi[w]] for w in words]))
    fig, ax = plt.subplots(figsize=(9, 7))
    for g in GROUPS:
        pts = [i for i, l in enumerate(labels) if l == g]
        ax.scatter(xy[pts, 0], xy[pts, 1], label=g, s=60)
        for i in pts:
            ax.annotate(words[i], xy[i], xytext=(4, 4), textcoords="offset points")
    ax.legend(); ax.set_title("Word2Vec (Skip-Gram) - PCA projection")
    fig.tight_layout(); fig.savefig(path, dpi=130)
    print(f"saved plot -> {path}")


def run(model_dir: Path,
        words: str,
        topn: int,
        plot: Path):
    wv = WordVectors.load(model_dir)
    print(f"loaded {len(wv.itos):,} words, dim={wv.emb.shape[1]}\n")

    if words:
        for w in words:
            print(f"{w:>12}:", ", ".join(f"{n}({s:.2f})" for n, s in wv.most_similar(w, topn))
                  if w in wv else "not in vocabulary")
    else:
        print("== Cosine similarity ==")
        for a, b in PAIRS:
            print(f"  sim({a}, {b}) = {wv.similarity(a, b):+.3f}" if a in wv and b in wv
                  else f"  sim({a}, {b}) = (word not in vocabulary)")
        print("\n== Nearest neighbours ==")
        for w in NEIGHBOURS:
            if w in wv:
                print(f"  {w:>10}:", ", ".join(f"{n}({s:.2f})" for n, s in wv.most_similar(w, topn)))
        print("\n== Analogies  (a : b :: c : ?) ==")
        for a, b, c in ANALOGIES:
            if all(w in wv for w in (a, b, c)):
                print(f"  {a} : {b} :: {c} : ?  ->", ", ".join(f"{n}({s:.2f})" for n, s in wv.analogy(a, b, c)))
    if plot:
        plot(wv, plot)


if __name__ == "__main__":
    args = init()
    run(args.model_dir,
        args.words,
        args.topn,
        args.plot)
