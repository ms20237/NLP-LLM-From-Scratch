"""Query trained embeddings: cosine similarity, nearest neighbours, analogies."""
import json
from pathlib import Path

import numpy as np


def cosine_similarity(u, v) -> float:
    """cos(u, v) = u . v / (|u| |v|)  in [-1, 1]"""
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


class WordVectors:
    def __init__(self, embeddings: np.ndarray, itos: list[str]):
        self.emb, self.itos = embeddings, itos
        self.stoi = {w: i for i, w in enumerate(itos)}
        self.unit = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)

    @classmethod
    def load(cls, model_dir):
        model_dir = Path(model_dir)
        emb = np.load(model_dir / "embeddings.npy")
        itos = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
        return cls(emb, itos)

    def __contains__(self, w):
        return w in self.stoi

    def vector(self, w):
        return self.emb[self.stoi[w]]

    def similarity(self, a, b) -> float:
        return cosine_similarity(self.vector(a), self.vector(b))

    def _nearest(self, query_vec, exclude, topn):
        q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
        sims = self.unit @ q
        out = []
        for i in np.argsort(-sims):
            if self.itos[i] not in exclude:
                out.append((self.itos[i], float(sims[i])))
                if len(out) == topn:
                    break
        return out

    def most_similar(self, word, topn=5):
        return self._nearest(self.vector(word), {word}, topn)

    def analogy(self, a, b, c, topn=3):
        """'a is to b as c is to ?'  ->  nearest to  v(b) - v(a) + v(c)"""
        target = self.unit[self.stoi[b]] - self.unit[self.stoi[a]] + self.unit[self.stoi[c]]
        return self._nearest(target, {a, b, c}, topn)
