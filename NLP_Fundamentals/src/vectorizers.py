"""Step 2: turn token lists into numbers.

Bag of Words:  X[i, j] = how many times term j appears in document i
TF-IDF:        X[i, j] = tf(i, j) * idf(j)   (then L2-normalised per row)

    idf(t) = ln( (1 + N) / (1 + df(t)) ) + 1       # "smooth" idf
"""
from collections import Counter

import numpy as np

from .preprocessing import tokenize


def make_ngrams(tokens: list[str], ngram_range=(1, 1)) -> list[str]:
    """['not','good'] with (1,2) -> ['not','good','not good']"""
    lo, hi = ngram_range
    out = []
    for n in range(lo, hi + 1):
        out.extend(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return out


class CountVectorizer:
    """Bag-of-Words from scratch."""

    def __init__(self, ngram_range=(1, 1), min_df=1, max_features=None,
                 remove_stopwords=True):
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_features = max_features
        self.remove_stopwords = remove_stopwords

    def analyze(self, text: str) -> list[str]:
        tokens = tokenize(text, self.remove_stopwords)
        return make_ngrams(tokens, self.ngram_range)

    def fit(self, texts):
        # document frequency: in how many documents does each term appear?
        df = Counter()
        for t in texts:
            df.update(set(self.analyze(t)))

        terms = [t for t, c in df.items() if c >= self.min_df]
        if self.max_features:
            terms = sorted(terms, key=lambda t: (-df[t], t))[: self.max_features]
        terms = sorted(terms)

        self.vocabulary_ = {t: i for i, t in enumerate(terms)}   # term -> column
        self.terms_ = terms                                      # column -> term
        self.document_freq_ = np.array([df[t] for t in terms], dtype=float)
        self.n_docs_ = len(texts)
        return self

    def transform(self, texts) -> np.ndarray:
        X = np.zeros((len(texts), len(self.vocabulary_)))
        for i, text in enumerate(texts):
            for term, count in Counter(self.analyze(text)).items():
                j = self.vocabulary_.get(term)       # unseen words are ignored
                if j is not None:
                    X[i, j] = count
        return X

    def fit_transform(self, texts) -> np.ndarray:
        return self.fit(texts).transform(texts)


class TfidfVectorizer(CountVectorizer):
    """TF-IDF from scratch (same formula as scikit-learn's defaults)."""

    def fit(self, texts):
        super().fit(texts)
        self.idf_ = np.log((1 + self.n_docs_) / (1 + self.document_freq_)) + 1
        return self

    def transform(self, texts) -> np.ndarray:
        X = super().transform(texts) * self.idf_
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0                      # avoid divide-by-zero
        return X / norms
