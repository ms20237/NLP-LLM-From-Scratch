"""
TF-IDF implemented by hand in NumPy, checked against sklearn's TfidfVectorizer.

Formulas (these match sklearn's defaults: smooth_idf=True, norm='l2'):
    tf(t, d)   = number of times term t appears in document d (raw count)
    idf(t)     = ln((1 + N) / (1 + df(t))) + 1       N = #documents, df = #documents containing t
    tfidf(t,d) = tf(t, d) * idf(t)
    each document vector is then divided by its L2 norm
"""
import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

CORPUS = [
    "I love this movie",
    "I hate this movie",
    "This movie was not good",
    "What a great and wonderful film",
    "The film was boring and bad",
]


def tokenize(text):
    # Same rule as sklearn's default token_pattern: words of 2+ characters, lowercased.
    return re.findall(r"(?u)\b\w\w+\b", text.lower())


class MyTfidf:
    def fit(self, docs):
        tokens = [tokenize(d) for d in docs]
        self.vocab_ = {w: i for i, w in enumerate(sorted({w for t in tokens for w in t}))}
        n_docs = len(docs)
        df = np.zeros(len(self.vocab_))
        for t in tokens:
            for w in set(t):
                df[self.vocab_[w]] += 1
        self.idf_ = np.log((1 + n_docs) / (1 + df)) + 1
        return self

    def transform(self, docs):
        X = np.zeros((len(docs), len(self.vocab_)))
        for i, d in enumerate(docs):
            for w in tokenize(d):
                if w in self.vocab_:                    # unseen words are ignored
                    X[i, self.vocab_[w]] += 1           # term frequency
        X *= self.idf_                                  # multiply by idf
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.where(norms == 0, 1, norms)       # L2-normalise each row

    def fit_transform(self, docs):
        return self.fit(docs).transform(docs)


if __name__ == "__main__":
    mine = MyTfidf()
    X_mine = mine.fit_transform(CORPUS)

    sk = TfidfVectorizer()
    X_sk = sk.fit_transform(CORPUS).toarray()

    same_vocab = list(sk.get_feature_names_out()) == sorted(mine.vocab_, key=mine.vocab_.get)
    print("Vocabulary identical:", same_vocab)
    print("Max abs difference vs sklearn:", np.abs(X_mine - X_sk).max())
    assert same_vocab and np.allclose(X_mine, X_sk), "Mismatch with sklearn!"
    print("MATCH: from-scratch TF-IDF equals sklearn TfidfVectorizer\n")

    # Show the IDF values: rare words score higher, common words lower.
    words = sorted(mine.vocab_, key=mine.vocab_.get)
    print("IDF values (highest = rarest):")
    for w, v in sorted(zip(words, mine.idf_), key=lambda x: -x[1])[:5]:
        print(f"  {w:10s} {v:.3f}")
    print("IDF values (lowest = most common):")
    for w, v in sorted(zip(words, mine.idf_), key=lambda x: x[1])[:5]:
        print(f"  {w:10s} {v:.3f}")

    # Bag-of-Words for comparison
    cv = CountVectorizer()
    cv.fit(CORPUS)
    counts = cv.transform([CORPUS[0]]).toarray()[0]
    print("\nBag-of-Words counts for sentence 1:",
          {w: int(c) for w, c in zip(cv.get_feature_names_out(), counts) if c})