"""Step 1: text -> integer ids, plus frequent-word subsampling.

    corpus -> sentences of tokens -> Vocabulary (min_count) -> flat id array
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokenize(line: str) -> list[str]:
    """Lowercase, drop possessive 's, keep letters (and inner apostrophes)."""
    line = re.sub(r"'s\b", "", line.lower())
    return _WORD.findall(line)


def read_corpus(paths, max_sentences=None) -> list[list[str]]:
    """Read one or more text files (one sentence per line) -> list of token lists."""
    sentences = []
    for path in paths:
        with open(Path(path), encoding="utf-8") as f:
            for line in f:
                toks = tokenize(line)
                if len(toks) >= 2:                    # need at least a center and a context
                    sentences.append(toks)
                    if max_sentences and len(sentences) >= max_sentences:
                        return sentences
    return sentences


class Vocabulary:
    def __init__(self, min_count: int = 5):
        self.min_count = min_count

    def build(self, sentences):
        counts = Counter(w for s in sentences for w in s)
        items = sorted(((w, c) for w, c in counts.items() if c >= self.min_count),
                       key=lambda x: (-x[1], x[0]))          # most frequent first
        self.itos = [w for w, _ in items]                      # id -> word
        self.stoi = {w: i for i, w in enumerate(self.itos)}    # word -> id
        self.counts = np.array([c for _, c in items], dtype=np.float64)
        return self

    def __len__(self):
        return len(self.itos)

    def encode(self, sentences):
        """Flatten the corpus. Returns (token_ids, sentence_ids); OOV words are dropped.
        sentence_ids lets us avoid building pairs that cross a sentence boundary."""
        tokens, sids = [], []
        for sid, sent in enumerate(sentences):
            for w in sent:
                i = self.stoi.get(w)
                if i is not None:
                    tokens.append(i)
                    sids.append(sid)
        return np.array(tokens, dtype=np.int64), np.array(sids, dtype=np.int64)

    def keep_probabilities(self, t: float = 1e-4) -> np.ndarray:
        """Mikolov et al. subsampling: P(keep w) = (sqrt(f/t) + 1) * t / f, clipped to 1,
        where f = frequency of w. Very frequent words ('the', 'of') are dropped often."""
        f = self.counts / self.counts.sum()
        return np.minimum(1.0, (np.sqrt(f / t) + 1) * t / f)
