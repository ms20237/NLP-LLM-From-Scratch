"""Text -> padded integer sequences.

    review -> tokens -> ids (<unk> for rare words) -> truncate / right-pad to max_len
Special ids:  0 = <pad>,  1 = <unk>
"""
import re
from collections import Counter

import numpy as np

PAD, UNK = 0, 1
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|[!?]")


def tokenize(text: str) -> list[str]:
    """Lowercase; keep words (with inner apostrophes) and '!' '?'.
    Unlike Project 01 we keep stopwords and negations - the LSTM reads the whole sentence."""
    return _TOKEN.findall(text.lower())


class Vocabulary:
    def __init__(self, min_count: int = 3):
        self.min_count = min_count

    def build(self, texts):
        counts = Counter(w for t in texts for w in tokenize(t))
        words = sorted((w for w, c in counts.items() if c >= self.min_count),
                       key=lambda w: (-counts[w], w))
        self.itos = ["<pad>", "<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        return self

    def __len__(self):
        return len(self.itos)

    def encode(self, text, max_len, truncate="head"):
        ids = [self.stoi.get(w, UNK) for w in tokenize(text)]
        if len(ids) > max_len:
            ids = ids[:max_len] if truncate == "head" else ids[-max_len:]
        return ids

    def encode_batch(self, texts, max_len, truncate="head"):
        """-> (ids [N, max_len] right-padded with 0, lengths [N])"""
        seqs = [self.encode(t, max_len, truncate) or [UNK] for t in texts]   # never empty
        lengths = np.array([len(s) for s in seqs], dtype=np.int64)
        ids = np.zeros((len(seqs), max_len), dtype=np.int64)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = s
        return ids, lengths
