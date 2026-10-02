"""Step 2: build (center, context) training pairs and sample negatives."""
import numpy as np
import torch


def subsample(tokens, sids, keep_prob, rng):
    """Randomly drop frequent words (re-done every epoch)."""
    mask = rng.random(len(tokens)) < keep_prob[tokens]
    return tokens[mask], sids[mask]


def generate_pairs(tokens, sids, window, rng, dynamic=True):
    """All (center, context) pairs within `window` words, inside the same sentence.

    dynamic=True: every center word uses a random window size in [1, window]
    (as in the original word2vec) so closer words are sampled more often.
    Fully vectorised: for each offset o we pair token[i] with token[i+o] in both directions.
    """
    n = len(tokens)
    if n < 2:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    w = rng.integers(1, window + 1, size=n) if dynamic else np.full(n, window)

    centers, contexts = [], []
    for off in range(1, min(window, n - 1) + 1):
        same = sids[:-off] == sids[off:]                  # stay inside the sentence
        m = same & (w[:-off] >= off)                       # center = i,       context = i+off
        centers.append(tokens[:-off][m]);  contexts.append(tokens[off:][m])
        m = same & (w[off:] >= off)                        # center = i+off,   context = i
        centers.append(tokens[off:][m]);   contexts.append(tokens[:-off][m])
    return np.concatenate(centers), np.concatenate(contexts)


class NegativeSampler:
    """Draw 'noise' words from the unigram distribution raised to the 3/4 power,
    which samples rare words a bit more often than their raw frequency would."""

    def __init__(self, counts, power=0.75):
        p = np.asarray(counts, dtype=np.float64) ** power
        self.probs = torch.tensor(p / p.sum(), dtype=torch.float)

    def sample(self, batch_size: int, k: int) -> torch.Tensor:
        return torch.multinomial(self.probs, batch_size * k, replacement=True).view(batch_size, k)
