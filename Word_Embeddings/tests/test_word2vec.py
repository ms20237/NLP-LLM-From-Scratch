import numpy as np
import torch

from dataset import NegativeSampler, generate_pairs, subsample
from model import SkipGramNS
from vocab import Vocabulary, tokenize
from wordvectors import WordVectors, cosine_similarity


def test_tokenize():
    assert tokenize("The King's army, don't stop!") == ["the", "king", "army", "don't", "stop"]


def test_vocab_orders_by_frequency_and_filters():
    v = Vocabulary(min_count=2).build([["a", "b", "a"], ["a", "b", "c"]])
    assert v.itos == ["a", "b"] and v.counts.tolist() == [3, 2]
    toks, sids = v.encode([["a", "c", "b"]])          # 'c' is OOV -> dropped
    assert toks.tolist() == [0, 1]


def test_keep_probabilities_drop_frequent_words():
    v = Vocabulary(min_count=1).build([["the"] * 1000 + ["rare"] * 5])
    kp = v.keep_probabilities(t=1e-3)
    assert kp[v.stoi["the"]] < kp[v.stoi["rare"]] <= 1.0


def test_pairs_window1_exact_and_respect_sentences():
    rng = np.random.default_rng(0)
    tokens, sids = np.array([0, 1, 2, 3]), np.array([0, 0, 1, 1])   # two sentences: [0 1] [2 3]
    c, o = generate_pairs(tokens, sids, window=1, rng=rng, dynamic=False)
    got = set(zip(c.tolist(), o.tolist()))
    assert got == {(0, 1), (1, 0), (2, 3), (3, 2)}                   # nothing crosses 1|2


def test_pairs_window2_count():
    rng = np.random.default_rng(0)
    tokens, sids = np.arange(5), np.zeros(5, dtype=int)
    c, o = generate_pairs(tokens, sids, window=2, rng=rng, dynamic=False)
    assert len(c) == 2 * (4 + 3)                                     # offsets 1 and 2, both directions


def test_negative_sampler_follows_distribution():
    s = NegativeSampler(np.array([1000.0, 1.0]))
    draws = s.sample(2000, 5)
    assert draws.shape == (2000, 5) and (draws == 0).float().mean() > 0.9


def test_loss_decreases_and_clusters_form():
    # two clusters of words that only co-occur with their own cluster
    sents = [["cat", "dog", "pet", "fur"], ["dog", "cat", "fur", "pet"]] * 200 + \
            [["car", "road", "wheel", "engine"], ["road", "car", "engine", "wheel"]] * 200
    v = Vocabulary(1).build(sents)
    tokens, sids = v.encode(sents)
    rng = np.random.default_rng(0); torch.manual_seed(0)
    model = SkipGramNS(len(v), dim=16)
    opt = torch.optim.SparseAdam(model.parameters(), lr=0.02)
    sampler = NegativeSampler(v.counts)
    c, o = generate_pairs(tokens, sids, 3, rng)
    c, o = torch.from_numpy(c), torch.from_numpy(o)
    losses = []
    for epoch in range(8):
        perm = torch.randperm(len(c))
        for i in range(0, len(c), 256):
            idx = perm[i:i + 256]
            loss = model(c[idx], o[idx], sampler.sample(len(idx), 5))
            opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    wv = WordVectors(model.vectors(), v.itos)
    assert wv.similarity("cat", "dog") > wv.similarity("cat", "car")


def test_cosine_similarity():
    assert np.isclose(cosine_similarity(np.array([1., 0]), np.array([2., 0])), 1.0)
    assert np.isclose(cosine_similarity(np.array([1., 0]), np.array([0., 3])), 0.0)
