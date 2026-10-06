import numpy as np
import torch
import torch.nn as nn

from cells import LSTMCell, Recurrent, RNNCell
from metrics import split_indices
from model import SentimentRNN
from vocab import PAD, UNK, Vocabulary, tokenize


def test_tokenize_keeps_negations_and_punctuation():
    assert tokenize("It wasn't good!") == ["it", "wasn't", "good", "!"]


def test_vocab_encode_pad_and_truncate():
    v = Vocabulary(min_count=1).build(["a b c", "a b"])
    ids, lens = v.encode_batch(["a b c a b c", "a", "zzz"], max_len=4)
    assert ids.shape == (3, 4) and lens.tolist() == [4, 1, 1]
    assert ids[1, 1:].tolist() == [PAD] * 3 and ids[2, 0] == UNK
    ids_tail, _ = v.encode_batch(["a a b c"], max_len=2, truncate="tail")
    assert ids_tail[0].tolist() == [v.stoi["b"], v.stoi["c"]]


def test_lstm_cell_matches_torch_lstmcell():
    torch.manual_seed(0)
    mine, ref = LSTMCell(5, 7), nn.LSTMCell(5, 7)
    with torch.no_grad():                                   # same gate order: i, f, g, o
        ref.weight_ih.copy_(mine.W_ih.T); ref.weight_hh.copy_(mine.W_hh.T)
        ref.bias_ih.copy_(mine.b); ref.bias_hh.zero_()
    x, h, c = torch.randn(3, 5), torch.randn(3, 7), torch.randn(3, 7)
    h1, c1 = mine.step(mine.project(x), h, c)
    h2, c2 = ref(x, (h, c))
    assert torch.allclose(h1, h2, atol=1e-6) and torch.allclose(c1, c2, atol=1e-6)


def test_lstm_sequence_matches_torch_lstm():
    torch.manual_seed(1)
    mine, ref = Recurrent("lstm", 4, 6), nn.LSTM(4, 6, batch_first=True)
    with torch.no_grad():
        ref.weight_ih_l0.copy_(mine.cell.W_ih.T); ref.weight_hh_l0.copy_(mine.cell.W_hh.T)
        ref.bias_ih_l0.copy_(mine.cell.b); ref.bias_hh_l0.zero_()
    x = torch.randn(2, 9, 4)
    h_mine = mine(x, torch.tensor([9, 9]))
    _, (h_ref, _) = ref(x)
    assert torch.allclose(h_mine, h_ref[0], atol=1e-5)


def test_forget_bias_initialised_to_one():
    cell = LSTMCell(3, 4)
    assert torch.all(cell.b[4:8] == 1) and torch.all(cell.b[:4] == 0)


def test_padding_is_ignored():
    torch.manual_seed(2)
    for kind in ("rnn", "lstm"):
        r = Recurrent(kind, 3, 5)
        x = torch.randn(1, 4, 3)
        padded = torch.cat([x, torch.randn(1, 6, 3)], dim=1)       # garbage after the real tokens
        assert torch.allclose(r(x, torch.tensor([4])), r(padded, torch.tensor([4])), atol=1e-6)


def test_model_output_shape_and_learns_a_trivial_task():
    torch.manual_seed(0)
    model = SentimentRNN(vocab_size=6, embed_dim=8, hidden_size=16, cell_type="lstm", dropout=0.0)
    # label = 1 iff the FIRST token is id 2 (needs memory across the sequence)
    ids = torch.randint(3, 6, (64, 8)); first = torch.randint(0, 2, (64,)) + 2
    ids[:, 0] = first
    y = (first == 2).float(); lengths = torch.full((64,), 8)
    assert model(ids, lengths).shape == (64,)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(150):
        loss = nn.functional.binary_cross_entropy_with_logits(model(ids, lengths), y)
        opt.zero_grad(); loss.backward(); opt.step()
    acc = ((model(ids, lengths) > 0).float() == y).float().mean().item()
    assert acc > 0.95


def test_lstm_keeps_more_gradient_than_rnn():
    from gradient_flow import grad_norms
    rnn = np.mean([grad_norms("rnn", 60, 32, 16, s)[0] for s in range(5)])
    lstm = np.mean([grad_norms("lstm", 60, 32, 16, s)[0] for s in range(5)])
    assert lstm > 100 * rnn            # gradient reaching step 0


def test_split_is_stratified_and_disjoint():
    y = np.array([0] * 50 + [1] * 50)
    tr, va, te = split_indices(y, 0.2, 0.2, seed=0)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    assert y[te].mean() == 0.5 and len(tr) + len(va) + len(te) == 100
