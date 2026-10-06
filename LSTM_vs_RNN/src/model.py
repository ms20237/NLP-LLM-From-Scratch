"""Sentiment classifier:  ids -> Embedding -> RNN/LSTM -> last hidden state -> Linear -> logit"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from cells import Recurrent


class SentimentRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, hidden_size=128, cell_type="lstm", dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.rnn = Recurrent(cell_type, embed_dim, hidden_size)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, ids, lengths):
        x = self.drop(self.embedding(ids))        # [B, T, E]
        h = self.rnn(x, lengths)                  # [B, H]  (state at last real token)
        return self.fc(self.drop(h)).squeeze(1)   # [B]     (logit; sigmoid > 0.5 -> positive)


def load_pretrained_embeddings(model, itos, emb_dir, freeze=False):
    """Initialise the embedding layer from Project 02 vectors (embeddings.npy + vocab.json).
    Words missing from the Word2Vec vocabulary keep their small random init."""
    emb_dir = Path(emb_dir)
    vectors = np.load(emb_dir / "embeddings.npy")
    w2v_itos = json.loads((emb_dir / "vocab.json").read_text(encoding="utf-8"))
    w2v = {w: i for i, w in enumerate(w2v_itos)}
    if vectors.shape[1] != model.embedding.embedding_dim:
        raise ValueError(f"embedding dim mismatch: model {model.embedding.embedding_dim} vs file {vectors.shape[1]}")
    scale = vectors.std()
    found = 0
    with torch.no_grad():
        model.embedding.weight.normal_(0, scale)
        model.embedding.weight[0].zero_()
        for i, w in enumerate(itos):
            j = w2v.get(w)
            if j is not None:
                model.embedding.weight[i] = torch.from_numpy(vectors[j])
                found += 1
    model.embedding.weight.requires_grad = not freeze
    print(f"pretrained embeddings: {found}/{len(itos)} words found ({'frozen' if freeze else 'fine-tuned'})")
