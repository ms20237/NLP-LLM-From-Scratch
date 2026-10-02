"""Step 3: Skip-Gram with Negative Sampling (SGNS), written by hand in PyTorch.

Two embedding tables:  V (input / 'center' vectors)  and  U (output / 'context' vectors).

For a true pair (c, o) and k noise words n_1..n_k the loss is

    L = - log sigma(u_o . v_c)  -  sum_i log sigma(- u_ni . v_c)

i.e. push the dot product of real pairs up and of random pairs down.
(Full softmax over the whole vocabulary would need V dot-products per step; this needs k+1.)
After training, V[word] is the word vector.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SkipGramNS(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 100):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, dim, sparse=True)    # V
        self.out_embed = nn.Embedding(vocab_size, dim, sparse=True)   # U
        nn.init.uniform_(self.in_embed.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.out_embed.weight)

    def forward(self, center, context, negatives):
        """center, context: [B]   negatives: [B, K]   ->   scalar loss"""
        v = self.in_embed(center)                                   # [B, D]
        u_pos = self.out_embed(context)                             # [B, D]
        u_neg = self.out_embed(negatives)                           # [B, K, D]

        pos_score = (v * u_pos).sum(dim=1)                          # [B]
        neg_score = torch.bmm(u_neg, v.unsqueeze(2)).squeeze(2)     # [B, K]

        loss = -(F.logsigmoid(pos_score) + F.logsigmoid(-neg_score).sum(dim=1))
        return loss.mean()

    @torch.no_grad()
    def vectors(self):
        return self.in_embed.weight.detach().cpu().numpy()
