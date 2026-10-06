"""Recurrent cells written by hand.  No nn.RNN / nn.LSTM here.

Vanilla RNN            h_t = tanh(W_x x_t + W_h h_{t-1} + b)

LSTM  (all gates look at x_t and h_{t-1}):
    i_t = sigmoid(W_i [x_t, h_{t-1}] + b_i)      input gate   - how much NEW info to write
    f_t = sigmoid(W_f [x_t, h_{t-1}] + b_f)      forget gate  - how much OLD memory to keep
    g_t = tanh   (W_g [x_t, h_{t-1}] + b_g)      candidate    - the new info itself
    o_t = sigmoid(W_o [x_t, h_{t-1}] + b_o)      output gate  - how much memory to expose
    c_t = f_t * c_{t-1} + i_t * g_t              cell state   - the long-term "conveyor belt"
    h_t = o_t * tanh(c_t)                        hidden state - the short-term output

The four gate matrices are stored as ONE matrix of width 4H (one big matmul = faster).
Because  c_t = f_t * c_{t-1} + ...  gradients flow back through c with only an
element-wise multiplication by f_t (no repeated tanh / weight matrix) - this is why
LSTMs resist the vanishing-gradient problem that plagues vanilla RNNs.
"""
import math

import torch
import torch.nn as nn


class RNNCell(nn.Module):
    n_gates = 1

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_ih = nn.Parameter(torch.empty(input_size, hidden_size))
        self.W_hh = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.b = nn.Parameter(torch.zeros(hidden_size))
        bound = 1.0 / math.sqrt(hidden_size)                 # same default as torch.nn.RNN
        for w in (self.W_ih, self.W_hh):
            nn.init.uniform_(w, -bound, bound)

    def project(self, x):
        """Input part of the pre-activation for ALL time steps at once: [B,T,E] -> [B,T,G]."""
        return x @ self.W_ih + self.b

    def step(self, xw_t, h, c):
        return torch.tanh(xw_t + h @ self.W_hh), c


class LSTMCell(nn.Module):
    n_gates = 4

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        H = hidden_size
        self.hidden_size = H
        self.W_ih = nn.Parameter(torch.empty(input_size, 4 * H))   # columns: [i | f | g | o]
        self.W_hh = nn.Parameter(torch.empty(H, 4 * H))
        self.b = nn.Parameter(torch.zeros(4 * H))
        bound = 1.0 / math.sqrt(H)
        for w in (self.W_ih, self.W_hh):
            nn.init.uniform_(w, -bound, bound)
        with torch.no_grad():
            self.b[H:2 * H] = 1.0     # forget-gate bias = 1: start by REMEMBERING (Jozefowicz et al. 2015)

    def project(self, x):
        return x @ self.W_ih + self.b

    def step(self, xw_t, h, c):
        gates = xw_t + h @ self.W_hh                     # [B, 4H]
        i, f, g, o = gates.chunk(4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


CELLS = {"rnn": RNNCell, "lstm": LSTMCell}


class Recurrent(nn.Module):
    """Unrolls a cell over time. Right-padded batches are handled with a mask: after a
    sequence ends its state is frozen, so the final state is the state at the last REAL token."""

    def __init__(self, cell_type: str, input_size: int, hidden_size: int):
        super().__init__()
        self.cell = CELLS[cell_type](input_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x, lengths, return_states=False):
        B, T, _ = x.shape
        xw = self.cell.project(x)
        h = x.new_zeros(B, self.hidden_size)
        c = x.new_zeros(B, self.hidden_size)
        mask = (torch.arange(T, device=x.device)[None, :] < lengths[:, None]).to(x.dtype)  # [B,T]
        states = []
        for t in range(T):
            h_new, c_new = self.cell.step(xw[:, t], h, c)
            m = mask[:, t:t + 1]
            h = m * h_new + (1 - m) * h
            c = m * c_new + (1 - m) * c
            if return_states:
                states.append(h)
        return (h, states) if return_states else h
