"""Why LSTM?  Measure how much gradient reaches EARLY time steps.

We feed a random sequence of T steps, take the loss at the LAST step only, and measure
||dLoss / dh_t|| for every earlier step t.  If it shrinks exponentially as we go back in
time, the model cannot learn long-range dependencies (vanishing gradients).

    python gradient_flow.py --steps 100 --plot ../runs/gradient_flow.png
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from cells import Recurrent

ROOT = Path(__file__).resolve().parent.parent


def init():
    parser = argparse.ArgumentParser(description="Compare gradient flow through time in a vanilla RNN vs an LSTM.")
    parser.add_argument("--steps", 
                        type=int, 
                        default=100, 
                        help="Sequence length T.")
    
    parser.add_argument("--hidden", 
                        type=int, 
                        default=64, 
                        help="Hidden size.")

    parser.add_argument("--embed_dim", 
                        type=int, 
                        default=32, 
                        help="Input size.")

    parser.add_argument("--trials", 
                        type=int, 
                        default=20, 
                        help="Random models/inputs to average over.")

    parser.add_argument("--plot", 
                        type=Path, 
                        default=None, 
                        help="Save the plot (log scale) to this PNG.")

    parser.add_argument("--seed", 
                        type=int, 
                        default=0, 
                        help="Random seed.")

    return parser.parse_args()


def grad_norms(cell_type, T, hidden, embed, seed):
    torch.manual_seed(seed)
    rnn = Recurrent(cell_type, embed, hidden)
    x = torch.randn(1, T, embed)
    h, states = rnn(x, torch.tensor([T]), return_states=True)
    for s in states:
        s.retain_grad()
    h.pow(2).sum().backward()                      # loss depends on the LAST state only
    return np.array([s.grad.norm().item() for s in states])   # index t = 0..T-1


def run(args):
    res = {}
    for cell in ("rnn", "lstm"):
        res[cell] = np.mean([grad_norms(cell, args.steps, args.hidden, args.embed_dim, args.seed + k)
                             for k in range(args.trials)], axis=0)

    T = args.steps
    print(f"gradient norm at a step that is `lag` steps before the loss (T={T}, mean of {args.trials} runs)")
    print(f"{'lag':>5} {'RNN':>12} {'LSTM':>12} {'LSTM/RNN':>10}")
    for lag in (0, 1, 5, 10, 25, 50, T - 1):
        if lag < T:
            r, l = res["rnn"][T - 1 - lag], res["lstm"][T - 1 - lag]
            ratio = f"{l / r:10.1e}" if r > 0 else f"{'inf':>10}"      # RNN gradient may underflow to 0
            print(f"{lag:>5} {r:12.3e} {l:12.3e} {ratio}")

    if args.plot:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        lags = np.arange(T)[::-1]
        plt.figure(figsize=(7, 4.5))
        plt.semilogy(lags, res["rnn"], label="vanilla RNN")
        plt.semilogy(lags, res["lstm"], label="LSTM")
        plt.xlabel("steps back from the loss"); plt.ylabel("||dL/dh_t||  (log scale)")
        plt.title("Gradient flow through time"); plt.legend(); plt.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(args.plot, dpi=130)
        print(f"saved plot -> {args.plot}")


if __name__ == "__main__":
    args = init()
    run(args)
