"""Train an RNN / LSTM sentiment classifier (cells written from scratch).

Examples:
    python download_data.py
    python train.py --cell lstm
    python train.py --cell rnn
    python train.py --cell lstm --embeddings ../../02_Word_Embeddings/runs/w2v
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from metrics import accuracy, confusion_matrix, precision_recall_f1, split_indices
from model import SentimentRNN, load_pretrained_embeddings
from vocab import Vocabulary

ROOT = Path(__file__).resolve().parent.parent

DEMO = ["I loved this movie, the acting was brilliant and the story was moving!",
        "This was a terrible, boring waste of time.",
        "The film was not good at all.",
        "It was not boring, I really enjoyed it."]


def init():
    parser = argparse.ArgumentParser(description="Train a from-scratch RNN or LSTM sentiment classifier on IMDB movie reviews.")

    parser.add_argument("--dataset_path", 
                        type=Path, 
                        default=ROOT / "dataset", 
                        help="Folder containing movie_reviews.csv (created by download_data.py).")

    parser.add_argument("--output_dir", 
                        type=Path, 
                        default=None, 
                        help="Where the model, history and plot are saved (default: runs/<cell>[_w2v]).")

    parser.add_argument("--cell", 
                        choices=["rnn", "lstm"], 
                        default="lstm", 
                        help="Recurrent cell type.")

    parser.add_argument("--embeddings", 
                        type=Path, 
                        default=None, 
                        help="Optional folder with Word2Vec vectors from Project 02 (embeddings.npy + vocab.json).")

    parser.add_argument("--freeze_embeddings", 
                        action="store_true",
                        help="Do not fine-tune pretrained embeddings.")

    parser.add_argument("--embed_dim", 
                        type=int, 
                        default=100, 
                        help="Embedding size (must match --embeddings).")

    parser.add_argument("--hidden", 
                        type=int, 
                        default=128, 
                        help="Hidden state size.")

    parser.add_argument("--max_len", 
                        type=int, 
                        default=200, 
                        help="Truncate reviews to this many tokens.")

    parser.add_argument("--truncate", 
                        choices=["head", "tail"],
                        default="head", 
                        help="Keep the first or the last max_len tokens of long reviews.")

    parser.add_argument("--min_count", 
                        type=int, 
                        default=3, 
                        help="Words rarer than this (in train) become <unk>.")

    parser.add_argument("--epochs", 
                        type=int, 
                        default=10, 
                        help="Training epochs.")

    parser.add_argument("--batch_size", 
                        type=int, 
                        default=32, 
                        help="Reviews per batch.")

    parser.add_argument("--lr", 
                        type=float, 
                        default=2e-3, 
                        help="Adam learning rate.")

    parser.add_argument("--dropout", 
                        type=float, 
                        default=0.3, 
                        help="Dropout on embeddings and final hidden state.")

    parser.add_argument("--clip", 
                        type=float, 
                        default=1.0, 
                        help="Gradient-norm clipping (stabilises RNN training).")

    parser.add_argument("--seed", 
                        type=int, 
                        default=42, 
                        help="Random seed.")

    return parser.parse_args()


def load_data(path):
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["review"])
            labels.append(1 if row["label"] == "positive" else 0)
    return texts, np.array(labels)


@torch.no_grad()
def predict(model, ids, lengths, batch_size=128):
    model.eval()
    out = []
    for i in range(0, len(ids), batch_size):
        out.append(torch.sigmoid(model(ids[i:i + batch_size], lengths[i:i + batch_size])))
    return torch.cat(out).numpy()


def run(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    name = args.cell + ("_w2v" if args.embeddings else "")
    out_dir = args.output_dir or ROOT / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    data_file = args.dataset_path / "movie_reviews.csv"
    if not data_file.exists():
        raise SystemExit(f"{data_file} not found. Run: python download_data.py")
    texts, y = load_data(data_file)
    tr, va, te = split_indices(y, seed=args.seed)
    print(f"train={len(tr)}  val={len(va)}  test={len(te)}")

    vocab = Vocabulary(args.min_count).build([texts[i] for i in tr])   # train only: no leakage
    enc = lambda idx: vocab.encode_batch([texts[i] for i in idx], args.max_len, args.truncate)
    (Xtr, Ltr), (Xva, Lva), (Xte, Lte) = enc(tr), enc(va), enc(te)
    Xtr, Ltr, Xva, Lva, Xte, Lte = map(torch.from_numpy, (Xtr, Ltr, Xva, Lva, Xte, Lte))
    ytr, yva, yte = torch.from_numpy(y[tr]).float(), y[va], y[te]
    print(f"vocab={len(vocab)}  mean length={Ltr.float().mean():.0f}  (max_len={args.max_len})")

    model = SentimentRNN(len(vocab), args.embed_dim, args.hidden, args.cell, args.dropout)
    if args.embeddings:
        load_pretrained_embeddings(model, vocab.itos, args.embeddings, args.freeze_embeddings)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model: {args.cell.upper()}  trainable params={n_params:,}\n")

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    best_val, best_state, history, t0 = -1.0, None, [], time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.from_numpy(rng.permutation(len(Xtr)))
        total, n = 0.0, 0
        for s in range(0, len(order), args.batch_size):
            idx = order[s:s + args.batch_size]
            loss = loss_fn(model(Xtr[idx], Ltr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            total += loss.item() * len(idx); n += len(idx)

        train_acc = accuracy(ytr.numpy(), predict(model, Xtr, Ltr) >= 0.5)
        val_acc = accuracy(yva, predict(model, Xva, Lva) >= 0.5)
        history.append({"epoch": epoch, "loss": total / n, "train_acc": train_acc, "val_acc": val_acc})
        flag = ""
        if val_acc > best_val:
            best_val, best_state, flag = val_acc, copy.deepcopy(model.state_dict()), "  *best*"
        print(f"epoch {epoch:2d}  loss {total / n:.4f}  train_acc {train_acc:.3f}  val_acc {val_acc:.3f}"
              f"  ({time.time() - t0:.0f}s){flag}")

    model.load_state_dict(best_state)                      # evaluate the best-on-validation epoch
    pred = predict(model, Xte, Lte) >= 0.5
    p, r, f1 = precision_recall_f1(yte, pred)
    print(f"\nTEST ({args.cell.upper()}{' + word2vec' if args.embeddings else ''}):  "
          f"acc={accuracy(yte, pred):.3f}  P={p:.3f}  R={r:.3f}  F1={f1:.3f}")
    print("confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(yte, pred))

    print("\n== Try your own sentences ==")
    ids, lens = vocab.encode_batch(DEMO, args.max_len)
    for s, pr in zip(DEMO, predict(model, torch.from_numpy(ids), torch.from_numpy(lens))):
        print(f"{pr:.2f} {'positive' if pr >= .5 else 'negative'}  <- {s}")

    torch.save({"state_dict": best_state, "itos": vocab.itos, "args": {k: str(v) for k, v in vars(args).items()}},
               out_dir / "model.pt")
    result = {"cell": args.cell, "pretrained": bool(args.embeddings), "best_val_acc": best_val,
              "test_acc": accuracy(yte, pred), "test_f1": f1, "history": history}
    (out_dir / "results.json").write_text(json.dumps(result, indent=2))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ep = [h["epoch"] for h in history]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].plot(ep, [h["loss"] for h in history]); ax[0].set_title("train loss"); ax[0].set_xlabel("epoch")
        ax[1].plot(ep, [h["train_acc"] for h in history], label="train")
        ax[1].plot(ep, [h["val_acc"] for h in history], label="val")
        ax[1].set_title("accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
        fig.tight_layout(); fig.savefig(out_dir / "curves.png", dpi=120)
    except ImportError:
        pass
    print(f"\nsaved -> {out_dir}")


if __name__ == "__main__":
    args = init()
    run(args)
