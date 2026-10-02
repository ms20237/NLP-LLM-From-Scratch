"""Train Word2Vec (Skip-Gram + Negative Sampling) from scratch.

Example:
    python download_data.py --corpus brown movie_reviews
    python train.py --corpus brown movie_reviews --epochs 5
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dataset import NegativeSampler, generate_pairs, subsample
from model import SkipGramNS
from vocab import Vocabulary, read_corpus

ROOT = Path(__file__).resolve().parent.parent


def init():
    parser = argparse.ArgumentParser(description="Train Word2Vec (Skip-Gram with Negative Sampling) from scratch in PyTorch and save the word vectors.")
    parser.add_argument("--dataset_path", 
                        type=Path,
                        default=ROOT / "dataset",
                        help="Folder containing the corpora (<name>.txt, created by download_data.py).")
    
    parser.add_argument("--corpus", nargs="+", 
                        default=["brown"], 
                        help="Corpus names (without .txt) to train on, e.g. brown movie_reviews.")
    
    parser.add_argument("--output_dir", 
                        type=Path, 
                        default=ROOT / "runs" / "w2v",
                        help="Where embeddings.npy, vocab.json and config.json are saved.")
    
    parser.add_argument("--dim", 
                        type=int, 
                        default=100, 
                        help="Embedding dimension.")
    
    parser.add_argument("--window", 
                        type=int, 
                        default=5, 
                        help="Max context window on each side of the center word.")
    
    parser.add_argument("--neg", 
                        type=int, 
                        default=5, 
                        help="Negative samples per positive pair.")

    parser.add_argument("--min_count", 
                        type=int, 
                        default=5,
                        help="Ignore words rarer than this.")

    parser.add_argument("--subsample", 
                        type=float, 
                        default=1e-4, 
                        help="Frequent-word subsampling threshold t (smaller = drop more frequent words; 0 disables).")

    parser.add_argument("--epochs", 
                        type=int, 
                        default=5, 
                        help="Passes over the corpus.")

    parser.add_argument("--batch_size", 
                        type=int, 
                        default=2048, 
                        help="(center, context) pairs per step.")

    parser.add_argument("--lr", 
                        type=float, 
                        default=0.005, 
                        help="Initial SparseAdam learning rate (decays linearly).")

    parser.add_argument("--max_sentences", 
                        type=int, 
                        default=None, 
                        help="Use only the first N sentences (quick tests).")

    parser.add_argument("--seed", 
                        type=int, 
                        default=42, 
                        help="Random seed.")

    return parser.parse_args()


def run(dataset_path: Path, 
        corpus: list, 
        output_dir: Path, 
        dim: int, 
        window: int, 
        neg: int, 
        min_count: int,
        subsample_t: float, 
        epochs: int, 
        batch_size: int, 
        lr: float, 
        max_sentences: int, 
        seed: int):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    paths = [dataset_path / f"{c}.txt" for c in corpus]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"Missing corpus file(s): {missing}\nRun: python download_data.py --corpus {' '.join(corpus)}")

    sentences = read_corpus(paths, max_sentences)
    vocab = Vocabulary(min_count).build(sentences)
    tokens, sids = vocab.encode(sentences)
    print(f"sentences={len(sentences):,}  tokens={len(tokens):,}  vocab={len(vocab):,}")

    keep = vocab.keep_probabilities(subsample) if subsample > 0 else np.ones(len(vocab))
    sampler = NegativeSampler(vocab.counts)
    model = SkipGramNS(len(vocab), dim)
    opt = torch.optim.SparseAdam(model.parameters(), lr=lr)

    # estimate total steps for the linear lr decay
    t, s = subsample(tokens, sids, keep, rng)
    pairs_per_epoch = len(generate_pairs(t, s, window, rng)[0])
    total_steps = max(1, epochs * (pairs_per_epoch // batch_size + 1))
    print(f"~{pairs_per_epoch:,} pairs/epoch, ~{total_steps:,} steps total\n")

    step, history, t0 = 0, [], time.time()
    for epoch in range(1, epochs + 1):
        t, s = subsample(tokens, sids, keep, rng)
        centers, contexts = generate_pairs(t, s, window, rng)
        centers, contexts = torch.from_numpy(centers), torch.from_numpy(contexts)
        order = torch.randperm(len(centers))
        running, count = 0.0, 0

        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            c, o = centers[idx], contexts[idx]
            neg = sampler.sample(len(idx), neg)

            for g in opt.param_groups:                         # linear lr decay
                g["lr"] = lr * max(0.05, 1 - step / total_steps)
            loss = model(c, o, neg)
            opt.zero_grad()
            loss.backward()
            opt.step()

            running += loss.item(); count += 1; step += 1
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step:6d}  loss {running / count:.4f}")
        history.append(running / max(count, 1))
        print(f"epoch {epoch}/{epochs}  avg loss {history[-1]:.4f}  ({time.time() - t0:.0f}s)")

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "embeddings.npy", model.vectors())
    (output_dir / "vocab.json").write_text(json.dumps(vocab.itos), encoding="utf-8")
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars().items()}
    cfg["loss_history"] = history
    (output_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"\nSaved vectors -> {output_dir}")


if __name__ == "__main__":
    args = init()
    run(dataset_path=args.dataset_path,
        corpus=args.corpus,
        output_dir=args.output_dir,
        dim=args.dim,
        window=args.window,
        neg=args.neg,
        min_count=args.min_count,
        subsample_t=args.subsample,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_sentences=args.max_sentences,
        seed=args.seed,)
