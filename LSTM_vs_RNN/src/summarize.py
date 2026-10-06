"""Aggregate runs/exp/*/results.json into a mean +/- std table.

    python summarize.py                 # reads ../runs/exp
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def init():
    p = argparse.ArgumentParser(description="Summarise test accuracy / F1 over seeds for every (cell, embeddings) setup.")
    p.add_argument("--exp_dir",
                   type=Path, 
                   default=ROOT / "runs" / "exp",
                   help="Folder containing one sub-folder per run, each with a results.json.")
    
    return p.parse_args()


def run(args):
    groups = defaultdict(list)
    for f in sorted(args.exp_dir.glob("*/results.json")):
        r = json.loads(f.read_text())
        groups[(r["cell"], "word2vec" if r["pretrained"] else "random")].append((r["test_acc"], r["test_f1"]))
    if not groups:
        raise SystemExit(f"no results.json files found in {args.exp_dir}")
    print(f"{'cell':<6}{'embeddings':<12}{'runs':>5}  {'test acc (mean ± std)':<24}{'F1 mean':>8}   per-run acc")
    for (cell, emb), vals in sorted(groups.items()):
        acc, f1 = np.array(vals).T
        sd = acc.std(ddof=1) if len(acc) > 1 else 0.0
        print(f"{cell:<6}{emb:<12}{len(acc):>5}  {acc.mean():.3f} ± {sd:.3f}{'':<9}{f1.mean():>8.3f}   "
              + ", ".join(f"{a:.3f}" for a in acc))


if __name__ == "__main__":
    args = init()
    run(args)
