#!/bin/sh
# Reproduce the 2x2 comparison (RNN/LSTM x random/Word2Vec embeddings) over 3 seeds.
# Needs the Project 02 vectors; edit W2V if yours live elsewhere.  ~30 min on one CPU core.
cd "$(dirname "$0")/../src" || exit 1
W2V=../../02_Word_Embeddings/runs/w2v
COMMON="--truncate tail --max_len 100 --epochs 15"
for seed in 42 1 2; do
  for cell in rnn lstm; do
    python train.py --cell $cell $COMMON --seed $seed \
        --output_dir ../runs/exp/${cell}_random_s$seed
    python train.py --cell $cell $COMMON --seed $seed --embeddings $W2V \
        --output_dir ../runs/exp/${cell}_w2v_s$seed
  done
done
python summarize.py
