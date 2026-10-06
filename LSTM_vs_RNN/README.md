# 03 · RNN / LSTM — Sequence Models from Scratch (PyTorch)

**Question this project answers:** *How can a model read a sentence **in order**, and remember what it read?*

Bag of Words (Project 01) and Word2Vec (Project 02) ignore order: "dog bites man" = "man bites dog".
A recurrent network reads one token at a time and carries a **hidden state** — a running summary of everything so far.

```
text → tokens → ids → Embedding → RNN / LSTM (token by token) → last hidden state → Linear → positive / negative
```

The RNN and LSTM cells are written by hand (`src/cells.py`) — no `nn.RNN` / `nn.LSTM` in the model.
PyTorch's versions are used **only in tests**, to prove mine compute exactly the same thing.

## Project layout
```
src/
  download_data.py   fetch 2,000 IMDB reviews -> dataset/movie_reviews.csv
  vocab.py           tokenizer, vocabulary (<pad>=0, <unk>=1), truncate + right-pad
  cells.py           RNNCell, LSTMCell, Recurrent (unrolls a cell over time, masks padding)
  model.py           SentimentRNN + loader for Project-02 Word2Vec vectors
  train.py           training loop (Adam, grad clipping, best-on-validation checkpoint)
  gradient_flow.py   vanishing-gradient experiment (RNN vs LSTM)
  summarize.py       mean ± std over seeds
  metrics.py         stratified train/val/test split, accuracy, precision/recall/F1
scripts/run_experiments.sh   reproduce the results table (3 seeds x 4 setups)
tests/                       9 unit tests
runs/gradient_flow.png       the vanishing-gradient plot
runs/exp/*/results.json      raw results of all 12 runs
runs/curves_lstm_w2v.png     training curves of one run
```

## Run it
```bash
pip install -r requirements.txt
cd src
python download_data.py
python train.py --cell lstm --truncate tail --max_len 100                       # ~3 min on 1 CPU core
python train.py --cell rnn  --truncate tail --max_len 100                       # ~1 min
python train.py --cell lstm --truncate tail --max_len 100 \
                --embeddings ../../02_Word_Embeddings/runs/w2v                  # init from Project 02
python gradient_flow.py --steps 100 --plot ../runs/gradient_flow.png
python -m pytest -q ../tests
```

## The theory
**Vanilla RNN.** At each step, mix the new word with the previous state:

`h_t = tanh(W_x x_t + W_h h_{t-1} + b)`

The same weights are reused at every step. To train, we unroll the loop in time and backpropagate through all steps (BPTT).

**The vanishing-gradient problem.** The gradient from the loss back to step `t` is a product of one Jacobian per step in between:

`∂h_T/∂h_t = Π (W_hᵀ · diag(tanh′))`

If these factors are < 1 the product shrinks **exponentially** with distance, so the model cannot learn that a word 50 steps ago matters.
(If > 1 it explodes — that is why we clip the gradient norm.)

**LSTM.** Add a separate memory lane, the *cell state* `c`, and three learned gates (values in 0..1):

| gate | formula | role |
|---|---|---|
| forget `f` | `σ(W_f[x_t, h_{t-1}] + b_f)` | how much old memory to keep |
| input `i` | `σ(W_i[x_t, h_{t-1}] + b_i)` | how much new info to write |
| candidate `g` | `tanh(W_g[x_t, h_{t-1}] + b_g)` | the new info |
| output `o` | `σ(W_o[x_t, h_{t-1}] + b_o)` | how much memory to expose |

`c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t`    `h_t = o_t ⊙ tanh(c_t)`

The key line is the first: the gradient flows back along `c` multiplied only by `f_t` (element-wise) — no repeated weight matrix, no repeated `tanh`.
If the model learns `f ≈ 1` the gradient passes almost unchanged. We initialise the forget-gate bias to **1** so memory starts "on".

**Practical details implemented here:** the 4 gate matrices are stored as one `[*, 4H]` matrix (one matmul);
`x @ W_ih` is computed for all time steps at once outside the loop; right-padded batches use a **mask** so a finished sequence's state is frozen
(the classifier reads the state at the last *real* token); gradient clipping at norm 1.

## Experiment 1 — the vanishing gradient, measured
Random sequence of T=100 steps, loss at the last step only, average of 20 random models. ‖∂L/∂h_t‖ at a step that is `lag` steps before the loss:

| lag | RNN | LSTM |
|---|---|---|
| 1 | 2.7e+00 | 2.7e-01 |
| 10 | 5.1e-03 | 3.4e-02 |
| 25 | 2.8e-07 | 2.4e-03 |
| 50 | 7.0e-14 | 3.3e-05 |
| 99 | 0 (underflow) | 8.5e-09 |

See `runs/gradient_flow.png`. Both decay (these are untrained, randomly initialised models), but the RNN loses ~20 orders of magnitude in ~90 steps and underflows to exactly zero; the LSTM loses ~8.
At very short lags the RNN's gradient is actually *larger* — the LSTM's advantage is long range.

## Experiment 2 — movie-review sentiment
1,400 train / 300 validation / 300 test reviews (stratified), last 100 tokens of each review, 15 epochs, hidden size 128, best epoch picked on validation.
Mean ± std of **test accuracy over 3 seeds** (the seed also changes the split):

| | random embeddings | Word2Vec embeddings (Project 02, fine-tuned) |
|---|---|---|
| **RNN** | 58.6% ± 3.4 | 64.9% ± 9.0 |
| **LSTM** | 70.2% ± 3.0 | **74.7% ± 2.3** |

Per-run accuracies — RNN random: 59.0 / 55.0 / 61.7 · RNN Word2Vec: 71.7 / 68.3 / 54.7 · LSTM random: 73.0 / 67.0 / 70.7 · LSTM Word2Vec: 73.7 / 77.3 / 73.0

### How to read this honestly
- **LSTM > RNN in all 6 paired comparisons** (same seed, same embeddings), by 2–17 points. This is the result that matches the gradient experiment, but note the experiment shows *a reason*, not proof that gradients are what limits the RNN here. The LSTM also costs ~3× the compute per epoch (4 gates: ~12 s vs ~4 s on one CPU core).
- **Word2Vec helped the LSTM in every seed (+0.7, +10.3, +2.3)** and helped the RNN on average but **erratically** (+12.7, +13.3, −7.0). With one seed I first concluded "Word2Vec adds only 0.7 points"; three seeds say that was noise. Lesson: never trust a single run on a 300-review test set (std error ≈ ±2.6 points).
- **Truncation mattered more than anything else.** My first setting (first 200 tokens) gave LSTM 59.7% (random) and 63.0% (frozen Word2Vec); keeping the **last 100 tokens** gave ~70–75%. Reviews usually state their verdict at the end, and short sequences are easier to train. *Caveat:* I chose this setting after seeing test scores in the logs, so the numbers above are slightly optimistic.
- **Overfitting is severe**: training accuracy reaches ~100% within ~8 epochs while validation stalls around 70%. 1,400 reviews is very little data for 1.8M trainable parameters.
- **Possible leakage:** the Project-02 Word2Vec vectors were trained on text that includes these reviews (unsupervised, no labels), so the Word2Vec columns are a little favourable.
- **All of this loses to Project 01** (TF-IDF + logistic regression, ~82%). With small data, simple linear models win; sequence models need much more data (or pretraining — see Project 06).
- **Negation is still hard:** "It was not boring, I really enjoyed it." was classified negative by both LSTM models.

## Exercises
1. Run `gradient_flow.py` with `--steps 20/50/200`. At what T does the RNN gradient hit exactly 0?
2. Set the forget-gate bias to 0 in `LSTMCell` and repeat Experiment 1. Does it matter?
3. Replace `tanh` in the RNN by `ReLU` and initialise `W_hh` as the identity. Does the gradient survive? (IRNN, Le et al. 2015)
4. Implement a **GRU** cell (reset + update gate, no separate cell state) and add it to `CELLS`.
5. Make the LSTM **bidirectional** (read the review forwards and backwards, concatenate final states).
6. Use **max-pooling over all hidden states** instead of the last state. Does it fix the long-review problem?
7. Train on `--max_len 200 --truncate head`, then `--truncate tail`. Why does the difference exist?
8. Get error bars with 5+ seeds and a paired test between LSTM and GRU.
9. Add a learning-rate schedule and early stopping on validation loss.

## Next: `04_Attention_From_Scratch`
Even an LSTM squeezes the whole review into one vector `h_T` and reads strictly left to right.
Attention lets every token look directly at every other token — no long chain of steps to forget through.
