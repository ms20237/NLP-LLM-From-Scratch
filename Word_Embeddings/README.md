# 02 · Word Embeddings — Word2Vec Skip-Gram from Scratch (PyTorch)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-blue)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![No Gensim](https://img.shields.io/badge/No%20Gensim-From%20Scratch-success)
![Tests](https://img.shields.io/badge/tests-pytest-informational)
![Status](https://img.shields.io/badge/status-educational-purple)

> **Question this project answers:** *How do we represent the meaning of a word?*

In Project 01, `"great"` and `"excellent"` were two unrelated columns of a sparse matrix.
Here every word becomes a **dense vector** (100 numbers), and words used in similar contexts end up close together.

```
Corpus → tokens → Vocabulary → (center, context) pairs → Embedding + negative sampling → word vectors
```

---

## 📐 Pipeline Shapes

The whole point of this project is that we replace a huge sparse one-hot with a small dense vector.

```
raw sentence      ──►  "the quick brown fox jumps"
tokens            ──►  list[str]                            (variable length)
vocabulary        ──►  dict {word: id}                      (size V)
token ids         ──►  (N,)      int64                      flattened corpus
sentence ids      ──►  (N,)      int64                      to avoid cross-sentence pairs
(center, context) ──►  two arrays, each (P,)                P ≈ 4 · N · window
negatives         ──►  (B, K)    int64                      K noise words per pair
in_embed  V       ──►  (V, D)    float32                    center vectors  ← the product
out_embed U       ──►  (V, D)    float32                    context vectors (discarded)
```

### Concrete numbers on the Brown + IMDB corpus

| Stage                        | Shape / Value              |
|------------------------------|----------------------------|
| Sentences                    | `~150,000`                 |
| Tokens (post-tokenize)       | `~2,250,000`               |
| Vocabulary (`min_count=5`)   | `22,330`                   |
| Pairs per epoch (window=5)   | `~11,000,000`              |
| Embedding dimension `D`      | `100`                      |
| Input embedding `V`          | `(22330, 100)`  ≈ 2.2M params |
| Output embedding `U`         | `(22330, 100)`  ≈ 2.2M params |
| Batch size `B`               | `2048`                     |
| Negatives `K`                | `5`                        |
| Batch tensors                | `c: (B,)`, `o: (B,)`, `n: (B, 5)` |
| Loss                         | scalar                     |
| Saved `embeddings.npy`       | `(22330, 100)` float32     |

> Compare with Project 01: a 5,000-column sparse one-hot per word →
> now a 100-dimensional dense vector per word. **Meaning lives in the geometry.**

---

## 📁 Project Layout

```
.
├── src/
│   ├── download_data.py   fetch Brown + IMDB reviews (NLTK data) -> dataset/*.txt
│   ├── vocab.py           tokenizer, Vocabulary(min_count), frequent-word subsampling
│   ├── dataset.py         vectorised (center, context) pair generation, NegativeSampler
│   ├── model.py           SkipGramNS — Skip-Gram with Negative Sampling, written by hand
│   ├── train.py           training loop (SparseAdam, linear lr decay), saves vectors
│   ├── wordvectors.py     cosine similarity, nearest neighbours, analogies
│   └── explore.py         report + PCA plot
├── tests/                 8 unit tests (pairs, subsampling, sampler, loss↓, clusters form)
├── runs/
│   ├── w2v/               pre-trained vectors (22,330 words × 100 dims)
│   │   ├── embeddings.npy
│   │   ├── vocab.json
│   │   └── config.json
│   └── words.png          PCA map of word groups
└── README.md
```

---

## 🚀 Run It

```bash
pip install -r requirements.txt
cd src

# 1. download the two corpora (~1.2M + ~1.3M words)
python download_data.py --corpus brown movie_reviews

# 2. train Skip-Gram + Negative Sampling (~8 min on 1 CPU core, 10 epochs)
python train.py --corpus brown movie_reviews --epochs 10

# 3. inspect the vectors
python explore.py --plot ../runs/words.png
python explore.py --words king movie terrible

# 4. unit tests
python -m pytest -q ../tests
```

If you want to try faster: `--max_sentences 20000 --epochs 3` gives a usable model in under a minute.

---

## 🧠 The Theory in 6 Steps

### 1. Distributional hypothesis
> *"You shall know a word by the company it keeps."*
Words appearing in similar contexts have similar meanings.

### 2. Skip-Gram task
Given a **center** word, predict the words around it.
For `"the quick brown fox jumps"` with window 2 and center `brown`:
```
(brown, the)  (brown, quick)  (brown, fox)  (brown, jumps)
```
We don't care about the predictions themselves —
**the embedding table learned along the way is the product.**

### 3. Two tables
Every word has an **input** vector `v` (used when it is the center)
and an **output** vector `u` (used when it is context).
After training we keep `v` and throw `u` away.

### 4. Why not softmax?
```
P(o|c) = exp(u_o · v_c) / Σ_w exp(u_w · v_c)
```
The denominator sums over the **whole vocabulary** (22k words)
for **every** training pair. That's 22,000 × 11M dot products per epoch. Too slow.

### 5. Negative sampling
Instead, treat it as binary classification: is `(c, o)` a real pair, or noise?

```
L = −log σ(u_o · v_c)  −  Σᵢ₌₁ᵏ log σ(−u_nᵢ · v_c)
```

Real pairs get a **high** dot product, `k=5` random words get a **low** one.
Noise words are drawn from `count^0.75` — rare words get sampled a bit more than their raw frequency.

### 6. Tricks from the original paper (all implemented here)
- **Subsampling** of very frequent words ("the", "of"):
  `P(keep w) = (√(f/t) + 1) · t / f`, clipped to 1.
- **Dynamic window** — each center word uses a random window size `1..W`, so near words count more.
- **No pairs across sentence boundaries** — tracked with a `sentence_id` array.

---

## 📊 Results

**Setup:** 2.25M tokens (Brown + IMDB reviews), 10 epochs, `dim=100`, `window=5`, `neg=5`,
`min_count=5`, `subsample=1e-4`, `SparseAdam` with linear LR decay.

**Loss:** `2.64 → 2.16`

### Cosine similarity

| pair              | cosine |
|-------------------|-------:|
| man – woman       | 0.58   |
| king – queen      | 0.43   |
| cat – dog         | 0.42   |
| cat – car         | 0.32   |
| city – banana     | 0.01   |
| good – great      | 0.62   |
| good – bad        | **0.66** |

### Nearest neighbours

| word       | top neighbours                                       |
|------------|------------------------------------------------------|
| school     | high, student, schools, elementary                    |
| war        | civil, korean, vietnam                                |
| president  | kennedy, vice, administration                         |
| money      | debts, cash, earn, dollars                            |

### Analogies `a : b :: c : ?`

| query                          | top answers                     |
|--------------------------------|---------------------------------|
| he : she :: his : ?            | **her** (0.87) ✓                |
| good : better :: bad : ?       | **worse** (0.65) ✓              |
| man : woman :: king : ?        | princess, **queen** (2nd), joan |
| paris : france :: london : ?   | yugoslavia, marshes, india ✗    |

### What to learn from these numbers (honest reading)

- ✅ **Embeddings clearly capture meaning.** Related words cluster
  (see `runs/words.png`: time words, people words, places and adjectives separate),
  and some analogies work as pure vector arithmetic.
- ⚠️ **The gap is small for `cat–dog` vs `cat–car` (0.42 vs 0.32).**
  With only ~2M words, vectors are noisy. Real Word2Vec uses billions of tokens;
  this is the single biggest lever for quality.
- ⚠️ **`good` is closer to `bad` than to `great`.**
  Antonyms appear in the *same contexts* ("a ___ movie"), so a model based only on
  context cannot tell them apart. This is a well-known limitation of Word2Vec.
- ⚠️ **`king` neighbours are `lear, mongkut, farouk`** (specific kings in the corpus),
  and `paris:france::london` fails: the Brown corpus has very little geography,
  so rare-word vectors are unreliable.
- ⚠️ **Each word has one vector regardless of context**
  ("bank" of a river vs. a bank for money).
  Fixing this needs contextual models — **that is what attention and Transformers (Projects 04–07) do.**

---

## 🔬 What the Plot Shows

`runs/words.png` is a 2-D PCA projection of 32 hand-picked words in 4 groups:

```
people  ▸ man, woman, boy, girl, king, queen, father, mother
places  ▸ city, town, country, state, world, house, school, church
time    ▸ day, year, week, month, morning, night, hour, time
adj     ▸ good, great, bad, terrible, big, small, old, young
```

You should see four loose clusters — **nobody told the model these categories.**
They emerged purely from which words co-occur in the corpus.

---

## 🧪 Exercises

1. Train with `--dim 50`, `--dim 300`, `--window 2` vs `10`, `--neg 2` vs `15`.
   What changes in the neighbours?
   **Small windows favour syntactic similarity, large windows topical similarity.**
2. Disable subsampling (`--subsample 0`). Look at the neighbours of `"good"`.
3. Implement the **CBOW** variant (predict center from averaged context).
4. Implement the full-softmax loss and compare speed and quality with negative sampling.
5. Build a small word-similarity benchmark (e.g. 30 hand-labelled pairs)
   and compute Spearman correlation vs. your vectors.
6. Use the vectors as features for the **Project 01 sentiment classifier**
   (average the word vectors of a review). Does it beat TF-IDF?
7. Plot more words and find clusters — or odd ones out.
8. Add **phrase detection** (e.g. `"new_york"` as a single token) and re-train.
9. Implement **negative sampling with `count^0.75`** vs uniform sampling; measure the difference.
10. Try **increasing `min_count`** and see how neighbour quality changes for common words.

---

## ⚠️ Known Limitations

- **One vector per word** — no sense disambiguation (bank/river vs. bank/money).
- **No subword information** — rare and misspelled words are unknown.
- **Static embeddings** — the vector for "good" is the same in *"good movie"* and *"good grief"*.
- **Antonyms end up close** because they share contexts.
- **Small corpus** — 2M words is tiny; results are noisy compared to published Word2Vec.

All of these motivate the next steps: subword models, contextual embeddings, and attention.

---

## ⏭️ Next: `03_RNN_LSTM`

Embeddings give each word a meaning, but a sentence is more than a bag of words:
**order matters** (`"dog bites man"` ≠ `"man bites dog"`).
Next we add a model that reads text **in sequence**.

```
Word2Vec:   "dog" → [0.21, -0.87, ...]         meaning, but no order
RNN/LSTM:   sequence → hidden state → output    meaning + order
```

→ see `03_RNN_LSTM/`

---

## 📄 License

MIT — see `LICENSE`.