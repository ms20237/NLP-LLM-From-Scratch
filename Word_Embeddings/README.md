# 02 · Word Embeddings — Word2Vec Skip-Gram from Scratch (PyTorch)

**Question this project answers:** *How do we represent the meaning of a word?*

In Project 01, "great" and "excellent" were two unrelated columns of a sparse matrix.
Here every word becomes a dense vector (100 numbers), and words used in similar contexts end up close together.

```
Corpus → tokens → Vocabulary → (center, context) pairs → Embedding + negative sampling → word vectors
```

## Project layout
```
src/
  download_data.py   fetch Brown + IMDB reviews (NLTK data) -> dataset/*.txt
  vocab.py           tokenizer, Vocabulary(min_count), frequent-word subsampling
  dataset.py         vectorised (center, context) pair generation, NegativeSampler
  model.py           SkipGramNS - Skip-Gram with Negative Sampling, written by hand
  train.py           training loop (SparseAdam, linear lr decay), saves vectors
  wordvectors.py     cosine similarity, nearest neighbours, analogies
  explore.py         report + PCA plot
tests/               8 unit tests (pairs, subsampling, sampler, loss↓, clusters form)
runs/w2v/            pre-trained vectors (22,330 words x 100 dims)
runs/words.png       PCA map of word groups
```

## Run it
```bash
pip install -r requirements.txt
cd src
python download_data.py --corpus brown movie_reviews
python train.py --corpus brown movie_reviews --epochs 10     # ~8 min on 1 CPU core
python explore.py --plot ../runs/words.png
python explore.py --words king movie terrible                # your own words
python -m pytest -q ../tests
```

## The theory in 6 steps
1. **Distributional hypothesis** – *"You shall know a word by the company it keeps."* Words appearing in similar contexts have similar meanings.
2. **Skip-Gram task** – given a center word, predict the words around it. For
   `"the quick brown fox jumps"` with window 2 and center `brown`: pairs `(brown, the)`, `(brown, quick)`, `(brown, fox)`, `(brown, jumps)`.
   We don't care about the predictions themselves — the **embedding table learned along the way is the product**.
3. **Two tables** – every word has an *input* vector `v` (used when it is the center) and an *output* vector `u` (used when it is context). After training we keep `v`.
4. **Why not softmax?** `P(o|c) = exp(u_o·v_c) / Σ_w exp(u_w·v_c)` needs a sum over the whole vocabulary (22k words) for **every** training pair.
5. **Negative sampling** – instead, treat it as binary classification: is `(c, o)` a real pair, or noise?

   `L = −log σ(u_o·v_c) − Σᵢ₌₁ᵏ log σ(−u_nᵢ·v_c)`

   Real pairs get a high dot product, `k=5` random words get a low one. Noise words are drawn from `count^0.75` (rare words get sampled a bit more than their frequency).
6. **Tricks from the original paper** (all implemented here): *subsampling* of very frequent words ("the", "of"), *dynamic window* (random window size 1..5 so near words count more), and no pairs across sentence boundaries.

## Results (2.25M tokens: Brown + IMDB reviews, 10 epochs, loss 2.64 → 2.16)

**Similarity** (cosine)
| pair | cosine |
|---|---|
| man – woman | 0.58 |
| king – queen | 0.43 |
| cat – dog | 0.42 |
| cat – car | 0.32 |
| city – banana | 0.01 |
| good – great | 0.62 |
| good – bad | **0.66** |

**Nearest neighbours:** `school → high, student, schools, elementary` · `war → civil, korean, vietnam` · `president → kennedy, vice, administration` · `money → debts, cash, earn, dollars`

**Analogies** (`a : b :: c : ?`)
| query | top answers |
|---|---|
| he : she :: his : ? | **her** (0.87) ✓ |
| good : better :: bad : ? | **worse** (0.65) ✓ |
| man : woman :: king : ? | princess, **queen** (2nd), joan |
| paris : france :: london : ? | yugoslavia, marshes, india ✗ |

### What to learn from these numbers (honest reading)
- **Embeddings clearly capture meaning**: related words cluster (see `runs/words.png`: time words, people words, places and adjectives separate), and some analogies work as pure vector arithmetic.
- **The gap is small for `cat–dog` vs `cat–car` (0.42 vs 0.32).** With only ~2M words, vectors are noisy. Real Word2Vec uses billions of tokens; this is the single biggest lever for quality.
- **`good` is closer to `bad` than to `great`.** Antonyms appear in the *same contexts* ("a ___ movie"), so a model based only on context cannot tell them apart. This is a well-known limitation of Word2Vec.
- **`king` neighbours are `lear, mongkut, farouk`** (specific kings in the corpus), and `paris:france::london` fails: the Brown corpus has very little geography, so rare-word vectors are unreliable.
- Each word has **one** vector regardless of context ("bank" of a river vs. a bank for money). Fixing this needs contextual models — **that is what attention and Transformers (Projects 04–07) do**.

## Exercises
1. Train with `--dim 50`, `--dim 300`, `--window 2` vs `10`, `--neg 2` vs `15`. What changes in the neighbours? Small windows favour *syntactic* similarity, large windows *topical* similarity.
2. Disable subsampling (`--subsample 0`). Look at the neighbours of "good".
3. Implement the **CBOW** variant (predict center from averaged context).
4. Implement the full-softmax loss and compare speed and quality with negative sampling.
5. Build a small word-similarity benchmark (e.g. 30 hand-labelled pairs) and compute Spearman correlation vs. your vectors.
6. Use the vectors as features for the **Project 01 sentiment classifier** (average the word vectors of a review). Does it beat TF-IDF?
7. Plot more words and find clusters — or odd ones out.

## Next: `03_RNN_LSTM`
Embeddings give each word a meaning, but a sentence is more than a bag of words: order matters
("dog bites man" ≠ "man bites dog"). Next we add a model that reads text **in sequence**.
