# NLP Fundamentals — Sentiment Analysis from Scratch

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-optional%20cross--check-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![No sklearn pipeline](https://img.shields.io/badge/Pipeline-From%20Scratch-success)
![Tests](https://img.shields.io/badge/tests-pytest-informational)
![Status](https://img.shields.io/badge/status-educational-purple)

> **Question this project answers:** *How do we turn language into numbers a model can learn from?*

Everything in the pipeline is written in plain **NumPy** — no scikit-learn inside the model. It's only used as an optional sanity check.

```
Text → Preprocessing → Vocabulary → BoW / TF-IDF → Logistic Regression → Positive / Negative
```

---

## 📐 Pipeline Shapes

Every stage changes the shape of your data. This is the mental model:

```
raw text          ──►  1 string per review
tokens            ──►  list[str]                        (variable length)
vocabulary        ──►  dict {term: column_index}        (size V)
BoW / TF-IDF      ──►  X : (n_docs, V)                  sparse-ish, dense here
labels            ──►  y : (n_docs,)                    ints in {0, 1}
weights           ──►  w : (V,),  b : scalar
predictions       ──►  p : (n_docs,) ∈ [0, 1]           sigmoid output
```

### Concrete numbers on the IMDB dataset

| Stage                        | Shape / Value              |
|------------------------------|----------------------------|
| Reviews                      | `2,000`                    |
| Train / Test split (75/25)   | `1,500 / 500`              |
| Vocabulary (min_df=3, cap)   | `V ≤ 5,000`                |
| BoW 1-gram matrix `X_tr`     | `(1500, ~4900)`            |
| BoW 1–2-gram matrix `X_tr`   | `(1500, 5000)`             |
| Weight vector `w_`           | `(V,)`                     |
| Bias `b_`                    | scalar                     |
| Test predictions             | `(500,)`                   |

> The whole point: **text of arbitrary length → fixed-size numeric matrix → linear model.**

---

## 📁 Project Layout

```
.
├── src/
│   ├── preprocessing.py         clean_text, tokenize, stopwords (keeps negations!)
│   ├── vectorizers.py           n-grams, CountVectorizer (BoW), TfidfVectorizer
│   ├── logistic_regression.py   sigmoid + gradient descent + L2
│   ├── metrics.py               stratified split, confusion matrix, P/R/F1
│   ├── train.py                 experiments + interpretation + demo
│   └── download_data.py         fetches 2,000 IMDB reviews (NLTK corpus)
├── data/
│   └── toy_reviews.csv          100 hand-written reviews (offline fallback)
├── tests/                       unit tests (incl. match against scikit-learn TF-IDF)
├── requirements.txt
└── README.md
```

---

## 🚀 Run It

```bash
pip install -r requirements.txt

# one-off: creates data/movie_reviews.csv (2,000 labelled IMDB reviews)
python -m src.download_data

# train + evaluate all four feature variants
python -m src.train

# unit tests
python -m pytest -q
```

If you're offline, `train.py` automatically falls back to `data/toy_reviews.csv`
(100 reviews) — accuracy will be near chance, which is itself a lesson.

---

## 🧠 The Theory in 5 Steps

### 1. Tokenize — `"I didn't love it!"` → `["not", "love"]`
Lowercase → expand contractions → strip punctuation → drop stopwords.
We **deliberately keep** *not / no / nor* because `"not good" ≠ "good"`.

### 2. Vocabulary — every distinct term gets a column
Keep terms with `df ≥ min_df` (default 3) and the top `max_features` (default 5000).

### 3. Bag of Words — `X[i, j] = count of term j in doc i`
Word order is lost; n-grams (`"not good"`) recover a bit of it.

### 4. TF-IDF — down-weight common words
```
idf(t) = ln((1 + N) / (1 + df(t))) + 1
X[i, j] = tf(i, j) · idf(j)          # then L2-normalise each row
```

### 5. Logistic Regression — the model you can read
```
p     = σ(w · x + b)
loss  = −mean[ y·log(p) + (1−y)·log(1−p) ]  +  (λ/2)·‖w‖²
∇w    = Xᵀ (p − y) / n  +  λ·w
∇b    = mean(p − y)
```
Each weight `wⱼ` tells you how strongly term *j* pushes the prediction
towards positive or negative — this is a model you can **interpret**.

---

## 📊 Results

**Setup:** 1,500 train / 500 test, stratified split, `min_df=3`, `max_features=5000`.

| Features              | Vocab | Accuracy | Precision | Recall | F1    |
|-----------------------|------:|---------:|----------:|-------:|------:|
| BoW 1-gram            | ~4.9k | **0.828**| 0.831     | 0.823  | 0.827 |
| BoW 1–2-gram          | 5.0k  | 0.826    | 0.826     | 0.826  | 0.826 |
| TF-IDF 1-gram         | ~4.9k | 0.820    | 0.824     | 0.814  | 0.819 |
| TF-IDF 1–2-gram       | 5.0k  | 0.806    | 0.813     | 0.794  | 0.803 |
| *scikit-learn reference (TF-IDF 1–2)* | 5.0k | *0.816* | — | — | — |

### What these numbers actually tell you
- **TF-IDF did not beat BoW here.** That's normal on a small dataset with a capped vocabulary; ~1 % on 500 test samples is within noise.
- **The model fails on `"It was not boring at all"`** (predicts *negative*).
  Bag of Words can't truly understand negation or context — **this is exactly the limitation the next projects (embeddings → LSTM → attention) address.**
- **With only the 100-review toy set, accuracy ≈ chance.** A model can't learn from words it has never seen. Data size matters.

---

## 🔍 Interpretability Snapshot

After training, sort the weight vector:

```
Most NEGATIVE terms: ['worst', 'awful', 'boring', 'waste', 'bad', 'dull', 'terrible', 'stupid']
Most POSITIVE terms: ['excellent', 'wonderful', 'beautiful', 'perfect', 'great', 'brilliant', 'loved', 'best']
```

That's it. That's the model. No hidden layers, no magic — just counted words and a learned weight per word.

---

## 🧪 Exercises

1. Plot `loss_history_` — does it converge? Try different learning rates.
2. Add a simple stemmer (strip `-ing`, `-ed`, `-s`) and see if accuracy changes.
3. Implement **k-fold cross-validation** to get error bars instead of one split.
4. Replace gradient descent with mini-batch SGD.
5. Implement **Naive Bayes** from scratch and compare.
6. Remove stopword/negation handling and measure the damage.
7. Look at misclassified reviews — what patterns do you see?
8. Add **bigram-only** features and see what breaks.
9. Try `class_weight` — does it help if you subsample positives?
10. Swap `min_df` / `max_features` — how sensitive is accuracy?

---

## ⚠️ Known Limitations

- **No semantics:** `"great"` and `"excellent"` are unrelated columns.
- **No negation handling** beyond the crude `"not X"` bigram.
- **No word order** beyond n-grams.
- **Vocabulary is fixed at train time**; unseen words are silently ignored.
- **Linear decision boundary** — cannot model interactions between features.

All of these are exactly what the next projects fix.

---

## ⏭️ Next: `02_Word_Embeddings`

BoW treats every word as an isolated column.
**Embeddings** map words into a dense vector space where `"great" ≈ "excellent"` and `"not good"` sits closer to `"bad"`.

```
BoW:       "great" → [0,0,1,0,...,0]     (sparse, 5000-dim, unrelated)
Embedding: "great" → [0.21, -0.87, ...]  (dense, 100-dim, meaningful geometry)
```

→ see `02_Word_Embeddings/`

---

## 📄 License

MIT — see `LICENSE`.