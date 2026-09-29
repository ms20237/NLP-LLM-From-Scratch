# Sentiment Analysis with TF-IDF + Logistic Regression

A hands-on NLP project that goes from **implementing TF-IDF from scratch** in NumPy to **running a full experiment suite** on the IMDB movie review dataset — all in pure scikit-learn, no deep learning required.

I built this to answer a simple question: *how far can a well-tuned linear model on TF-IDF features actually go, and what do the choices along the way actually buy you?*

---

## 📖 What's in this project

Three scripts, three levels of understanding:

| Script | Purpose |
|---|---|
| `tfidf_from_scratch.py` | Re-implements TF-IDF in NumPy and verifies it matches `sklearn` to machine precision. |
| `sentiment_tfidf.py` | The core pipeline: clean → split → TF-IDF → Logistic Regression → evaluate. |
| `run_experiments.py` | Sweeps across vectorizer/model configurations and writes `results.csv` + `REPORT.md`. |

The idea was to not just *use* TF-IDF, but to **prove I understand it** — hence the from-scratch version that's checked against sklearn's implementation.

---

## 📊 Results at a glance

### Core pipeline (`sentiment_tfidf.py`)

```
Accuracy: 0.9027

              precision    recall  f1-score   support

    negative       0.91      0.89      0.90      5000
    positive       0.90      0.91      0.90      5000

    accuracy                           0.90     10000
   macro avg       0.90      0.90      0.90     10000
weighted avg       0.90      0.90      0.90     10000

[[4467  533]
 [ 440 4560]]
```

### Experiment sweep (`run_experiments.py`)

```
train=40000 test=10000
0.8877  BoW, unigrams, stop words removed
0.8976  TF-IDF, unigrams, stop words removed
0.9027  TF-IDF, uni+bigrams, stop words removed (baseline)
0.9003  TF-IDF, unigrams, keep stop words
0.9074  TF-IDF, uni+bigrams, keep stop words
0.8717  Baseline with C=0.1
0.9102  Baseline with C=10
0.9052  Baseline with C=100
```

**Best configuration: `TF-IDF + uni+bigrams + stop words kept` at 90.74%**, and pushing `C=10` on the baseline gets us to **91.02%**.

### TF-IDF from scratch — verified against sklearn

```
Vocabulary identical: True
Max abs difference vs sklearn: 1.11e-16
MATCH: from-scratch TF-IDF equals sklearn TfidfVectorizer
```

That `1.11e-16` is floating-point noise — my implementation and sklearn's are mathematically equivalent.

---

## 🔍 What the experiments actually taught me

This is the part I care about most. The numbers above aren't just scores — they're the answers to specific questions:

### 1. BoW → TF-IDF: **+1.0 point** (88.77 → 89.76)

Bag-of-Words counts raw term frequencies. TF-IDF down-weights terms that appear in many documents (like "movie", "film", "this") and up-weights rare, discriminative ones. On sentiment, the rare words are what matter — "brilliant" tells you more than "movie".

### 2. Unigrams → Unigrams + Bigrams: **+0.5 point** (89.76 → 90.27)

Bigrams let the model see *"not good"*, *"highly recommend"*, *"waste of time"*. Modest but real gain.

### 3. Removing stop words **hurts** here: **+0.5 point** for keeping them (90.27 → 90.74)

This one surprised me. I expected stop-word removal to help. It doesn't, because:
- Negations ("not", "never", "no") are stop words and carry strong sentiment.
- Bigrams like *"not good"* disappear entirely once "not" is stripped.
- The model can already learn that common words like "the" have near-zero weight via TF-IDF.

**Takeaway: stop-word removal is a bag-of-words-era habit that hurts modern linear models.**

### 4. Regularization strength `C` matters a lot: **+4 points from C=0.1 → C=10**

| C | Accuracy |
|---|---|
| 0.1 | 0.8717 |
| 1.0 | 0.9027 |
| 10 | **0.9102** |
| 100 | 0.9052 |

`C=0.1` underfits badly. `C=10` is the sweet spot. `C=100` starts to overfit slightly. For a 50k-feature sparse problem with 40k training examples, you *want* weak regularization — there's plenty of data to support a complex decision boundary.

### 5. Error analysis: what does the model get wrong?

The most confidently wrong examples tend to be:
- Mixed reviews ("Acting was great, but the plot was a mess")
- Reviews with sarcasm
- Reviews dominated by plot summary with only a single sentiment clause

That's the ceiling of a bag-of-ngrams model — it has no notion of composition or discourse structure.

---

## 🧪 TF-IDF from scratch — what's inside

`tfidf_from_scratch.py` implements the same formulas sklearn uses by default:

```
tf(t, d)   = raw count of term t in document d
idf(t)     = ln((1 + N) / (1 + df(t))) + 1
tfidf(t,d) = tf(t, d) * idf(t)
```

Then L2-normalizes each row.

### Why the IDF curve looks the way it does

On a 5-sentence toy corpus, the IDF values print out as:

```
IDF values (highest = rarest):
  bad        2.099
  boring     2.099
  good       2.099
  great      2.099
  hate       2.099

IDF values (lowest = most common):
  movie      1.405
  this       1.405
  and        1.693
  film       1.693
  was        1.693
```

- **"movie" and "this"** appear in 4 of 5 sentences → low IDF (1.405).
- **"bad", "boring", "good", "great", "hate"** appear in only 1 sentence each → max IDF (2.099).
- The **+1 smoothing term** keeps any term's IDF at least 1.0, so no term ever vanishes entirely.
- The **`(1 + N) / (1 + df)` ratio** avoids division-by-zero if a term appears in every document.

The script asserts `np.allclose(X_mine, X_sk)` — if my implementation ever drifts from sklearn, the assertion fires.

---

## 📁 Project structure

```
NLP-LLM-From-Scratch/
└── NLP_Fundamentals/
    ├── dataset/
    │   └── IMDB Dataset.csv       # 50,000 IMDB reviews
    ├── output/
    │   └── results.csv            # Experiment results table
    ├── sentiment_tfidf.py         # Core pipeline
    ├── run_experiments.py         # Experiment sweep
    ├── tfidf_from_scratch.py      # NumPy TF-IDF implementation
    └── README.md
```

---

## ⚙️ Setup

**Requires:** Python 3.8+, `pandas`, `scikit-learn`, `numpy`.

```bash
pip install pandas scikit-learn numpy
```

**Dataset:** Download the [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and place it at `NLP_Fundamentals/dataset/IMDB Dataset.csv`.

The CSV must have two columns:

| Column | Values |
|---|---|
| `review` | Raw review text (may contain `<br />` tags) |
| `sentiment` | `"positive"` or `"negative"` |

---

## 🚀 Usage

### Verify my TF-IDF implementation against sklearn

```bash
python NLP_Fundamentals/tfidf_from_scratch.py
```

Fast (~1 second). Runs on a tiny toy corpus and asserts numerical equivalence.

### Run the core pipeline

```bash
python NLP_Fundamentals/sentiment_tfidf.py
```

Prints accuracy, per-class metrics, confusion matrix, top ±15 n-grams, and two sample predictions.

### Run the full experiment sweep

```bash
git clone https://github.com/ms20237/NLP-LLM-From-Scratch.git
```

```bash
python NLP_Fundamentals/run_experiments.py
```

Runs all 8 configurations, writes `output/results.csv`, and prints a progress line per config.

**Custom paths:**

```bash
python NLP_Fundamentals/run_experiments.py \
    --dataset_path /path/to/IMDB\ Dataset.csv \
    --output_path ./my_results
```

---

## 🔬 How the pipeline works

### 1. Text cleaning

```python
def clean(text):
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)   # strip IMDB HTML
    text = re.sub(r"[^a-z\s']", " ", text)   # keep letters + apostrophes
    return re.sub(r"\s+", " ", text).strip()
```

Deliberately minimal. No stemming, no lemmatization, no stop-word removal in the cleaner itself (that's a vectorizer option so it can be toggled in experiments). Apostrophes are preserved so contractions like *"don't"* remain single tokens.

### 2. Stratified 80/20 split

```python
X_tr, X_te, y_tr, y_te, raw_tr, raw_te = train_test_split(
    df["clean"], df["label"], df["review"],
    test_size=0.2, random_state=42, stratify=df["label"]
)
```

`random_state=42` for reproducibility; `stratify` so both splits have 50/50 class balance. The raw (uncleaned) reviews are carried along so error analysis can show readable text.

### 3. Vectorization — **fit on train only**

```python
Xtr = vec.fit_transform(X_tr)   # fit + transform on train
Xte = vec.transform(X_te)       # transform only on test
```

This is the single most common source of data leakage in text classification. The vocabulary and IDF weights must come from training data alone.

### 4. Logistic Regression

```python
LogisticRegression(max_iter=2000, C=cfg["C"])
```

Linear model, `C` controls inverse regularization strength. For sparse high-dimensional text, `C ≥ 1` usually wins.

### 5. Evaluation

- Accuracy and F1 on the test set
- Train accuracy (to detect overfitting — the gap is small here, ~2 points)
- Confusion matrix + per-class precision/recall
- Top ±15 coefficients to see what the model actually learned

### 6. Error analysis

The script picks the **3 most confidently wrong** test examples and prints them with the raw review text. Confident mistakes are the most informative — they reveal systematic blind spots rather than noise.

---

## 🧠 Design decisions I made

| Decision | Why |
|---|---|
| Fit vectorizer on train only | Prevents leakage — non-negotiable. |
| Keep stop words in the best config | Negations carry sentiment; bigrams need them. |
| `min_df=2`, `max_features=50_000` | Removes hapax legomena, caps memory. |
| `max_iter=2000` | `1000` occasionally fails to converge at high `C`. |
| Stratified split | Identical class balance in train/test. |
| Fixed `random_state=42` | Reproducible across runs and machines. |
| Save raw reviews through the split | Enables human-readable error analysis later. |
| Write both `results.csv` **and** `REPORT.md` | Machine-readable + human-readable outputs. |

---

## 🔮 What I'd try next

- **`sublinear_tf=True`** — often worth +0.3–0.5 on long documents.
- **Hyperparameter grid** over `C`, `ngram_range`, `min_df`, `max_features` with `GridSearchCV`.
- **Alternative models**: `LinearSVC` (often +0.2 over LR on text), `SGDClassifier` with `modified_huber` loss, `MultinomialNB` (fast baseline).
- **Char n-grams** (`analyzer='char_wb'`) to catch misspellings and morphology.
- **Word embeddings** — average GloVe vectors or train a small Word2Vec.
- **A transformer baseline** (DistilBERT) for reference — expect ~93–95%.
- **Calibration analysis** — are the predicted probabilities trustworthy?
- **Aspect-based sentiment** — the biggest failure mode is mixed reviews; extracting per-aspect sentiment would fix most of those errors.

---

## 📝 License

MIT — use it, fork it, break it, learn from it.

---

## 🙏 Credit

- Dataset: [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) by Lakshmi Narayanan.
- Built with [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/), and [NumPy](https://numpy.org/).

---

*If you're reading this to learn: the most useful thing here isn't the 91% score — it's that removing stop words makes it worse, and that `C=10` beats `C=1` by almost a full point. Those are the kinds of intuitions that transfer to other text problems.*