# 01 · NLP Fundamentals — Sentiment Analysis from Scratch

**Question this project answers:** *How do we turn language into numbers a model can learn from?*

Everything below is written in plain NumPy — no scikit-learn in the pipeline(it's only used as an optional cross-check).

```
Text → Preprocessing → Vocabulary → BoW / TF-IDF → Logistic Regression → Positive / Negative
```

## Project layout
```
src/
  preprocessing.py       clean_text, tokenize, stopwords (keeps negations!)
  vectorizers.py         n-grams, CountVectorizer (BoW), TfidfVectorizer
  logistic_regression.py sigmoid + gradient descent + L2
  metrics.py             stratified split, confusion matrix, P/R/F1
  train.py               experiments + interpretation + demo
  download_data.py       fetches 2,000 IMDB reviews (NLTK corpus)
data/toy_reviews.csv     100 hand-written reviews (offline fallback)
tests/                   unit tests (incl. match against scikit-learn TF-IDF)
```

## Run it
```bash
pip install -r requirements.txt
python -m src.download_data      # one-off: creates data/movie_reviews.csv
python -m src.train
python -m pytest -q
```

## The theory in 5 steps
1. **Tokenize** – `"I didn't love it!"` → `["not", "love"]`.
   Lowercase, expand contractions, strip punctuation, drop stopwords.
   We keep *not/no* because "not good" ≠ "good".
2. **Vocabulary** – every distinct term gets a column index. Keep terms with `min_df` ≥ 3 and the top `max_features`.
3. **Bag of Words** – `X[i,j] = count of term j in document i`. Word order is lost; n-grams (`"not good"`) recover a bit of it.
4. **TF-IDF** – down-weight words that appear in many documents:
   `idf(t) = ln((1+N)/(1+df(t))) + 1`, `x = tf · idf`, then L2-normalise each row.
5. **Logistic regression** – `p = σ(w·x + b)`, loss = binary cross-entropy + L2,
   gradient `Xᵀ(p−y)/n + λw`, trained with gradient descent.
   Each weight `wⱼ` tells you how strongly term *j* pushes towards positive/negative — a model you can read.

## Results (1,500 train / 500 test, stratified)
| Features | Accuracy |
|---|---|
| BoW 1-gram | 0.828 |
| BoW 1–2-gram | 0.826 |
| TF-IDF 1-gram | 0.820 |
| TF-IDF 1–2-gram | 0.806 |
| *scikit-learn reference* | *0.816* |

Notes worth thinking about:
- TF-IDF did **not** beat BoW here. That's normal on a small dataset with a capped vocabulary; differences of ~1% on 500 test samples are within noise.
- The model fails on `"It was not boring at all"` (predicts negative). Bag of Words cannot really understand negation or context — **this is exactly the limitation the next projects (embeddings → LSTM → attention) address.**
- With only the 100-review toy set, accuracy is close to chance: a model can't learn from words it has never seen. Data size matters.

## Exercises
1. Plot `loss_history_` — does it converge? Try different learning rates.
2. Add a simple stemmer (strip `-ing`, `-ed`, `-s`) and see if accuracy changes.
3. Implement **k-fold cross-validation** to get error bars instead of one split.
4. Replace gradient descent with mini-batch SGD.
5. Implement **Naive Bayes** from scratch and compare.
6. Remove stopword/negation handling and measure the damage.
7. Look at misclassified reviews — what patterns do you see?

## Next: `02_Word_Embeddings`
BoW treats `"great"` and `"excellent"` as unrelated columns. Embeddings fix that.
