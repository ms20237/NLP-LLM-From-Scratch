# NLP Fundamentals — IMDB Sentiment Analysis

A clean, minimal NLP pipeline that classifies IMDB movie reviews as **positive** or **negative** using **TF-IDF** features and a **Logistic Regression** classifier.

---

## 📖 Overview

This project demonstrates a classic supervised text-classification workflow:

1. **Load** an IMDB review dataset (CSV).
2. **Clean** raw text (lowercasing, HTML stripping, punctuation removal).
3. **Split** into stratified train/test sets.
4. **Vectorize** with TF-IDF (unigrams + bigrams).
5. **Train** a Logistic Regression classifier.
6. **Evaluate** with accuracy, classification report, and confusion matrix.
7. **Inspect** the most informative positive/negative n-grams.
8. **Predict** sentiment on custom sentences.

---

## 📊 Results

Run on the standard IMDB dataset (50,000 reviews, 80/20 split):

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

**~90% accuracy** with a simple linear model — a strong, interpretable baseline.

### What the model learned

| Top positive n-grams | Top negative n-grams |
|---|---|
| great, excellent, best, perfect, wonderful, amazing, loved, fun, brilliant, favorite, enjoyed, hilarious, love, superb | worst, bad, awful, waste, boring, poor, terrible, worse, dull, horrible, poorly, minutes, instead, stupid, fails |

### Sample predictions

```python
>>> predict("I really enjoyed this movie.", vectorizer, model)
('positive', 0.961)

>>> predict("What a boring, terrible waste of time.", vectorizer, model)
('negative', 0.0)
```

---

## 📁 Project Structure

```
NLP_Fundamentals/
├── dataset/
│   └── IMDB Dataset.csv          # 50,000 labeled IMDB reviews
├── sentiment_tfidf.py            # Main script
└── README.md                     # This file
```

---

## ⚙️ Requirements

- **Python** 3.8+
- **pandas**
- **scikit-learn**
- **numpy**

Install dependencies:

```bash
pip install pandas scikit-learn numpy
```

---

## 🚀 Usage

### Run with the default dataset path

```bash
python NLP_Fundamentals/sentiment_tfidf.py
```

### Run with a custom dataset

```bash
python NLP_Fundamentals/sentiment_tfidf.py --dataset_path /path/to/IMDB\ Dataset.csv
```

### Show help

```bash
python NLP_Fundamentals/sentiment_tfidf.py --help
```

```
usage: sentiment_tfidf.py [-h] [--dataset_path DATASET_PATH]

Train and evaluate a TF-IDF + Logistic Regression sentiment classifier
on the IMDB movie review dataset.

options:
  -h, --help            show this help message and exit
  --dataset_path DATASET_PATH
                        Path to the IMDB CSV file (columns: 'review', 'sentiment').
                        (default: ./NLP_Fundamentals/dataset/IMDB Dataset.csv)
```

---

## 📥 Dataset Format

The CSV must contain at least these two columns:

| Column | Description |
|---|---|
| `review` | Raw movie review text |
| `sentiment` | `"positive"` or `"negative"` |

**Example:**

```csv
review,sentiment
"One of the best films I've ever seen.<br />A masterpiece.",positive
"Boring, predictable, and a total waste of time.",negative
```

The IMDB dataset used here is the well-known [Kaggle IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).

---

## 🔬 How It Works

### 1. Text Cleaning (`clean`)

```python
def clean(text):
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)   # strip HTML line breaks
    text = re.sub(r"[^a-z\s']", " ", text)   # keep letters + apostrophes
    return re.sub(r"\s+", " ", text).strip()
```

- Lowercases everything.
- Removes `<br>` tags common in IMDB reviews.
- Preserves apostrophes so contractions (`don't`, `isn't`) remain single tokens.
- Collapses whitespace.

### 2. TF-IDF Vectorization

```python
vectorizer = TfidfVectorizer(
    max_features=50_000,
    ngram_range=(1, 2),       # unigrams + bigrams
    stop_words="english",
    min_df=2,
)
```

- **Unigrams + bigrams** capture phrases like `"not good"` or `"highly recommended"`.
- **`max_features=50_000`** keeps the model lightweight and fast.
- **Fit only on the training split** to prevent data leakage.

### 3. Logistic Regression

```python
model = LogisticRegression(max_iter=1000, C=1.0)
```

A linear model that's fast, interpretable, and hard to beat on TF-IDF features.

### 4. Evaluation

- **Accuracy**: overall correctness.
- **Classification report**: per-class precision / recall / F1.
- **Confusion matrix**: detailed error breakdown.
- **Top coefficients**: reveals which words push predictions positive or negative.

### 5. Prediction (`predict`)

```python
def predict(text, vectorizer, model):
    vec = vectorizer.transform([clean(text)])
    prob = model.predict_proba(vec)[0][1]
    return "positive" if prob > 0.5 else "negative", round(prob, 3)
```

Returns the label plus the positive-class probability for transparency.

---

## 🧠 Key Design Decisions

| Choice | Reason |
|---|---|
| TF-IDF over bag-of-words | Down-weights common words; better signal. |
| Unigrams + bigrams | Captures simple negation & phrases. |
| Fit vectorizer on train only | Prevents test-set leakage. |
| Stratified split | Keeps class balance identical across splits. |
| Logistic Regression | Fast, interpretable, strong baseline. |
| `random_state=42` | Reproducible results. |

---

## 🔮 Possible Extensions

- **Hyperparameter tuning** with `GridSearchCV` (try `C`, `ngram_range`, `min_df`).
- **Try other models**: LinearSVC, Multinomial Naive Bayes, SGDClassifier.
- **Sublinear TF**: `TfidfVectorizer(sublinear_tf=True)` often helps.
- **Word embeddings**: swap TF-IDF for Word2Vec / GloVe / FastText.
- **Transformer models**: fine-tune DistilBERT or RoBERTa for ~95%+ accuracy.
- **Save/load the model** with `joblib` for reuse in production.
- **Cross-validation** for more robust performance estimates.
- **Error analysis**: examine misclassified reviews to guide improvements.

---

## 📝 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙏 Acknowledgments

- Dataset: [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) by Lakshmi Narayanan.
- Built with [scikit-learn](https://scikit-learn.org/) and [pandas](https://pandas.pydata.org/).