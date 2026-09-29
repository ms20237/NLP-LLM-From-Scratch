"""
IMDB Movie Review Sentiment Analysis
=====================================
A binary text classification pipeline that predicts whether an IMDB movie
review expresses a **positive** or **negative** sentiment.

The script implements a classic NLP workflow:
    1. Load a CSV dataset of IMDB reviews (columns: ``review``, ``sentiment``).
    2. Clean the raw review text (lowercasing, HTML stripping, punctuation removal).
    3. Split the data into stratified train/test sets.
    4. Convert text into numerical features using TF-IDF (unigrams + bigrams).
    5. Train a Logistic Regression classifier.
    6. Evaluate the model (accuracy, classification report, confusion matrix).
    7. Inspect the most informative positive/negative n-grams learned by the model.
    8. Run a couple of ad-hoc predictions on custom sentences.

Typical usage
-------------
Run with the default dataset path::
    $ python sentiment.py

Run with a custom dataset path::
    $ python sentiment.py --dataset_path /path/to/IMDB\\ Dataset.csv

Expected dataset format
-----------------------
The input CSV must contain at least the following two columns:

    ==========  ==========================================
    Column      Description
    ==========  ==========================================
    review      Raw text of the movie review.
    sentiment   Categorical label: ``"positive"`` or ``"negative"``.
    ==========  ==========================================

Dependencies
------------
- Python 3.8+
- ``pandas``
- ``scikit-learn``
- ``numpy`` (imported lazily inside :func:`run`)

Notes
-----
- The TF-IDF vectorizer is **fit only on the training split** to prevent
  data leakage from the test set.
- Cleaning removes everything except lowercase letters, whitespace, and
  apostrophes, so words like *"don't"* are preserved as single tokens.
- ``predict_proba`` returns the probability of the positive class; the
  decision threshold is 0.5.
"""
import re
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATASET_PATH = './NLP_Fundamentals/dataset/IMDB Dataset.csv'


def init():
    parser = argparse.ArgumentParser(description=("Train and evaluate a TF-IDF + Logistic Regression sentiment, classifier on the IMDB movie review dataset."),formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset_path",
                            default=DATASET_PATH,
                            help="Path to the IMDB CSV file (columns: 'review', 'sentiment').")
    return parser.parse_args()


def clean(text):
        text = text.lower()
        text = re.sub(r"<br\s*/?>", " ", text)      # IMDB has HTML line breaks
        text = re.sub(r"[^a-z\s']", " ", text)      # keep letters and apostrophes
        return re.sub(r"\s+", " ", text).strip()


def predict(text, vectorizer, model):
        vec = vectorizer.transform([clean(text)])
        prob = model.predict_proba(vec)[0][1]
        return "positive" if prob > 0.5 else "negative", round(prob, 3)


def run(dataset_path: str):
    """
    Execute the full sentiment analysis pipeline end-to-end.

    Steps
    -----
    1. Load the CSV file at ``dataset_path`` into a :class:`pandas.DataFrame`.
    2. Derive a binary integer label column (1 = positive, 0 = negative)
       from the ``sentiment`` column.
    3. Apply :func:`clean` to the ``review`` column.
    4. Perform a stratified 80/20 train/test split (``random_state=42``).
    5. Fit a :class:`~sklearn.feature_extraction.text.TfidfVectorizer`
       (``max_features=50_000``, ``ngram_range=(1, 2)``,
       ``stop_words="english"``, ``min_df=2``) on the training text only,
       then transform both splits.
    6. Train a :class:`~sklearn.linear_model.LogisticRegression`
       (``max_iter=1000``, ``C=1.0``).
    7. Evaluate the model on the test set and print:

       - Accuracy score.
       - Per-class precision / recall / F1 (classification report).
       - Confusion matrix.

    8. Print the top 15 most positive and top 15 most negative n-grams
       based on the model's learned coefficients.
    9. Demonstrate :func:`predict` on two hard-coded example sentences.

    Raises
    ------
    FileNotFoundError
        If ``dataset_path`` does not point to an existing file.
    KeyError
        If the CSV is missing the ``review`` or ``sentiment`` column.
    """    
    # Load data
    df = pd.read_csv(dataset_path)
    df["label"] = (df["sentiment"] == "positive").astype(int)

    # Basic cleaning
    df["clean"] = df["review"].apply(clean)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

    # TF-IDF (fit on train only, to avoid leakage)
    vectorizer = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),                        # unigrams + bigrams
        stop_words="english",
        min_df=2,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train
    model = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(X_train_vec, y_train)

    # Evaluate
    preds = model.predict(X_test_vec)
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds, target_names=["negative", "positive"]))
    print(confusion_matrix(y_test, preds))

    # Inspect what the model learned
    import numpy as np
    names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]
    print("Top positive:", names[np.argsort(coefs)[-15:]][::-1])
    print("Top negative:", names[np.argsort(coefs)[:15]])

    # Try own text
    print(predict("I really enjoyed this movie.", vectorizer, model))
    print(predict("What a boring, terrible waste of time.", vectorizer, model))


if __name__ == "__main__":
    args = init()
    run(args.dataset_path)

