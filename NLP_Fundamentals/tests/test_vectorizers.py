import numpy as np
import pytest

from src.preprocessing import tokenize
from src.vectorizers import CountVectorizer, TfidfVectorizer, make_ngrams

DOCS = ["I loved this movie", "This movie was terrible", "not good, not funny"]


def test_tokenize_keeps_negation():
    assert tokenize("I didn't like it") == ["not", "like"]


def test_ngrams():
    assert make_ngrams(["a", "b", "c"], (1, 2)) == ["a", "b", "c", "a b", "b c"]


def test_bow_counts():
    v = CountVectorizer()
    X = v.fit_transform(["good good bad"])
    assert X[0, v.vocabulary_["good"]] == 2
    assert X[0, v.vocabulary_["bad"]] == 1


def test_tfidf_rows_are_unit_length():
    X = TfidfVectorizer().fit_transform(DOCS)
    assert np.allclose(np.linalg.norm(X, axis=1), 1.0)


def test_tfidf_matches_sklearn():
    sk = pytest.importorskip("sklearn.feature_extraction.text")
    mine = TfidfVectorizer()
    X = mine.fit_transform(DOCS)
    ref = sk.TfidfVectorizer(analyzer=mine.analyze)
    R = ref.fit_transform(DOCS).toarray()
    assert mine.terms_ == list(ref.get_feature_names_out())
    assert np.allclose(X, R)
