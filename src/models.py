from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

import config


def make_vectorizer(ngram):
    #fit on training rows only to prevent data leakage
    return TfidfVectorizer(ngram_range=config.NGRAMS[ngram], **config.TFIDF)


def make_model(name, params):
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "naive_bayes":
        return MultinomialNB(**params)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=3000, random_state=config.SEED, **params)
    if name == "random_forest":
        return RandomForestClassifier(n_jobs=-1, random_state=config.SEED, **params)
    raise ValueError(f"unknown model: {name}")


def describe(name, ngram, params):
    # readable lables for the run
    p = " ".join(f"{k}={v}" for k, v in params.items())
    return f"{name} [{ngram}] {p}".strip()
