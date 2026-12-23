"""Text normalization shared by the training notebook and the Flask system.

Both import this file, so new input is transformed exactly like the training data.
"""
import re

import nltk

NLTK_PACKAGES = {
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
}


def ensure_nltk_data():
    """Download the NLTK resources on first run only."""
    for package, path in NLTK_PACKAGES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.data.find(path + ".zip")
            except LookupError:
                nltk.download(package, quiet=True)


ensure_nltk_data()

from nltk.corpus import stopwords          # noqa: E402
from nltk.stem import WordNetLemmatizer    # noqa: E402
from nltk.tokenize import word_tokenize    # noqa: E402

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "cannot", "won't": "will not", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "it's": "it is", "that's": "that is", "i'm": "i am",
    "you're": "you are", "they're": "they are", "we're": "we are",
}


def normalization_steps(text):
    """Return every intermediate stage, for explanation and for the UI."""
    lowered = str(text).lower().replace("\u2019", "'")
    expanded = lowered
    for short, full in CONTRACTIONS.items():
        expanded = re.sub(r"\b" + short + r"\b", full, expanded)
    letters_only = re.sub(r"[^a-z\s]", " ", expanded)
    tokens = word_tokenize(letters_only)
    no_stopwords = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    lemmas = [LEMMATIZER.lemmatize(t) for t in no_stopwords]
    return {
        "Lowercasing": lowered,
        "Contraction expansion": expanded,
        "Punctuation and number removal": " ".join(letters_only.split()),
        "Tokenization": tokens,
        "Stopword removal": no_stopwords,
        "Lemmatization": lemmas,
    }


def preprocess_text(text):
    return " ".join(normalization_steps(text)["Lemmatization"])
