"""Loads the trained model and turns raw text into a prediction."""
from pathlib import Path

import joblib
import numpy as np

from preprocessing import preprocess_text

MODEL_DIR = Path(__file__).parent / "models"
MAX_CHARS = 5000
# A prediction is marked unsure when the top two decision scores are this close.
REVIEW_GAP = 0.5


class InputError(ValueError):
    """Raised when the text cannot be classified."""


class ProductClassifier:
    def __init__(self):
        self.model = joblib.load(MODEL_DIR / "best_model.pkl")
        self.vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
        preprocess_text("warm up")  # load NLTK data now, not on the first request

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise InputError("Please enter a product description.")
        text = text.strip()
        if len(text) > MAX_CHARS:
            raise InputError(f"Description is too long (maximum {MAX_CHARS:,} characters).")
        cleaned = preprocess_text(text)
        if not cleaned:
            raise InputError("No meaningful words found. Describe the product in English words.")
        features = self.vectorizer.transform([cleaned])
        if features.nnz == 0:
            raise InputError("None of these words are known to the model. Try a fuller description.")

        scores = self.model.decision_function(features)[0]
        second, best = np.sort(scores)[-2:]
        return {
            "category": str(self.model.classes_[scores.argmax()]),
            "needs_review": bool(best - second < REVIEW_GAP or best < 0),
        }
