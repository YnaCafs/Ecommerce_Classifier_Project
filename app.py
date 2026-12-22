import re
import joblib
import nltk
from flask import Flask, render_template, request
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

app = Flask(__name__)

# Load saved model and TF-IDF vectorizer
model = joblib.load("models/best_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

contractions = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "cannot", "won't": "will not", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "it's": "it is", "that's": "that is", "i'm": "i am",
    "you're": "you are", "they're": "they are", "we're": "we are"
}

def preprocess_text(text):
    text = text.lower()
    for word, expanded in contractions.items():
        text = re.sub(r"\b" + word + r"\b", expanded, text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and len(t) > 1]
    return " ".join(tokens)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    user_text = ""

    if request.method == "POST":
        user_text = request.form.get("description", "").strip()
        if user_text:
            cleaned = preprocess_text(user_text)
            features = tfidf.transform([cleaned])
            prediction = model.predict(features)[0]

    return render_template("index.html", prediction=prediction, user_text=user_text)

if __name__ == "__main__":
    app.run(debug=True)