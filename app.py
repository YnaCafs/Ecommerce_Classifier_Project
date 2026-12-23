"""TagMate: one web page and one API endpoint for product classification."""
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from classifier import InputError, ProductClassifier

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
classifier = ProductClassifier()


def error(message, status=400):
    return jsonify({"error": message}), status


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "text" not in data:
        return error('Send JSON like {"text": "product description"}.')
    try:
        return jsonify(classifier.predict(data["text"]))
    except InputError as exc:
        return error(str(exc), 422)


@app.errorhandler(HTTPException)
def handle_http_error(exc):
    if request.path.startswith("/api/"):
        return error(exc.description, exc.code)
    return exc


if __name__ == "__main__":
    app.run()
