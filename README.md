# 🏷️ TagMate

**An e-commerce product text classification system using Natural Language Processing and Machine Learning**


TagMate reads a product description and predicts one of four categories: **Household**, **Books**, **Clothing & Accessories**, or **Electronics**. The best of three trained models (Linear SVM, **95.07% test accuracy**) runs behind a Flask API with a one-page web interface.

## Objectives

**General:** build a system that predicts a product's category from its description, using the best-performing model through a Flask API.

**Specific:**

1. Acquire and describe a labeled text dataset with at least 5,000 records.
2. Clean the data and normalize the text.
3. Convert the text into TF-IDF features without data leakage.
4. Train and compare three classification models.
5. Select and justify the best model.
6. Integrate it into a web application with input validation and error handling.

## System architecture

![TagMate system architecture](docs/architecture.png)

| Stage | Function | Files |
|---|---|---|
| 1. User interface | The user types, taps words, or picks an example | `templates/index.html`, `static/style.css` |
| 2. API request | The page sends the text to `POST /api/predict` | `static/app.js`, `app.py` |
| 3. Preprocessing | The text is validated, normalized, and turned into TF-IDF features | `classifier.py`, `preprocessing.py` |
| 4. Trained model | Linear SVM computes a score for each category | `models/best_model.pkl`, `models/tfidf_vectorizer.pkl` |
| 5. System output | The page shows the category and highlights its tile | `static/app.js` |

## Dataset

| Item | Details |
|---|---|
| Title | E-commerce text dataset (on Kaggle: Ecommerce Text Classification) |
| Author | Gautam (2019); Kaggle upload by saurabhshahane |
| Source | https://doi.org/10.5281/zenodo.3355823 |
| Kaggle | https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification |
| License | CC BY 4.0 |
| Size | 50,425 rows, 2 columns, no header row |
| Input | `description` (product title and description) |
| Target | `Category` (4 classes) |
| Original file | `data/IT4R10-Pajo-EcommerceTextClassification.csv` |
| Processed file | `data/IT4R10-Pajo-ProcessedDataset.csv` |

## Data preparation

| Step | Rows removed | Rows left |
|---|---|---|
| Raw data | | 50,425 |
| Missing description | 1 | 50,424 |
| Exact duplicates (22,622 found at first, plus 21 more after trimming spaces) | 22,643 | 27,781 |
| Same cleaned text with different labels | 6 | 27,775 |
| Repeated cleaned text | 409 | **27,366** |

| Category | Raw rows | After removing missing and exact duplicates |
|---|---|---|
| Household | 19,313 | 10,564 |
| Books | 11,820 | 6,235 |
| Clothing & Accessories | 8,671 | 5,674 |
| Electronics | 10,621 | 5,308 |

Household is the largest class, so macro F1 is checked as well as weighted scores.

## Text normalization

| Technique | Used | Reason |
|---|---|---|
| Lowercasing | Yes | "Book" and "book" become one word |
| Contraction expansion | Yes | "isn't" becomes "is not" |
| Punctuation and number removal | Yes | Removes symbols, sizes, and codes (model numbers are lost too) |
| Tokenization (NLTK `word_tokenize`) | Yes | Splits text into words |
| Stopword and single-letter removal | Yes | Removes words that say little about the category |
| Lemmatization (WordNet) | Yes | "shoes" becomes "shoe"; without part-of-speech tags, "running" stays |
| Stemming | No | Produces cut-off words that are harder to read |
| Spelling correction | No | May damage brand names |

Example: `The Men's Running Shoes aren't heavy! Pack of 2 pairs, sizes 7-11.`

| Stage | Output |
|---|---|
| Lowercasing | `the men's running shoes aren't heavy! pack of 2 pairs, sizes 7-11.` |
| Contraction expansion | `the men's running shoes are not heavy! pack of 2 pairs, sizes 7-11.` |
| Punctuation and number removal | `the men s running shoes are not heavy pack of pairs sizes` |
| Tokenization | `the, men, s, running, shoes, are, not, heavy, pack, of, pairs, sizes` |
| Stopword removal | `men, running, shoes, heavy, pack, pairs, sizes` |
| Lemmatization | `men, running, shoe, heavy, pack, pair, size` |

The notebook defines its own `preprocess_text` function. The web app uses `preprocessing.py`, which applies the same steps and also handles curly apostrophes. Both give identical output on all 27,366 processed descriptions.

## Feature extraction

**TF-IDF** (Term Frequency–Inverse Document Frequency) turns each description into numbers. Words that are important in one description but less common across all descriptions get higher weights.

| Setting | Value |
|---|---|
| N-grams | 1 to 2 (single words and word pairs such as "stainless steel") |
| Maximum features | 5,000 |
| Training matrix | 21,892 × 5,000 (99.07% zeros) |
| Testing matrix | 5,474 × 5,000 |

The vectorizer is fitted on the training data only. The test data is only transformed, which prevents data leakage.

## Model development

- Split: 80% training, 20% testing, stratified, `random_state=42`
- All models use the same split and the same features

| Model | Settings |
|---|---|
| Multinomial Naive Bayes | default |
| Logistic Regression | `max_iter=1000`, `random_state=42` |
| Linear SVM (`LinearSVC`) | `random_state=42` |

## Results

Test set of 5,474 descriptions. Precision, recall, and F1 are weighted averages.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| **Linear SVM** | **95.07%** | **95.07%** | **95.07%** | **95.06%** |
| Logistic Regression | 94.65% | 94.67% | 94.65% | 94.64% |
| Multinomial Naive Bayes | 92.82% | 92.89% | 92.82% | 92.81% |

**Linear SVM by category** (macro F1: 94.98%)

| Category | Precision | Recall | F1-score | Test rows |
|---|---|---|---|---|
| Books | 0.94 | 0.94 | 0.94 | 1,226 |
| Clothing & Accessories | 0.98 | 0.97 | 0.97 | 1,114 |
| Electronics | 0.94 | 0.92 | 0.93 | 1,046 |
| Household | 0.95 | 0.96 | 0.95 | 2,088 |

**Linear SVM confusion matrix** (rows are actual, columns are predicted)

| Actual \ Predicted | Books | Clothing | Electronics | Household |
|---|---|---|---|---|
| Books | **1157** | 8 | 16 | 45 |
| Clothing | 15 | **1079** | 6 | 14 |
| Electronics | 28 | 3 | **958** | 57 |
| Household | 29 | 15 | 34 | **2010** |

There are 270 errors. The largest is Electronics predicted as Household (57), likely because appliances and household goods share words.

## Best model

**Linear SVM** was selected because:

1. It has the highest test accuracy and F1-score.
2. It works well with high-dimensional, sparse text features.
3. It predicts quickly, which suits a web API.
4. The saved model and vectorizer together are under 1 MB.



## Installation

Built with Python 3.13. Internet is needed on the first run to download NLTK data.

```bash
git clone https://github.com/YnaCafs/Ecommerce_Classifier_Project.git
cd Ecommerce_Classifier_Project
python -m venv .venv
```

Windows (PowerShell):

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

macOS or Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000**.

**To retrain:** open `notebook/IT4R10-Pajo-MLModel.ipynb` and choose *Restart & Run All*. This overwrites the processed dataset and the saved model files.

Main libraries: Flask 3.1.3, scikit-learn 1.10.0, NLTK 3.10.4, joblib 1.6.0, pandas 3.1.2, NumPy 2.5.5, Matplotlib 3.11.2, seaborn 0.13.2.

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Web page |
| `POST` | `/api/predict` | Classify one description |

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Wireless bluetooth headphones"}'
```

```json
{"category": "Electronics", "needs_review": false}
```

Errors are returned as `{"error": "message"}`.

| Status | When |
|---|---|
| 400 | The request is not JSON with a `text` field |
| 413 | The request is larger than 64 KB |
| 422 | The text is empty, longer than 5,000 characters, has no meaningful words, or has no words known to the model |

## Project structure

```text
├── app.py              # Web page and prediction API
├── classifier.py       # Model loading, prediction, validation
├── preprocessing.py    # Text normalization for the web app
├── requirements.txt
├── data/               # Original and processed datasets
├── models/             # best_model.pkl, tfidf_vectorizer.pkl
├── notebook/           # IT4R10-Pajo-MLModel.ipynb
├── templates/          # index.html
├── static/             # app.js, style.css
└── docs/               # Architecture diagram and screenshots
```

## Limitations and recommendations

**Limitations**

- Only four categories; any other product is still forced into one of them
- Trained on one English e-commerce dataset
- Handbags are a weak area: only 7 of 57 cleaned descriptions containing "handbag" are labeled Clothing & Accessories
- Scores are not probabilities
- Near-duplicate listings may appear in both training and test data
- Built for local use, not public deployment

**Recommendations**

- Add more data for weak product types and consider an "Other" category
- Tune hyperparameters and the review threshold on a validation set
- Let users correct predictions and use the corrections in retraining
- Compare with transformer models
- Use a production server with authentication before public use

## References

- Gautam. (2019). *E commerce text dataset* (Version 2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.3355823
- Shahane, S. (n.d.). *Ecommerce text classification* [Data set]. Kaggle. https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification
- Libraries: [scikit-learn](https://scikit-learn.org), [NLTK](https://www.nltk.org), [Flask](https://flask.palletsprojects.com)
