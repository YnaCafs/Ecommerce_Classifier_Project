<div align="center">

# 🛒 TagMate

**Automated product category tagging for e-commerce listings**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-REST_API-000000?logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Linear_SVM-F7931E?logo=scikitlearn&logoColor=white)
![Accuracy](https://img.shields.io/badge/test_accuracy-95.05%25-0f766e)

Paste a product description and TagMate files it under
🏠 **Household** · 📚 **Books** · 👕 **Clothing & Accessories** · 🔌 **Electronics**

[Screen](#-one-simple-screen) • [Examples](#-example-descriptions) • [Quick start](#-quick-start) • [How it works](#-how-it-works) • [API](#-rest-api) • [Results](#-model-results)

</div>

---

## 🖼 One simple screen

Try an example, tap words or type your own, then press **Classify product**. The matching category tile lights up.

![TagMate home](docs/screenshots/home.png)

<details>
<summary><b>See a prediction</b></summary>

![Prediction](docs/screenshots/result_electronics.png)
</details>

<details>
<summary><b>See input validation</b></summary>

![Validation](docs/screenshots/validation_numbers.png)
</details>

## 🧪 Example descriptions

The example buttons use real records from the cleaned dataset, taken from the test split the model did not train on.

| Category | Description |
|---|---|
| 🏠 Household | Premier Stainless Steel Milk Boiler (1.5 Litre) Premier stainless steel cookware. Milk boiler. Capacity 1.5 litre. Rust proof. |
| 📚 Books | GATE 2019: Computer Science and IT Engineering - Previous Solved Papers |
| 👕 Clothing & Accessories | Seven Rocks Cotton Men's Hoodie Sweatshirt Jacket Black-Mustard |
| 🔌 Electronics | Tenda AC10 1200Mbps Wireless Smart Dual-Band Gigabit WiFi Router (Black) |

## 🚀 Quick start

```bash
git clone https://github.com/YnaCafs/Ecommerce_Classifier_Project.git
cd Ecommerce_Classifier_Project
python -m venv .venv
```

<details open>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
</details>

<details>
<summary><b>macOS / Linux</b></summary>

```bash
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
</details>

Open **http://127.0.0.1:5000**. NLTK data downloads automatically on the first run (internet needed once).

**Try it:** click an example above the input box, then press *Classify product*.

**Retrain:** open `notebook/IT4R10-Pajo-MLModel.ipynb` and choose *Restart & Run All*.

## ⚙ How it works

```mermaid
flowchart LR
    A[User interface] -->|text| B[Flask REST API]
    B --> C[Preprocessing]
    C --> D[TF-IDF<br/>5,000 features]
    D --> E[Linear SVM]
    E --> F[Category]
    F --> A
```

1. **Clean:** 50,425 rows → 27,366 unique, unambiguous descriptions
2. **Normalize:** lowercase, expand contractions, remove non-letters, tokenize, remove stopwords, lemmatize
3. **Vectorize:** TF-IDF unigrams and bigrams, fitted on training data only
4. **Train:** 80/20 stratified split, three models, 5-fold cross-validation
5. **Serve:** the notebook and the app import the same `preprocessing.py`

## 🔌 REST API

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Wireless bluetooth headphones"}'
```

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/predict` | Classify one description (up to 5,000 characters) |

Response: `{"category": "Electronics", "needs_review": false}`

## 📈 Model results

Test set of 5,474 products, weighted averages:

| Model | Accuracy | Precision | Recall | F1 | CV F1 |
|---|---|---|---|---|---|
| **Linear SVM** ✅ | **95.05%** | **95.06%** | **95.05%** | **95.04%** | **94.94%** |
| Logistic Regression | 94.67% | 94.69% | 94.67% | 94.66% | 94.61% |
| Multinomial Naive Bayes | 92.82% | 92.89% | 92.82% | 92.81% | 93.01% |

## 🗂 Project structure

```text
├── app.py                 # Web page and prediction API
├── classifier.py          # Model loading, prediction, validation
├── preprocessing.py       # Text normalization (shared with notebook)
├── requirements.txt
├── data/                  # Original and processed datasets
├── models/                # Model, vectorizer, metrics.json
├── notebook/              # IT4R10-Pajo-MLModel.ipynb
├── templates/             # The single page
├── static/                # CSS, JavaScript, figures
└── docs/                  # Documentation (PDF, DOCX) and screenshots
```

## ⚠ Limitations

- English descriptions from one marketplace, four fixed categories
- Some items are weak: handbags are rare in the data and can be misfiled
- Built for local use, not for public deployment

## 📚 Dataset

Gautam. (2019). *E commerce text dataset* (Version 2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.3355823 (CC BY 4.0). Also on [Kaggle](https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification).

---

<div align="center">IT414 Final Project · IT4R10 · Pajo</div>
