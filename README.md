# E-commerce Text Classifier

A machine learning web application that classifies e-commerce product descriptions into four categories (**Household**, **Books**, **Clothing & Accessories**, and **Electronics**) using TF-IDF vectorization and a **Linear SVM (`LinearSVC`)** model served with **Flask**.

## Project Overview

This project walks through the end-to-end NLP and machine learning pipeline—from data extraction and cleaning to model comparison, serialization, and web deployment:

1. **Data Cleaning:** Removed missing values, stripped whitespace, and dropped duplicate entries, reducing the raw dataset from `50,425` rows to `27,781` unique product descriptions.
2. **Text Preprocessing:** Lowercased text, expanded common contractions, removed non-alphabetic characters, tokenized with NLTK, removed English stopwords, and applied WordNet lemmatization.
3. **Feature Extraction:** Partitioned the dataset using an 80/20 stratified train-test split and transformed text into 5,000 unigram and bigram features using `TfidfVectorizer`.
4. **Model Training & Selection:** Evaluated three classifiers—**Multinomial Naive Bayes**, **Logistic Regression**, and **Linear SVM (`LinearSVC`)**—on Accuracy, Precision, Recall, and Weighted F1-score. **Linear SVM** was selected as the best-performing model for high-dimensional sparse TF-IDF data.
5. **Web Deployment:** Built an interactive Flask web app with clickable keyword chips, category-coded preset examples, a live word counter, and animated predictions.

## Project Structure

```text
IT414-Ecommerce-Classifier-Pajo/
├── app.py                                   # Flask backend and inference pipeline
├── requirements.txt                         # Python dependencies
├── README.md                                # Project documentation
├── data/
│   ├── IT4R10-Pajo-EcommerceTextClassification.csv
│   └── IT4R10-Pajo-ProcessedDataset.csv
├── models/
│   ├── best_model.pkl                       # Saved LinearSVC model
│   └── tfidf_vectorizer.pkl                 # Saved TfidfVectorizer
├── notebooks/
│   └── ...                                  # Exploration, preprocessing, and training notebook
├── static/
│   └── style.css                            # Styling, category themes, and animations
└── templates/
    └── index.html                           # Interactive frontend interface


    Tech Stack
Language: Python 3.13

Data & NLP: Pandas, NumPy, NLTK, Scikit-learn, Joblib

Visualization: Matplotlib, Seaborn

Web Framework: Flask, HTML5, CSS3, JavaScript

Getting Started
1. Clone the repository
Bash
git clone https://github.com/YnaCafs/Ecommerce_Classifier_Project.git
cd IT414-Ecommerce-Classifier-Pajo
2. Create and activate a virtual environment
PowerShell
python -m venv .venv
.venv\Scripts\activate
3. Install dependencies
PowerShell
pip install -r requirements.txt
4. Download required NLTK data (if running for the first time)
PowerShell
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
5. Run the Flask web app
PowerShell
python app.py
Open your browser and go to http://127.0.0.1:5000.

Usage
Try an example: Click one of the four category preset buttons (Household, Books, Clothing & Accessories, Electronics) to load a sample description.

Tap to add words: Click keyword chips (e.g., + wireless, + paperback, + cotton, + kitchen) to quickly build a description.

Type your own: Enter any custom product description into the text box and click Classify Product.

