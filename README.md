# SMS & Email Spam NLP Classification (Kaggle Dataset)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-green)
![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn-orange)
![License](https://img.shields.io/badge/License-MIT-green)

A Natural Language Processing (NLP) text classification system evaluating **Multinomial Naive Bayes**, **Logistic Regression**, and **Support Vector Machines (SVM)** to detect spam messages from the Kaggle SMS Spam Collection dataset.

## 📌 Project Overview
Spam messaging poses security risks, phishing attempts, and clutter for users. 

This repository implements a modular text preprocessing pipeline featuring N-gram tokenization, **TF-IDF vectorization**, hyperparameter optimization, and probability scoring for real-time text inference.

---

## 📊 Dataset Information
- **Source**: Kaggle SMS Spam Collection Dataset.
- **Samples**: Text messages annotated with `ham` (legitimate) or `spam` (fraudulent/unsolicited).
- **Preprocessing**: Lowercasing, URL normalization (`[URL]`), punctuation stripping, and stop-word filtering.

---

## 🛠️ Repository Structure
```
ml-spam-nlp-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/spam.csv
├── src/
│   ├── data_loader.py
│   ├── train.py
│   └── predict.py
├── models/
│   └── spam_nlp_model.joblib
└── plots/
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── top_spam_words.png
```

---

## 🚀 Quick Start & Usage

### 1. Setup
```bash
git clone https://github.com/DLmandagaran/ml-spam-nlp-classification.git
cd ml-spam-nlp-classification
pip install -r requirements.txt
```

### 2. Train NLP Pipeline & Save Plots
```bash
python src/train.py
```

### 3. Real-Time Text Classification
```bash
python src/predict.py
```

---

## 📈 Performance Summary

- **ROC-AUC**: > 0.99
- **Accuracy**: > 98% across test partitions.
- **Top Discriminative Spam Markers**: `free`, `claim`, `urgent`, `cash`, `claim`, `win`.

### Visual Diagnostic Outputs:
- **Confusion Matrix**: Saved to [`plots/confusion_matrix.png`](plots/confusion_matrix.png)
- **ROC Curves**: Saved to [`plots/roc_curve.png`](plots/roc_curve.png)
- **Top Spam Keywords**: Saved to [`plots/top_spam_words.png`](plots/top_spam_words.png)

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for details.
