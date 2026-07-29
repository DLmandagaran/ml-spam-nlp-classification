import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

from data_loader import load_and_preprocess_data

def train_nlp_model():
    print("Loading and cleaning NLP text dataset...")
    X_train_text, X_test_text, y_train, y_test = load_and_preprocess_data()
    
    # TF-IDF Feature Extraction
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words='english')
    X_train_vec = tfidf.fit_transform(X_train_text)
    X_test_vec = tfidf.transform(X_test_text)
    
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(C=1.0, random_state=42),
        "Support Vector Classifier": SVC(kernel='linear', probability=True, random_state=42)
    }
    
    best_model = None
    best_auc = 0.0
    best_model_name = ""
    
    os.makedirs("models", exist_ok=True)
    os.makedirs("plots", exist_ok=True)
    
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)
        probs = model.predict_proba(X_test_vec)[:, 1]
        auc = roc_auc_score(y_test, probs)
        
        print(f"\n--- {name} ---")
        print(f"ROC AUC: {auc:.4f}")
        print(classification_report(y_test, preds, target_names=["Ham", "Spam"]))
        
        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_model_name = name
            
    print(f"\nSelected Top NLP Classifier: {best_model_name} (ROC AUC = {best_auc:.4f})")
    
    # Save Pipeline Artifact
    artifact = {
        "model": best_model,
        "tfidf": tfidf,
        "model_name": best_model_name
    }
    joblib.dump(artifact, "models/spam_nlp_model.joblib")
    print("NLP Model pipeline saved to models/spam_nlp_model.joblib")
    
    # Generate Plots
    best_preds = best_model.predict(X_test_vec)
    
    # 1. Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test, best_preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", cbar=False,
                xticklabels=["Ham", "Spam"],
                yticklabels=["Ham", "Spam"])
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("plots/confusion_matrix.png", dpi=300)
    plt.close()
    
    # 2. ROC Curves
    plt.figure(figsize=(7, 5))
    for name, model in models.items():
        probs = model.predict_proba(X_test_vec)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("NLP Models ROC Curve Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/roc_curve.png", dpi=300)
    plt.close()
    
    # 3. Top Spam Words (Feature Importance / Coefficients)
    if hasattr(best_model, "coef_"):
        feature_names = np.array(tfidf.get_feature_names_out())
        coefs = best_model.coef_[0]
        top_spam_indices = np.argsort(coefs)[-15:]
        
        plt.figure(figsize=(8, 6))
        plt.barh(range(len(top_spam_indices)), coefs[top_spam_indices], color="crimson")
        plt.yticks(range(len(top_spam_indices)), feature_names[top_spam_indices])
        plt.title(f"Top 15 Indicative Spam Words ({best_model_name})")
        plt.xlabel("Log-Odds Coefficient")
        plt.tight_layout()
        plt.savefig("plots/top_spam_words.png", dpi=300)
        plt.close()

if __name__ == "__main__":
    train_nlp_model()
