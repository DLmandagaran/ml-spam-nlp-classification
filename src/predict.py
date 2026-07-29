import joblib
import re

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '[URL]', text, flags=re.MULTILINE)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_spam(raw_text):
    """
    Classifies a raw string message as Spam or Ham using TF-IDF pipeline.
    """
    artifact = joblib.load("models/spam_nlp_model.joblib")
    model = artifact["model"]
    tfidf = artifact["tfidf"]
    
    cleaned = clean_text(raw_text)
    vec = tfidf.transform([cleaned])
    
    prob = model.predict_proba(vec)[0, 1]
    is_spam = bool(prob >= 0.5)
    
    return {
        "text_input": raw_text,
        "classification": "SPAM" if is_spam else "HAM",
        "spam_probability": round(float(prob), 4)
    }

if __name__ == "__main__":
    test_msg1 = "URGENT! You have won a $1,000 Walmart gift card! Click http://claim-gift.com now!"
    test_msg2 = "Hey, are we still meeting for coffee at 2pm today?"
    
    print("Test Message 1:", predict_spam(test_msg1))
    print("Test Message 2:", predict_spam(test_msg2))
