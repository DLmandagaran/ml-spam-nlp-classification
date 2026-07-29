import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split

def clean_text(text):
    """
    Standard NLP text cleaning: lowercase, remove special symbols & URLs.
    """
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '[URL]', text, flags=re.MULTILINE)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_and_preprocess_data(data_path="data/raw/spam.csv", test_size=0.2, random_state=42):
    """
    Loads raw spam dataset, cleans raw text, encodes target ('spam'=1, 'ham'=0),
    and returns train/test splits.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Spam dataset not found at {data_path}")
        
    df = pd.read_csv(data_path)
    
    # Handle column names ('label', 'text') or Kaggle ('v1', 'v2')
    if 'v1' in df.columns and 'v2' in df.columns:
        df = df.rename(columns={'v1': 'label', 'v2': 'text'})
        
    df['cleaned_text'] = df['text'].apply(clean_text)
    df['target'] = df['label'].apply(lambda x: 1 if str(x).strip().lower() == 'spam' else 0)
    
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], df['target'], test_size=test_size, random_state=random_state, stratify=df['target']
    )
    
    return X_train, X_test, y_train, y_test
