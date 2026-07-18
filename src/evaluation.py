import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import LinearSVC
import os
import sys

# Add parent directory to path so we can import config & nlp_engine
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import DATASET_PATH
from src.nlp_engine import clean_text, build_vectorizer

def evaluate_models():
    """Evaluates the pipeline using strict 80/20 train/test split."""
    print("--- Loading Dataset ---")
    if not DATASET_PATH.exists():
        print("Dataset not found. Please run data_generator.py first.")
        return

    df = pd.read_csv(DATASET_PATH)
    df['cleaned_message'] = df['message'].apply(clean_text)
    
    # 80/20 split
    X_train_text, X_test_text, y_train_cat, y_test_cat, y_train_prio, y_test_prio = train_test_split(
        df['cleaned_message'], 
        df['category'], 
        df['priority'], 
        test_size=0.2, 
        random_state=42
    )
    
    print("--- Building Vectorizer ---")
    vectorizer = build_vectorizer()
    
    # Fit ONLY on X_train to prevent data leakage
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)
    
    print("\n=== Category Classification Evaluation ===")
    cat_clf = LinearSVC(random_state=42)
    cat_clf.fit(X_train, y_train_cat)
    cat_preds = cat_clf.predict(X_test)
    print(f"Accuracy Score: {accuracy_score(y_test_cat, cat_preds):.4f}")
    print("Classification Report:")
    print(classification_report(y_test_cat, cat_preds))
    
    print("\n=== Priority Classification Evaluation ===")
    prio_clf = LinearSVC(random_state=42)
    prio_clf.fit(X_train, y_train_prio)
    prio_preds = prio_clf.predict(X_test)
    print(f"Accuracy Score: {accuracy_score(y_test_prio, prio_preds):.4f}")
    print("Classification Report:")
    print(classification_report(y_test_prio, prio_preds))

if __name__ == "__main__":
    evaluate_models()
