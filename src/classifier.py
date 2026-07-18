import pandas as pd
import joblib
from sklearn.svm import LinearSVC
from .config import DATASET_PATH, MODEL_DIR
from .nlp_engine import clean_text, build_vectorizer

# Map categories to auto-responses
AUTO_RESPONSES = {
    "Technical": "Thank you for reaching out. A technical support agent will review your issue shortly.",
    "Billing": "We have received your billing inquiry. Please ensure your payment details are up to date on your account page.",
    "Logistics": "Your shipping/logistics query has been noted. You can track your order using the link in your confirmation email.",
    "Feedback": "Thank you for your feedback! We appreciate you taking the time to help us improve."
}

def train_models():
    """Trains the models and saves them to disk."""
    df = pd.read_csv(DATASET_PATH)
    df['cleaned_message'] = df['message'].apply(clean_text)
    
    vectorizer = build_vectorizer()
    X = vectorizer.fit_transform(df['cleaned_message'])
    
    cat_clf = LinearSVC(random_state=42)
    cat_clf.fit(X, df['category'])
    
    prio_clf = LinearSVC(random_state=42)
    prio_clf.fit(X, df['priority'])
    
    joblib.dump(vectorizer, MODEL_DIR / "vectorizer.pkl")
    joblib.dump(cat_clf, MODEL_DIR / "category_model.pkl")
    joblib.dump(prio_clf, MODEL_DIR / "priority_model.pkl")
    print("Models trained and saved successfully.")

def predict_ticket(message: str) -> dict:
    """Predicts category and priority for a new ticket, returning an auto-response."""
    try:
        vectorizer = joblib.load(MODEL_DIR / "vectorizer.pkl")
        cat_clf = joblib.load(MODEL_DIR / "category_model.pkl")
        prio_clf = joblib.load(MODEL_DIR / "priority_model.pkl")
    except FileNotFoundError:
        return {"error": "Models not found. Please train them first."}
        
    cleaned = clean_text(message)
    X = vectorizer.transform([cleaned])
    
    pred_cat = cat_clf.predict(X)[0]
    pred_prio = prio_clf.predict(X)[0]
    
    return {
        "category": pred_cat,
        "priority": pred_prio,
        "auto_response": AUTO_RESPONSES.get(pred_cat, "Thank you for your message.")
    }
