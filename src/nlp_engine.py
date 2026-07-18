import re
from sklearn.feature_extraction.text import TfidfVectorizer

def clean_text(text: str) -> str:
    """Removes punctuation and normalizes text to lowercase."""
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return text.strip()

def build_vectorizer() -> TfidfVectorizer:
    """Builds and returns a TfidfVectorizer removing english stopwords."""
    return TfidfVectorizer(stop_words='english', max_features=5000)
