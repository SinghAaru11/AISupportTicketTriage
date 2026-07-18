"""
Track A: Content-Based Filtering Engine
Utilizes NLP (TF-IDF) on movie genres and tags to compute cosine similarity.
Includes fuzzy string matching for robust title input.
"""

import re
import difflib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.config import MOVIES_PATH, TAGS_PATH

def load_and_preprocess_data() -> pd.DataFrame:
    """
    Loads movies and tags data, merges them, and creates a combined feature string.
    Returns a DataFrame with ['movieId', 'title', 'genres', 'tags', 'combined_features'].
    """
    if not MOVIES_PATH.exists():
        # Return empty dataframe if data is missing
        return pd.DataFrame(columns=['movieId', 'title', 'genres', 'tag', 'combined_features'])
        
    movies = pd.read_csv(MOVIES_PATH)
    
    if TAGS_PATH.exists():
        tags = pd.read_csv(TAGS_PATH)
        # Group tags by movieId
        grouped_tags = tags.groupby('movieId')['tag'].apply(lambda x: ' '.join(x.dropna().astype(str))).reset_index()
        # Merge with movies
        df = pd.merge(movies, grouped_tags, on='movieId', how='left')
        df['tag'] = df['tag'].fillna('')
    else:
        df = movies.copy()
        df['tag'] = ''
        
    # Clean genres: replace '|' with spaces
    df['genres'] = df['genres'].str.replace('|', ' ', regex=False)
    
    # Combine genres and tags
    df['combined_features'] = df['genres'] + " " + df['tag']
    df['combined_features'] = df['combined_features'].apply(clean_text)
    
    return df

def clean_text(text: str) -> str:
    """
    Cleans text by converting to lowercase and removing punctuation.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

def compute_tfidf_matrix(df: pd.DataFrame):
    """
    Computes the TF-IDF sparse matrix for the combined features.
    """
    if df.empty:
        return None
    
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['combined_features'])
    
    return tfidf_matrix

def fuzzy_match_title(query: str, titles: list[str], cutoff: float = 0.6) -> str | None:
    """
    Finds the closest movie title match using fuzzy string matching.
    Returns the exact title if a match is found, else None.
    """
    if not query:
        return None
    matches = difflib.get_close_matches(query, titles, n=1, cutoff=cutoff)
    if matches:
        return matches[0]
    return None

def get_content_recommendations(title: str, df: pd.DataFrame, tfidf_matrix, top_n: int = 10) -> list[dict]:
    """
    Gets top_n movie recommendations based on content similarity.
    Returns a list of dictionaries with 'title', 'genres', 'score', and 'matched_title'.
    """
    if df.empty or tfidf_matrix is None:
        return []
        
    titles = df['title'].tolist()
    matched_title = fuzzy_match_title(title, titles)
    
    if not matched_title:
        return []
        
    idx = df[df['title'] == matched_title].index[0]
    
    # Dynamically compute similarity for just this movie vs all others
    target_vector = tfidf_matrix[idx]
    cosine_sim = cosine_similarity(target_vector, tfidf_matrix).flatten()
    
    sim_scores = list(enumerate(cosine_sim))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Exclude the movie itself
    sim_scores = [score for score in sim_scores if score[0] != idx][:top_n]
    
    recommendations = []
    for i, score in sim_scores:
        recommendations.append({
            'movieId': int(df.iloc[i]['movieId']),
            'title': df.iloc[i]['title'],
            'genres': df.iloc[i]['genres'],
            'matched_title': matched_title,
            'score': float(score)
        })
        
    return recommendations
