"""
Track B: Collaborative Filtering Engine
Utilizes User-User Memory-Based Collaborative Filtering.
Computes User-User Cosine Similarity and predicts ratings using the weighted neighborhood sum equation.
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.config import RATINGS_PATH, MOVIES_PATH

def load_cf_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads ratings and movies datasets.
    """
    if not RATINGS_PATH.exists() or not MOVIES_PATH.exists():
        return pd.DataFrame(), pd.DataFrame()
        
    ratings = pd.read_csv(RATINGS_PATH)
    movies = pd.read_csv(MOVIES_PATH)
    return ratings, movies

def build_user_item_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Builds the User-Item matrix from ratings data.
    """
    if ratings.empty:
        return pd.DataFrame()
        
    user_item_matrix = ratings.pivot(index='userId', columns='movieId', values='rating').fillna(0)
    return user_item_matrix

def compute_user_similarity(user_item_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Computes User-User Cosine Similarity.
    """
    if user_item_matrix.empty:
        return pd.DataFrame()
        
    # cosine_similarity returns a numpy array, wrap in DataFrame
    sim = cosine_similarity(user_item_matrix)
    sim_df = pd.DataFrame(sim, index=user_item_matrix.index, columns=user_item_matrix.index)
    return sim_df

def get_cf_recommendations(user_id: int, user_item_matrix: pd.DataFrame, 
                           user_sim_df: pd.DataFrame, movies: pd.DataFrame, 
                           top_n: int = 10) -> list[dict]:
    """
    Gets Top-N recommendations for a given user using the weighted neighborhood sum equation:
    r_ui = sum(s_uv * r_vi) / sum(|s_uv|)
    Excludes movies the target user has already rated.
    Returns normalized scores (0.0 to 1.0 scale).
    """
    if user_item_matrix.empty or user_sim_df.empty or movies.empty:
        return []
        
    if user_id not in user_item_matrix.index:
        # COLD START: Return top-rated movies globally
        # Replace 0s with NaN to avoid skewing the mean
        matrix_no_zeros = user_item_matrix.replace(0, np.nan)
        mean_ratings = matrix_no_zeros.mean()
        top_movies = mean_ratings.sort_values(ascending=False).head(top_n)
        
        pred_df = pd.DataFrame({
            'movieId': top_movies.index,
            'score': top_movies.values / 5.0 # Normalize
        })
        
        result = pd.merge(pred_df, movies, on='movieId', how='left')
        recommendations = []
        for _, row in result.iterrows():
            recommendations.append({
                'movieId': int(row['movieId']),
                'title': row['title'],
                'score': float(row['score']),
                'is_cold_start': True
            })
        return recommendations
        
    # Get user's ratings (0 means unrated in our matrix)
    user_ratings = user_item_matrix.loc[user_id]
    unrated_movies = user_ratings[user_ratings == 0].index
    
    # Get similarity scores for the target user against all other users
    sim_scores = user_sim_df[user_id]
    
    # Prediction: r_ui = (S dot R) / sum(|S|)
    R_unrated = user_item_matrix[unrated_movies]
    
    # Calculate numerator: sum(s_uv * r_vi)
    numerator = sim_scores.dot(R_unrated)
    
    # Calculate denominator: sum(|s_uv|)
    # Only sum for users who have actually rated the movie (r_vi > 0)
    mask = (R_unrated > 0).astype(int)
    denominator = np.abs(sim_scores).dot(mask)
    
    # Avoid division by zero
    predicted_ratings = np.where(denominator == 0, 0, numerator / denominator)
    
    # Normalize to 0.0 - 1.0 scale (Max rating is 5.0)
    predicted_ratings_norm = predicted_ratings / 5.0
    
    # Create DataFrame for easier sorting
    pred_df = pd.DataFrame({
        'movieId': unrated_movies,
        'score': predicted_ratings_norm
    })
    
    # Sort and get top N
    pred_df = pred_df.sort_values(by='score', ascending=False).head(top_n)
    
    # Merge with movies to get titles
    result = pd.merge(pred_df, movies, on='movieId', how='left')
    
    recommendations = []
    for _, row in result.iterrows():
        recommendations.append({
            'movieId': int(row['movieId']),
            'title': row['title'],
            'score': float(row['score'])
        })
        
    return recommendations
