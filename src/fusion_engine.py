"""
Hybrid Fusion Engine
Merges recommendations from Track A (Content-Based) and Track B (Collaborative Filtering)
using a linear combination: alpha * ScoreA + beta * ScoreB
"""

def get_hybrid_recommendations(rec_a: list[dict], rec_b: list[dict], alpha: float, beta: float, top_n: int = 10) -> list[dict]:
    """
    Fuses the recommendations from both tracks.
    Returns a sorted list of dictionaries with 'title' and 'score'.
    """
    merged_scores = {}
    titles = {}
    
    # Process Track A
    for item in rec_a:
        movie_id = item['movieId']
        merged_scores[movie_id] = merged_scores.get(movie_id, 0.0) + (alpha * item['score'])
        titles[movie_id] = item['title']
        
    # Process Track B
    for item in rec_b:
        movie_id = item['movieId']
        merged_scores[movie_id] = merged_scores.get(movie_id, 0.0) + (beta * item['score'])
        titles[movie_id] = item['title']
        
    # Convert back to list of dicts
    hybrid_recs = []
    for movie_id, score in merged_scores.items():
        hybrid_recs.append({
            'movieId': movie_id,
            'title': titles[movie_id],
            'score': score
        })
        
    # Sort and take top N
    hybrid_recs = sorted(hybrid_recs, key=lambda x: x['score'], reverse=True)[:top_n]
    
    return hybrid_recs
