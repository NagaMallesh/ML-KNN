"""
Models package containing custom KNN implementation and movie recommendation system.

Implements K-Nearest Neighbors from scratch without using sklearn's KNN algorithm.
"""

from .knn import KNearestNeighbors
from .movie_recommender import MovieRecommendationKNN

__all__ = ["KNearestNeighbors", "MovieRecommendationKNN"]

__version__ = "2.0.0"
