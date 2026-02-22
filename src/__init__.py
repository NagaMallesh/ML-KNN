"""
ML-KNN: K-Nearest Neighbors Movie Recommendation System

A production-ready KNN implementation from scratch for movie recommendations.
No sklearn KNN dependencies - built entirely from first principles.
"""

__version__ = "2.0.0"
__author__ = "Naga Malleswara Rao Maddali"

from .models.knn import KNearestNeighbors
from .models.movie_recommender import MovieRecommendationKNN

__all__ = ["KNearestNeighbors", "MovieRecommendationKNN"]
