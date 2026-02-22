"""
Utility Functions for ML-KNN Movie Recommendation System.

This module provides helper functions for:
- Model generation and comparison
- Data loading and preprocessing
- Visualization and reporting
- Performance evaluation

Author: Naga Malleswara Rao Maddali
Date: February 21, 2026
"""

from .model_generator import (
    create_knn_model,
    compare_multiple_models,
    run_demo_mode,
    generate_recommendation_report
)

__all__ = [
    'create_knn_model',
    'compare_multiple_models',
    'run_demo_mode',
    'generate_recommendation_report'
]
