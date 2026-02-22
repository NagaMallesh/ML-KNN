"""
K-Nearest Neighbors for Similarity Search & Recommendations

A production-ready KNN implementation from scratch for recommendation systems.
Focuses on similarity search using multiple distance metrics.
No sklearn dependencies - built entirely from first principles.
"""

import numpy as np
import pickle
import json
from datetime import datetime

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


class KNearestNeighbors:
    """
    K-Nearest Neighbors for Similarity Search (Recommendation Engine).
    
    This implementation focuses on finding similar items based on feature similarity,
    optimized for recommendation systems like movie recommendations.
    
    Features:
    - Multiple distance metrics (Euclidean, Manhattan, Minkowski, Cosine)
    - Efficient similarity search
    - Model persistence
    - Production-ready validation
    
    Use Cases:
    - Movie recommendations (find similar movies)
    - Product recommendations
    - Content-based filtering
    - Any similarity-based search
    """
    
    def __init__(self, n_neighbors=5, metric='euclidean', p=2):
        """
        Initialize KNN similarity search model.
        
        Args:
            n_neighbors (int): Number of similar items to find
            metric (str): Distance metric - 'euclidean', 'manhattan', 'minkowski', 'cosine'
            p (int): Power parameter for Minkowski distance (p=1: Manhattan, p=2: Euclidean)
        
        Examples:
            >>> # For movie recommendations with cosine similarity
            >>> knn = KNearestNeighbors(n_neighbors=10, metric='cosine')
            
            >>> # For Euclidean distance-based recommendations
            >>> knn = KNearestNeighbors(n_neighbors=5, metric='euclidean')
        """
        self.n_neighbors = n_neighbors
        self.metric = metric.lower()
        self.p = p
        
        # Training data storage (the items we search through)
        self.X_train = None
        self.y_train = None  # Optional metadata (e.g., ratings, labels)
        self.n_features = None
        self.n_samples = None
        
        # Validation
        self._validate_parameters()
    
    def _validate_parameters(self):
        """Validate initialization parameters."""
        if self.n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {self.n_neighbors}")
        
        valid_metrics = ['euclidean', 'manhattan', 'minkowski', 'cosine']
        if self.metric not in valid_metrics:
            raise ValueError(f"metric must be one of {valid_metrics}, got '{self.metric}'")
        
        if self.p < 1:
            raise ValueError(f"p must be >= 1 for Minkowski distance, got {self.p}")
    
    def fit(self, X, y=None):
        """
        Fit the KNN model by storing the item feature vectors.
        
        For recommendation systems, this stores all items (e.g., movies) that we'll search through
        to find similar items.
        
        Args:
            X (array-like): Item features, shape (n_items, n_features)
                           e.g., movie features like [popularity, rating, vote_count, ...]
            y (array-like, optional): Item metadata (e.g., ratings, labels) for reference
                                     Not required for similarity search
        
        Returns:
            self: Fitted model instance
        
        Examples:
            >>> # Fit with movie features
            >>> movie_features = np.array([[0.5, 0.8, 0.3], [0.2, 0.9, 0.7], ...])
            >>> knn.fit(movie_features)
        """
        # Convert to numpy arrays
        X = np.asarray(X, dtype=np.float64)
        
        # Validate input shapes
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        if X.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {X.shape}")
        
        # Store training data (the item database for search)
        self.X_train = X.copy()
        self.n_samples, self.n_features = X.shape
        
        # Store metadata if provided (optional)
        if y is not None:
            y = np.asarray(y)
            if len(X) != len(y):
                raise ValueError(f"X and y must have same length. Got {len(X)} and {len(y)}")
            self.y_train = y.copy()
        else:
            self.y_train = None
        
        print(f"✅ KNN similarity search index built")
        print(f"   Items indexed: {self.n_samples}")
        print(f"   Features per item: {self.n_features}")
        print(f"   Distance metric: {self.metric.capitalize()}")
        print(f"   k (neighbors to find): {self.n_neighbors}")
        
        return self
    
    def _compute_distance(self, x1, x2):
        """
        Compute distance between two samples based on selected metric.
        
        Args:
            x1 (array): First sample
            x2 (array): Second sample
        
        Returns:
            float: Distance between samples
        """
        if self.metric == 'euclidean':
            return np.sqrt(np.sum((x1 - x2) ** 2))
        
        elif self.metric == 'manhattan':
            return np.sum(np.abs(x1 - x2))
        
        elif self.metric == 'minkowski':
            return np.sum(np.abs(x1 - x2) ** self.p) ** (1 / self.p)
        
        elif self.metric == 'cosine':
            # Cosine distance = 1 - cosine similarity
            dot_product = np.dot(x1, x2)
            norm_x1 = np.linalg.norm(x1)
            norm_x2 = np.linalg.norm(x2)
            
            if norm_x1 == 0 or norm_x2 == 0:
                return 1.0  # Maximum distance for zero vectors
            
            cosine_sim = dot_product / (norm_x1 * norm_x2)
            return 1 - cosine_sim
        
        else:
            raise ValueError(f"Unknown metric: {self.metric}")
    
    def _get_neighbors(self, x):
        """
        Find k nearest neighbors for a single query item.
        
        Args:
            x (array): Query item feature vector
        
        Returns:
            tuple: (distances, indices) of k nearest neighbors (most similar items)
        """
        # Compute distances to all items in the index
        distances = np.array([self._compute_distance(x, x_train) for x_train in self.X_train])
        
        # Get indices of k nearest neighbors (smallest distances = most similar)
        k_indices = np.argsort(distances)[:self.n_neighbors]
        k_distances = distances[k_indices]
        
        return k_distances, k_indices
    
    def find_similar(self, X, n_neighbors=None, return_distance=True):
        """
        Find the most similar items to the query item(s).
        
        This is the primary method for similarity search in recommendation systems.
        
        Args:
            X (array-like): Query item(s) - can be single item or multiple items
                           Shape: (n_features,) for single item or (n_queries, n_features) for multiple
            n_neighbors (int, optional): Number of similar items to return.
                                        If None, uses self.n_neighbors
            return_distance (bool): Whether to return distances along with indices
        
        Returns:
            If return_distance=True: (distances, indices)
                - distances: array of shape (n_queries, k) - similarity distances
                - indices: array of shape (n_queries, k) - indices of similar items
            If return_distance=False: indices only
        
        Examples:
            >>> # Find 5 similar movies to a given movie
            >>> movie_features = np.array([0.5, 0.8, 0.3, 0.2])
            >>> distances, indices = knn.find_similar(movie_features, n_neighbors=5)
            >>> # indices contains the positions of the 5 most similar movies
        """
        if self.X_train is None:
            raise ValueError("Model not fitted. Call fit() before find_similar().")
        
        X = np.asarray(X, dtype=np.float64)
        
        # Determine number of neighbors
        k = n_neighbors if n_neighbors is not None else self.n_neighbors
        
        if k > self.n_samples:
            raise ValueError(f"n_neighbors ({k}) cannot be greater than number of items ({self.n_samples})")
        
        # Handle single item query
        if X.ndim == 1:
            if len(X) != self.n_features:
                raise ValueError(f"Expected {self.n_features} features, got {len(X)}")
            X = X.reshape(1, -1)
        
        # Validate dimensions
        if X.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {X.shape[1]}")
        
        # Find neighbors for all query items
        all_distances = []
        all_indices = []
        
        # Temporarily adjust n_neighbors for this search
        original_k = self.n_neighbors
        self.n_neighbors = k
        
        for x in X:
            distances, indices = self._get_neighbors(x)
            all_distances.append(distances)
            all_indices.append(indices)
        
        # Restore original k
        self.n_neighbors = original_k
        
        distances_array = np.array(all_distances)
        indices_array = np.array(all_indices)
        
        # Always return 2D arrays for consistent interface
        # Shape: (n_queries, k)
        
        if return_distance:
            return distances_array, indices_array
        else:
            return indices_array
    
    def kneighbors(self, X, n_neighbors=None, return_distance=True):
        """
        Alias for find_similar() - compatible with sklearn-like interface.
        
        Find the K-neighbors of a point.
        
        Args:
            X: Query sample(s)
            n_neighbors: Number of neighbors to find
            return_distance: Whether to return distances
        
        Returns:
            distances, indices or just indices
        """
        return self.find_similar(X, n_neighbors=n_neighbors, return_distance=return_distance)
    
    def get_similarity_scores(self, X, n_neighbors=None):
        """
        Get similarity scores (instead of distances) for query items.
        
        Converts distances to similarity scores in range [0, 1] where:
        - 1.0 = identical items (distance = 0)
        - Closer to 0 = more dissimilar items
        
        Args:
            X (array-like): Query item(s)
            n_neighbors (int, optional): Number of similar items
        
        Returns:
            tuple: (similarity_scores, indices)
                - similarity_scores: array of similarity scores [0, 1]
                - indices: indices of similar items
        
        Examples:
            >>> scores, indices = knn.get_similarity_scores(movie_features, n_neighbors=10)
            >>> # scores[0] is highest similarity, scores[-1] is lowest
        """
        distances, indices = self.find_similar(X, n_neighbors=n_neighbors, return_distance=True)
        
        # Convert distances to similarities: similarity = 1 / (1 + distance)
        # This ensures: distance=0 -> similarity=1.0, distance=inf -> similarity=0
        similarities = 1.0 / (1.0 + distances)
        
        return similarities, indices
    
    def save_model(self, filepath, format='pickle'):
        """
        Save the trained similarity search index to file.
        
        Args:
            filepath (str): Path to save the model
            format (str): 'pickle' or 'json'
        """
        if self.X_train is None:
            raise ValueError("No trained model to save. Call fit() first.")
        
        model_data = {
            'n_neighbors': self.n_neighbors,
            'metric': self.metric,
            'p': self.p,
            'X_train': self.X_train.tolist(),
            'y_train': self.y_train.tolist() if self.y_train is not None else None,
            'n_features': self.n_features,
            'n_samples': self.n_samples,
            'saved_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'version': '2.0.0',  # Updated version for similarity search focus
            'model_type': 'similarity_search'
        }
        
        if format == 'pickle':
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)
            print(f"✅ Model saved to {filepath} (pickle format)")
        
        elif format == 'json':
            with open(filepath, 'w') as f:
                json.dump(model_data, f, indent=2)
            print(f"✅ Model saved to {filepath} (JSON format)")
        
        else:
            raise ValueError(f"format must be 'pickle' or 'json', got '{format}'")
    
    @classmethod
    def load_model(cls, filepath, format='auto'):
        """
        Load a trained model from file.
        
        Args:
            filepath (str): Path to the model file
            format (str): 'pickle', 'json', or 'auto' to detect
        
        Returns:
            KNearestNeighbors: Loaded model instance
        """
        if format == 'auto':
            if filepath.endswith('.json'):
                format = 'json'
            elif filepath.endswith('.pkl') or filepath.endswith('.pickle'):
                format = 'pickle'
            else:
                raise ValueError("Cannot auto-detect format. Specify 'pickle' or 'json'")
        
        try:
            if format == 'pickle':
                with open(filepath, 'rb') as f:
                    model_data = pickle.load(f)
            elif format == 'json':
                with open(filepath, 'r') as f:
                    model_data = json.load(f)
            else:
                raise ValueError(f"format must be 'pickle' or 'json', got '{format}'")
            
            # Create new instance
            model = cls(
                n_neighbors=model_data['n_neighbors'],
                metric=model_data['metric'],
                p=model_data['p']
            )
            
            # Restore model state
            model.X_train = np.array(model_data['X_train'])
            
            # Handle y_train (might be None)
            if model_data.get('y_train') is not None:
                model.y_train = np.array(model_data['y_train'])
            else:
                model.y_train = None
            
            model.n_features = model_data['n_features']
            model.n_samples = model_data['n_samples']
            
            saved_at = model_data.get('saved_at', 'Unknown')
            model_type = model_data.get('model_type', 'similarity_search')
            
            print(f"✅ KNN {model_type} model loaded from {filepath}")
            print(f"   Saved at: {saved_at}")
            print(f"   Items indexed: {model.n_samples}, Features: {model.n_features}")
            print(f"   Configuration: k={model.n_neighbors}, metric={model.metric}")
            
            return model
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Model file not found: {filepath}")
        except Exception as e:
            raise ValueError(f"Error loading model: {e}")
    
    def get_params(self):
        """Get model parameters and status."""
        return {
            'n_neighbors': self.n_neighbors,
            'metric': self.metric,
            'p': self.p,
            'n_samples': self.n_samples,
            'n_features': self.n_features,
            'is_fitted': self.X_train is not None
        }
    
    def __repr__(self):
        """String representation of the model."""
        if self.X_train is None:
            status = "Not Fitted"
        else:
            status = f"Fitted - {self.n_samples} items indexed"
        
        return (f"KNearestNeighbors(n_neighbors={self.n_neighbors}, "
                f"metric='{self.metric}', p={self.p}) - {status}")
