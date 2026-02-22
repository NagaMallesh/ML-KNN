"""
Movie Recommendation Model using Custom KNN Similarity Search

This module provides a high-level interface for movie recommendations
using our custom KNN similarity search implementation (no sklearn).
"""

import numpy as np
import pandas as pd
import pickle
from scipy import sparse
from .knn import KNearestNeighbors

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


class MovieRecommendationKNN:
    """
    Movie recommendation system using custom KNN similarity search.
    
    Features:
    - Content-based filtering using movie features
    - Hybrid approach combining numeric and text features
    - Multiple distance metrics support (Euclidean, Cosine, Manhattan)
    - Model persistence
    - Comprehensive evaluation metrics
    
    Use Cases:
    - Find similar movies based on features
    - Content-based recommendations
    - Movie discovery based on preferences
    """
    
    def __init__(self, n_neighbors=5, metric='euclidean'):
        """
        Initialize movie recommendation KNN model.
        
        Args:
            n_neighbors (int): Number of similar movies to find
            metric (str): Distance metric for similarity
                         - 'euclidean': Standard distance
                         - 'cosine': Good for text/content similarity
                         - 'manhattan': L1 distance
        
        Examples:
            >>> # For cosine similarity (good with text features)
            >>> recommender = MovieRecommendationKNN(n_neighbors=10, metric='cosine')
            
            >>> # For Euclidean distance
            >>> recommender = MovieRecommendationKNN(n_neighbors=5, metric='euclidean')
        """
        self.n_neighbors = n_neighbors
        self.metric = metric
        
        # Initialize KNN similarity search model
        self.knn_model = KNearestNeighbors(
            n_neighbors=n_neighbors,
            metric=metric
        )
        
        # Data storage
        self.df_movies = None
        self.features_matrix = None
        self.movie_titles = None
        self.movie_ids = None
        self.feature_names = None
        
        # TF-IDF storage
        self.tfidf_matrix = None
        self.use_tfidf = False
        self.fitted_with_tfidf = False  # Track what features were used in fit
        self.fitted_tfidf_weight = 0.0
        
        print(f"🎬 Movie Recommendation System initialized")
        print(f"   Algorithm: KNN Similarity Search")
        print(f"   k={n_neighbors}, metric={metric}")
    
    def load_data(self, csv_path=None, tfidf_path=None):
        """
        Load movie data from preprocessed CSV.
        
        Args:
            csv_path (str): Path to preprocessed movie CSV
            tfidf_path (str): Path to TF-IDF matrix (optional)
        """
        default_csv = '../data/processed/movies_knn_ready.csv'
        csv_path = csv_path or default_csv
        
        try:
            self.df_movies = pd.read_csv(csv_path)
            print(f"✅ Loaded {len(self.df_movies)} movies from {csv_path}")
            
            # Extract metadata
            self.movie_titles = self.df_movies['title'].values
            if 'id' in self.df_movies.columns:
                self.movie_ids = self.df_movies['id'].values
            
            # Identify feature columns (numeric ones with _normalized suffix)
            numeric_features = [col for col in self.df_movies.columns if col.endswith('_normalized')]
            
            if len(numeric_features) == 0:
                raise ValueError("No normalized features found. Expected columns ending with '_normalized'")
            
            self.feature_names = numeric_features
            self.features_matrix = self.df_movies[numeric_features].values
            
            print(f"   Numeric features ({len(numeric_features)}): {numeric_features}")
            print(f"   Feature matrix shape: {self.features_matrix.shape}")
            
            # Load TF-IDF if provided
            if tfidf_path:
                self._load_tfidf(tfidf_path)
            
            return self
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Data file not found: {csv_path}")
        except Exception as e:
            raise ValueError(f"Error loading data: {e}")
    
    def _load_tfidf(self, tfidf_path='../output/tfidf_matrix.npz'):
        """
        Load TF-IDF matrix for text features.
        
        Args:
            tfidf_path (str): Path to TF-IDF matrix
        """
        try:
            self.tfidf_matrix = sparse.load_npz(tfidf_path)
            print(f"✅ Loaded TF-IDF matrix: {self.tfidf_matrix.shape}")
            print(f"   Sparsity: {(1 - self.tfidf_matrix.nnz / (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1])) * 100:.2f}%")
            self.use_tfidf = True
        except Exception as e:
            print(f"⚠️  Could not load TF-IDF matrix: {e}")
            print("   Continuing with numeric features only")
            self.use_tfidf = False
    
    def prepare_features(self, include_tfidf=True, tfidf_weight=0.3):
        """
        Prepare combined feature matrix.
        
        Args:
            include_tfidf (bool): Whether to include TF-IDF features
            tfidf_weight(float): Weight for TF-IDF features (0-1)
        
        Returns:
            Combined feature matrix
        """
        if include_tfidf and self.use_tfidf and self.tfidf_matrix is not None:
            # Combine numeric and text features
            # Scale TF-IDF by weight
            tfidf_dense = self.tfidf_matrix.toarray() * tfidf_weight
            
            # Scale numeric features by (1 - tfidf_weight)
            numeric_scaled = self.features_matrix * (1 - tfidf_weight)
            
            # Concatenate
            combined = np.hstack([numeric_scaled, tfidf_dense])
            
            print(f"\n🔧 Combined feature matrix created:")
            print(f"   Numeric features: {self.features_matrix.shape[1]} (weight: {1-tfidf_weight:.2f})")
            print(f"   TF-IDF features: {tfidf_dense.shape[1]} (weight: {tfidf_weight:.2f})")
            print(f"   Total features: {combined.shape[1]}")
            
            return combined
        else:
            print(f"\n🔧 Using numeric features only: {self.features_matrix.shape[1]} features")
            return self.features_matrix
    
    def fit(self, include_tfidf=True, tfidf_weight=0.3):
        """
        Fit the KNN similarity search model on movie features.
        
        Args:
            include_tfidf (bool): Whether to include TF-IDF features
            tfidf_weight (float): Weight for TF-IDF features
        
        Returns:
            self: Fitted recommender instance
        """
        if self.df_movies is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        # Prepare features
        X = self.prepare_features(include_tfidf=include_tfidf, tfidf_weight=tfidf_weight)
        
        # Optional: use weighted_rating or vote_average as metadata (not used for similarity search)
        y = None
        if 'weighted_rating_normalized' in self.df_movies.columns:
            y = self.df_movies['weighted_rating_normalized'].values
        elif 'vote_average_normalized' in self.df_movies.columns:
            y = self.df_movies['vote_average_normalized'].values
        
        # Fit KNN similarity search model
        print(f"\n🎯 Building KNN similarity search index...")
        self.knn_model.fit(X, y)
        
        # Store configuration used for fitting
        self.fitted_with_tfidf = include_tfidf and self.use_tfidf
        self.fitted_tfidf_weight = tfidf_weight if self.fitted_with_tfidf else 0.0
        
        return self
    
    def find_similar_movies(self, movie_title=None, movie_index=None, n_recommendations=10):
        """
        Find similar movies to a given movie.
        
        Args:
            movie_title (str): Title of the movie (optional)
            movie_index (int): Index of the movie (optional)
            n_recommendations (int): Number of recommendations
        
        Returns:
            DataFrame with recommended movies
        """
        if movie_title is None and movie_index is None:
            raise ValueError("Provide either movie_title or movie_index")
        
        # Find movie index
        if movie_title is not None:
            # Find exact or partial match
            matches = self.df_movies[self.df_movies['title'].str.contains(movie_title, case=False, na=False)]
            
            if len(matches) == 0:
                raise ValueError(f"Movie '{movie_title}' not found")
            
            if len(matches) > 1:
                print(f"\n⚠️  Multiple matches found for '{movie_title}':")
                for idx, title in enumerate(matches['title'].head(5)):
                    print(f"   {idx + 1}. {title}")
                print(f"   Using first match: {matches.iloc[0]['title']}")
            
            movie_index = matches.index[0]
            selected_title = matches.iloc[0]['title']
        else:
            if movie_index < 0 or movie_index >= len(self.df_movies):
                raise ValueError(f"movie_index must be between 0 and {len(self.df_movies)-1}")
            selected_title = self.movie_titles[movie_index]
        
        print(f"\n🎬 Finding movies similar to: '{selected_title}'")
        
        # Get features for this movie using the same configuration as fit()
        X = self.prepare_features(
            include_tfidf=self.fitted_with_tfidf,
            tfidf_weight=self.fitted_tfidf_weight
        )
        query_features = X[movie_index].reshape(1, -1)
        
        # Find k+1 nearest neighbors (including the movie itself)
        distances, indices = self.knn_model.find_similar(
            query_features, 
            n_neighbors=n_recommendations+1,
            return_distance=True
        )
        
        # Remove the first result (the movie itself)
        distances = distances[0][1:n_recommendations+1]
        indices = indices[0][1:n_recommendations+1]
        
        # Create recommendations DataFrame
        recommendations = []
        
        for i, (idx, dist) in enumerate(zip(indices, distances)):
            rec = {
                'rank': i + 1,
                'title': self.movie_titles[idx],
                'distance': dist,
                'similarity_score': 1 / (1 + dist)  # Convert distance to similarity
            }
            
            # Add metadata if available
            if 'release_year' in self.df_movies.columns:
                rec['year'] = int(self.df_movies.iloc[idx]['release_year'])
            
            # Add denormalized ratings (estimate original scale 0-10)
            if 'vote_average_normalized' in self.df_movies.columns:
                normalized_rating = self.df_movies.iloc[idx]['vote_average_normalized']
                # Denormalize: assuming original range was 0-10
                rec['rating'] = round(normalized_rating * 10, 1)
            
            # Add popularity (denormalized estimate)
            if 'popularity_normalized' in self.df_movies.columns:
                rec['popularity'] = round(self.df_movies.iloc[idx]['popularity_normalized'] * 100, 1)
            
            recommendations.append(rec)
        
        df_recommendations = pd.DataFrame(recommendations)
        
        return df_recommendations
    
    def get_recommendations_by_features(self, features_dict, n_recommendations=10):
        """
        Get movie recommendations based on desired features.
        
        Args:
            features_dict (dict): Dictionary of feature values
            n_recommendations (int): Number of recommendations
        
        Returns:
            DataFrame with recommended movies
        """
        # Create feature vector from dict
        feature_vector = []
        
        for feat_name in self.feature_names:
            # Extract base feature name (remove _normalized suffix)
            base_name = feat_name.replace('_normalized', '')
            
            if base_name in features_dict:
                # Assume values are already normalized or normalize them
                feature_vector.append(features_dict[base_name])
            else:
                # Use median value
                feature_vector.append(0.5)
        
        query_features = np.array(feature_vector).reshape(1, -1)
        
        # Find nearest neighbors
        distances, indices = self.knn_model.find_similar(
            query_features,
            n_neighbors=n_recommendations,
            return_distance=True
        )
        
        distances = distances[0][:n_recommendations]
        indices = indices[0][:n_recommendations]
        
        # Create recommendations
        recommendations = []
        
        for i, (idx, dist) in enumerate(zip(indices, distances)):
            rec = {
                'rank': i + 1,
                'title': self.movie_titles[idx],
                'distance': dist,
                'similarity_score': 1 / (1 + dist)
            }
            
            # Add metadata (map normalized versions to readable names)
            # Map normalized column names to readable display names
            metadata_mappings = {
                'vote_average_normalized': 'rating',
                'popularity_normalized': 'popularity',
                'release_year': 'year'
            }
            
            for source_col, display_name in metadata_mappings.items():
                if source_col in self.df_movies.columns:
                    value = self.df_movies.iloc[idx][source_col]
                    # Denormalize rating to 0-10 scale for display
                    if source_col == 'vote_average_normalized':
                        rec[display_name] = round(value * 10, 2)
                    else:
                        rec[display_name] = value
            
            recommendations.append(rec)
        
        df_recommendations = pd.DataFrame(recommendations)
        
        return df_recommendations
    
    def _is_relevant(self, query_idx, candidate_idx, rating_threshold=0.1, year_threshold=10):
        """
        Determine if a candidate movie is relevant to the query movie.
        
        Relevance is based on:
        - Similar ratings (within threshold)
        - Similar release year (within threshold)
        
        Args:
            query_idx (int): Index of query movie
            candidate_idx (int): Index of candidate movie
            rating_threshold (float): Rating similarity threshold (normalized scale)
            year_threshold (int): Year proximity threshold
        
        Returns:
            bool: True if candidate is relevant to query
        """
        query_rating = self.df_movies.iloc[query_idx]['vote_average_normalized']
        candidate_rating = self.df_movies.iloc[candidate_idx]['vote_average_normalized']
        
        query_year = self.df_movies.iloc[query_idx]['release_year']
        candidate_year = self.df_movies.iloc[candidate_idx]['release_year']
        
        # Check rating similarity
        rating_similar = abs(query_rating - candidate_rating) <= rating_threshold
        
        # Check year proximity
        year_similar = abs(query_year - candidate_year) <= year_threshold
        
        # Relevant if both conditions are met
        return rating_similar and year_similar
    
    def _precision_at_k(self, query_idx, recommended_indices, k=10, rating_threshold=0.1, year_threshold=10):
        """
        Calculate Precision@K: ratio of relevant items in top K recommendations.
        
        Args:
            query_idx (int): Index of query movie
            recommended_indices (array): Indices of recommended movies
            k (int): Number of top recommendations to consider
            rating_threshold (float): Rating similarity threshold
            year_threshold (int): Year proximity threshold
        
        Returns:
            float: Precision@K score [0, 1]
        """
        top_k = recommended_indices[:k]
        relevant_count = sum(
            self._is_relevant(query_idx, idx, rating_threshold, year_threshold)
            for idx in top_k
        )
        return relevant_count / k if k > 0 else 0.0
    
    def _recall_at_k(self, query_idx, recommended_indices, k=10, rating_threshold=0.1, year_threshold=10, 
                    sample_size=1000):
        """
        Calculate Recall@K: ratio of relevant items retrieved out of all relevant items.
        
        Note: For efficiency, samples the dataset to estimate total relevant items.
        
        Args:
            query_idx (int): Index of query movie
            recommended_indices (array): Indices of recommended movies
            k (int): Number of top recommendations to consider
            rating_threshold (float): Rating similarity threshold
            year_threshold (int): Year proximity threshold
            sample_size (int): Number of items to sample for estimating total relevant
        
        Returns:
            float: Recall@K score [0, 1]
        """
        # Sample the dataset for efficiency (instead of checking all 8000+ movies)
        n_items = len(self.df_movies)
        if n_items <= sample_size:
            sample_indices = range(n_items)
        else:
            np.random.seed(query_idx)  # Consistent sampling for same query
            sample_indices = np.random.choice(n_items, sample_size, replace=False)
        
        # Find relevant items in the sample (excluding the query itself)
        total_relevant = sum(
            self._is_relevant(query_idx, i, rating_threshold, year_threshold)
            for i in sample_indices
            if i != query_idx
        )
        
        if total_relevant == 0:
            return 0.0
        
        # Count relevant items in top K
        top_k = recommended_indices[:k]
        relevant_in_k = sum(
            self._is_relevant(query_idx, idx, rating_threshold, year_threshold)
            for idx in top_k
        )
        
        return relevant_in_k / total_relevant
    
    def _ndcg_at_k(self, query_idx, recommended_indices, k=10, rating_threshold=0.1, year_threshold=10):
        """
        Calculate Normalized Discounted Cumulative Gain@K (NDCG@K).
        
        NDCG measures ranking quality by giving higher weight to relevant items
        that appear earlier in the recommendation list.
        
        Args:
            query_idx (int): Index of query movie
            recommended_indices (array): Indices of recommended movies
            k (int): Number of top recommendations to consider
            rating_threshold (float): Rating similarity threshold
            year_threshold (int): Year proximity threshold
        
        Returns:
            float: NDCG@K score [0, 1]
        """
        top_k = recommended_indices[:k]
        
        # Calculate DCG (Discounted Cumulative Gain)
        dcg = 0.0
        for i, idx in enumerate(top_k):
            relevance = 1 if self._is_relevant(query_idx, idx, rating_threshold, year_threshold) else 0
            # DCG formula: sum(rel_i / log2(i + 2))
            dcg += relevance / np.log2(i + 2)
        
        # Calculate Ideal DCG (best possible ranking)
        # Find all relevant items and sort them at the top
        all_relevances = [
            1 if self._is_relevant(query_idx, i, rating_threshold, year_threshold) else 0
            for i in range(len(self.df_movies))
            if i != query_idx
        ]
        ideal_relevances = sorted(all_relevances, reverse=True)[:k]
        
        idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_relevances))
        
        # NDCG = DCG / IDCG
        return dcg / idcg if idcg > 0 else 0.0
    
    def _hit_rate_at_k(self, query_idx, recommended_indices, k=10, rating_threshold=0.1, year_threshold=10):
        """
        Calculate Hit Rate@K: whether at least one relevant item appears in top K.
        
        Args:
            query_idx (int): Index of query movie
            recommended_indices (array): Indices of recommended movies
            k (int): Number of top recommendations to consider
            rating_threshold (float): Rating similarity threshold
            year_threshold (int): Year proximity threshold
        
        Returns:
            int: 1 if hit, 0 otherwise
        """
        top_k = recommended_indices[:k]
        for idx in top_k:
            if self._is_relevant(query_idx, idx, rating_threshold, year_threshold):
                return 1
        return 0
    
    def _diversity_score(self, recommended_indices, features_matrix=None):
        """
        Calculate diversity of recommendations based on pairwise distances.
        
        Higher diversity means recommendations are more varied.
        
        Args:
            recommended_indices (array): Indices of recommended movies
            features_matrix (array): Precomputed feature matrix (optional)
        
        Returns:
            float: Average pairwise distance (diversity score)
        """
        if len(recommended_indices) < 2:
            return 0.0
        
        # Use provided features or get from trained model
        if features_matrix is None:
            features_matrix = self.knn_model.X_train
        
        rec_features = features_matrix[recommended_indices]
        
        # Calculate pairwise distances
        distances = []
        for i in range(len(rec_features)):
            for j in range(i + 1, len(rec_features)):
                if self.metric == 'cosine':
                    # Cosine distance
                    dist = 1 - np.dot(rec_features[i], rec_features[j]) / (
                        np.linalg.norm(rec_features[i]) * np.linalg.norm(rec_features[j]) + 1e-10
                    )
                else:
                    # Euclidean distance
                    dist = np.linalg.norm(rec_features[i] - rec_features[j])
                distances.append(dist)
        
        return np.mean(distances) if distances else 0.0
    
    def evaluate_model(self, test_size=0.2, random_state=42, k_values=[5, 10, 20], 
                      rating_threshold=0.1, year_threshold=10):
        """
        Evaluate model performance using comprehensive recommendation quality metrics.
        
        Metrics calculated:
        - Precision@K: Ratio of relevant items in top K recommendations
        - Recall@K: Ratio of relevant items retrieved from all relevant
        - NDCG@K: Normalized Discounted Cumulative Gain (ranking quality)
        - Hit Rate@K: Whether at least one relevant item in top K
        - Diversity: Average pairwise distance of recommendations
        - Coverage: Percentage of items that can be recommended
        - Average Similarity: Mean similarity score of recommendations
        
        Relevance is defined as movies with similar ratings and release years.
        
        Args:
            test_size (float): Proportion of data for testing
            random_state (int): Random seed
            k_values (list): Different K values to evaluate
            rating_threshold (float): Rating similarity threshold (normalized)
            year_threshold (int): Year proximity threshold
        
        Returns:
            dict: Comprehensive evaluation metrics
        """
        if self.df_movies is None:
            raise ValueError("No data loaded. Call load_data() and fit() first.")
        
        # Prepare features
        X = self.prepare_features(include_tfidf=self.fitted_with_tfidf, 
                                 tfidf_weight=self.fitted_tfidf_weight)
        
        # Train-test split
        np.random.seed(random_state)
        n_samples = len(X)
        n_test = int(n_samples * test_size)
        
        indices = np.random.permutation(n_samples)
        test_indices = indices[:n_test]
        
        print(f"\n📊 Evaluating recommendation quality on {n_test} test movies...")
        print(f"   Relevance criteria: Rating ±{rating_threshold*10:.1f}, Year ±{year_threshold}")
        
        # Initialize metric accumulators for each K
        metrics_by_k = {k: {
            'precision': [],
            'recall': [],
            'ndcg': [],
            'hit_rate': [],
            'diversity': []
        } for k in k_values}
        
        avg_similarities = []
        recommended_items = set()
        
        # Evaluate on sample
        sample_size = min(100, n_test)
        for test_idx in test_indices[:sample_size]:
            query = X[test_idx].reshape(1, -1)
            
            # Find K neighbors (excluding the movie itself)
            max_k = max(k_values) + 1
            similarities, indices_found = self.knn_model.get_similarity_scores(
                query, n_neighbors=max_k
            )
            
            # Remove the first one (the movie itself)
            if len(similarities.shape) == 1:
                similarities = similarities[1:]
                indices_found = indices_found[1:]
            else:
                similarities = similarities[0][1:]
                indices_found = indices_found[0][1:]
            
            avg_similarities.append(np.mean(similarities[:self.n_neighbors]))
            
            # Calculate metrics for each K
            for k in k_values:
                top_k_indices = indices_found[:k]
                
                # Track coverage
                recommended_items.update(top_k_indices)
                
                # Calculate metrics
                precision = self._precision_at_k(test_idx, top_k_indices, k, 
                                                rating_threshold, year_threshold)
                recall = self._recall_at_k(test_idx, top_k_indices, k, 
                                          rating_threshold, year_threshold)
                ndcg = self._ndcg_at_k(test_idx, top_k_indices, k, 
                                      rating_threshold, year_threshold)
                hit = self._hit_rate_at_k(test_idx, top_k_indices, k, 
                                         rating_threshold, year_threshold)
                diversity = self._diversity_score(top_k_indices, features_matrix=X)
                
                metrics_by_k[k]['precision'].append(precision)
                metrics_by_k[k]['recall'].append(recall)
                metrics_by_k[k]['ndcg'].append(ndcg)
                metrics_by_k[k]['hit_rate'].append(hit)
                metrics_by_k[k]['diversity'].append(diversity)
        
        # Calculate coverage
        coverage = len(recommended_items) / n_samples
        
        # Aggregate metrics
        results = {
            'avg_similarity': np.mean(avg_similarities),
            'std_similarity': np.std(avg_similarities),
            'coverage': coverage,
            'n_test': sample_size,
            'total_items': n_samples
        }
        
        # Add metrics for each K
        for k in k_values:
            results[f'precision@{k}'] = np.mean(metrics_by_k[k]['precision'])
            results[f'recall@{k}'] = np.mean(metrics_by_k[k]['recall'])
            results[f'ndcg@{k}'] = np.mean(metrics_by_k[k]['ndcg'])
            results[f'hit_rate@{k}'] = np.mean(metrics_by_k[k]['hit_rate'])
            results[f'diversity@{k}'] = np.mean(metrics_by_k[k]['diversity'])
        
        # Print results
        print(f"\n{'='*70}")
        print(f"📈 RECOMMENDATION QUALITY METRICS")
        print(f"{'='*70}")
        
        print(f"\n🎯 Overall Metrics:")
        print(f"   Average Similarity    : {results['avg_similarity']:.4f} ± {results['std_similarity']:.4f}")
        print(f"   Coverage              : {results['coverage']:.2%} ({len(recommended_items)}/{n_samples} items)")
        
        for k in k_values:
            print(f"\n📊 Metrics @ K={k}:")
            print(f"   Precision@{k:<2}         : {results[f'precision@{k}']:.4f}")
            print(f"   Recall@{k:<2}            : {results[f'recall@{k}']:.4f}")
            print(f"   NDCG@{k:<2}              : {results[f'ndcg@{k}']:.4f}")
            print(f"   Hit Rate@{k:<2}          : {results[f'hit_rate@{k}']:.2%}")
            print(f"   Diversity@{k:<2}         : {results[f'diversity@{k}']:.4f}")
        
        print(f"\n{'='*70}")
        
        # Interpretation
        avg_precision = np.mean([results[f'precision@{k}'] for k in k_values])
        avg_ndcg = np.mean([results[f'ndcg@{k}'] for k in k_values])
        
        print(f"\n💡 Interpretation:")
        if avg_precision > 0.5 and avg_ndcg > 0.6:
            print(f"   ✅ Excellent - High precision and ranking quality")
        elif avg_precision > 0.3 and avg_ndcg > 0.4:
            print(f"   ✅ Good - Moderate recommendation quality")
        else:
            print(f"   ⚠️  Fair - Consider adjusting features, thresholds, or K")
        
        print(f"\n📝 Notes:")
        print(f"   • Relevance: Movies with similar ratings (±{rating_threshold*10:.1f}) and years (±{year_threshold})")
        print(f"   • Higher Precision = More relevant recommendations")
        print(f"   • Higher NDCG = Better ranking of relevant items")
        print(f"   • Higher Diversity = More varied recommendations")
        
        return results
    
    def plot_recommendations(self, movie_title, n_recommendations=10, show=True):
        """
        Visualize recommendations with similarity scores.
        
        Args:
            movie_title (str): Title of the reference movie
            n_recommendations (int): Number of recommendations to show
        """
        if not HAS_MATPLOTLIB:
            print("Matplotlib not available. Cannot create visualization.")
            return None, None
        
        # Get recommendations
        recommendations = self.find_similar_movies(movie_title=movie_title, n_recommendations=n_recommendations)
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(12, 8))
        
        y_pos = np.arange(len(recommendations))
        similarity_scores = recommendations['similarity_score'].values
        
        bars = ax.barh(y_pos, similarity_scores, color=plt.cm.viridis(similarity_scores))
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(recommendations['title'].values)
        ax.invert_yaxis()
        ax.set_xlabel('Similarity Score', fontweight='bold')
        ax.set_title(f'Top {n_recommendations} Movies Similar to "{movie_title}"', 
                     fontweight='bold', fontsize=14)
        ax.set_xlim(0, 1)
        
        # Add value labels
        for i, (idx, score) in enumerate(zip(y_pos, similarity_scores)):
            ax.text(score + 0.02, idx, f'{score:.3f}', 
                   va='center', fontweight='bold', fontsize=9)
        
        plt.tight_layout()
        if show:
            plt.show()

        return fig, ax
    
    def save_model(self, filepath):
        """Save the trained recommendation model."""
        if self.knn_model.X_train is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        model_data = {
            'knn_params': self.knn_model.get_params(),
            'feature_names': self.feature_names,
            'use_tfidf': self.use_tfidf,
            'n_neighbors': self.n_neighbors,
            'metric': self.metric,
            'fitted_with_tfidf': self.fitted_with_tfidf,
            'fitted_tfidf_weight': self.fitted_tfidf_weight,
            # Save movie data
            'df_movies': self.df_movies,
            'movie_titles': self.movie_titles,
            'movie_ids': self.movie_ids,
            'features_matrix': self.features_matrix,
            'tfidf_matrix': self.tfidf_matrix
        }
        
        # Save KNN model separately
        knn_path = filepath.replace('.pkl', '_knn.pkl')
        self.knn_model.save_model(knn_path, format='pickle')
        
        # Save metadata
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"✅ Recommendation model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath):
        """
        Load a trained recommendation model.
        
        Args:
            filepath (str): Path to the model file
        
        Returns:
            MovieRecommendationKNN: Loaded model instance
        """
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            # Create new instance
            model = cls(
                n_neighbors=model_data['n_neighbors'],
                metric=model_data['metric']
            )
            
            model.feature_names = model_data['feature_names']
            model.use_tfidf = model_data['use_tfidf']
            model.fitted_with_tfidf = model_data.get('fitted_with_tfidf', False)
            model.fitted_tfidf_weight = model_data.get('fitted_tfidf_weight', 0.0)
            
            # Restore movie data
            model.df_movies = model_data.get('df_movies')
            model.movie_titles = model_data.get('movie_titles')
            model.movie_ids = model_data.get('movie_ids')
            model.features_matrix = model_data.get('features_matrix')
            model.tfidf_matrix = model_data.get('tfidf_matrix')
            
            # Load KNN model
            knn_path = filepath.replace('.pkl', '_knn.pkl')
            model.knn_model = KNearestNeighbors.load_model(knn_path, format='pickle')
            
            print(f"✅ Recommendation model loaded successfully")
            
            return model
            
        except Exception as e:
            raise ValueError(f"Error loading model: {e}")
