"""
Test Suite for ML-KNN Movie Recommendation System.

This module contains comprehensive unit tests for:
- KNearestNeighbors core functionality
- Distance metric calculations
- Model persistence (save/load)
- MovieRecommendationKNN wrapper
- Edge cases and error handling

Author: Naga Malleswara Rao Maddali
Date: February 21, 2026
"""

import unittest
import sys
import warnings
from pathlib import Path
import tempfile
import shutil
import os

import numpy as np
import pandas as pd
from scipy import sparse

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.knn import KNearestNeighbors
from src.models.movie_recommender import MovieRecommendationKNN

warnings.filterwarnings('ignore')


class TestKNearestNeighbors(unittest.TestCase):
    """Test cases for core KNearestNeighbors class."""
    
    def setUp(self):
        """Set up test data before each test."""
        np.random.seed(42)
        
        # Simple 2D test data
        self.X_train_simple = np.array([
            [1.0, 2.0],
            [2.0, 3.0],
            [3.0, 4.0],
            [10.0, 11.0],
            [11.0, 12.0]
        ])
        
        # Larger random dataset
        self.X_train_large = np.random.randn(100, 10)
        
        # Test query point
        self.X_test = np.array([[1.5, 2.5]])
    
    def test_initialization(self):
        """Test model initialization with different parameters."""
        # Default initialization
        knn = KNearestNeighbors()
        self.assertEqual(knn.n_neighbors, 5)
        self.assertEqual(knn.metric, 'euclidean')
        
        # Custom initialization
        knn = KNearestNeighbors(n_neighbors=10, metric='cosine')
        self.assertEqual(knn.n_neighbors, 10)
        self.assertEqual(knn.metric, 'cosine')
    
    def test_invalid_parameters(self):
        """Test initialization with invalid parameters."""
        # Invalid k
        with self.assertRaises(ValueError):
            KNearestNeighbors(n_neighbors=0)
        
        with self.assertRaises(ValueError):
            KNearestNeighbors(n_neighbors=-5)
        
        # Invalid metric
        with self.assertRaises(ValueError):
            KNearestNeighbors(metric='invalid_metric')
    
    def test_fit(self):
        """Test fitting the model."""
        knn = KNearestNeighbors(n_neighbors=3)
        knn.fit(self.X_train_simple)
        
        self.assertIsNotNone(knn.X_train)
        self.assertEqual(knn.X_train.shape, self.X_train_simple.shape)
        np.testing.assert_array_equal(knn.X_train, self.X_train_simple)
    
    def test_fit_with_labels(self):
        """Test fitting with optional labels."""
        knn = KNearestNeighbors(n_neighbors=3)
        y_train = np.array([0, 0, 1, 1, 1])
        knn.fit(self.X_train_simple, y_train)
        
        self.assertIsNotNone(knn.y_train)
        np.testing.assert_array_equal(knn.y_train, y_train)
    
    def test_euclidean_distance(self):
        """Test Euclidean distance calculation."""
        knn = KNearestNeighbors(n_neighbors=3, metric='euclidean')
        knn.fit(self.X_train_simple)
        
        distances, indices = knn.find_similar(self.X_test)
        
        # Check shapes
        self.assertEqual(distances.shape, (1, 3))
        self.assertEqual(indices.shape, (1, 3))
        
        # Nearest neighbor should be point [1.0, 2.0] (index 0)
        self.assertEqual(indices[0, 0], 0)
        
        # Check distance is reasonable
        expected_dist = np.sqrt((1.5-1.0)**2 + (2.5-2.0)**2)
        np.testing.assert_almost_equal(distances[0, 0], expected_dist, decimal=5)
    
    def test_cosine_distance(self):
        """Test cosine distance calculation."""
        knn = KNearestNeighbors(n_neighbors=2, metric='cosine')
        
        # Simple test data for cosine
        X_train = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0]
        ])
        X_test = np.array([[1.0, 0.1]])
        
        knn.fit(X_train)
        distances, indices = knn.find_similar(X_test, n_neighbors=2)
        
        # Nearest should be [1.0, 0.0] (smallest angle)
        self.assertEqual(indices[0, 0], 0)
    
    def test_manhattan_distance(self):
        """Test Manhattan distance calculation."""
        knn = KNearestNeighbors(n_neighbors=2, metric='manhattan')
        knn.fit(self.X_train_simple)
        
        distances, indices = knn.find_similar(self.X_test)
        
        # Check Manhattan distance calculation
        expected_dist = abs(1.5-1.0) + abs(2.5-2.0)
        np.testing.assert_almost_equal(distances[0, 0], expected_dist, decimal=5)
    
    def test_minkowski_distance(self):
        """Test Minkowski distance calculation."""
        knn = KNearestNeighbors(n_neighbors=2, metric='minkowski', p=3)
        knn.fit(self.X_train_simple)
        
        distances, indices = knn.find_similar(self.X_test)
        
        # Check Minkowski distance (p=3)
        expected_dist = (abs(1.5-1.0)**3 + abs(2.5-2.0)**3) ** (1/3)
        np.testing.assert_almost_equal(distances[0, 0], expected_dist, decimal=5)
    
    def test_multiple_queries(self):
        """Test predictions on multiple queries."""
        knn = KNearestNeighbors(n_neighbors=3)
        knn.fit(self.X_train_simple)
        
        X_test_multi = np.array([
            [1.5, 2.5],
            [10.5, 11.5]
        ])
        
        distances, indices = knn.find_similar(X_test_multi)
        
        # Check shapes
        self.assertEqual(distances.shape, (2, 3))
        self.assertEqual(indices.shape, (2, 3))
        
        # First query nearest to cluster [1,2,3]
        self.assertIn(indices[0, 0], [0, 1, 2])
        
        # Second query nearest to cluster [10,11]
        self.assertIn(indices[1, 0], [3, 4])
    
    def test_get_similarity_scores(self):
        """Test similarity score calculation."""
        knn = KNearestNeighbors(n_neighbors=3)
        knn.fit(self.X_train_simple)
        
        similarities, indices = knn.get_similarity_scores(self.X_test)
        
        # Similarities should be in [0, 1]
        self.assertTrue(np.all(similarities >= 0))
        self.assertTrue(np.all(similarities <= 1))
        
        # Higher similarity for closer points
        self.assertGreater(similarities[0, 0], similarities[0, -1])
    
    def test_kneighbors_alias(self):
        """Test that kneighbors() is an alias for find_similar()."""
        knn = KNearestNeighbors(n_neighbors=3)
        knn.fit(self.X_train_simple)
        
        result1 = knn.find_similar(self.X_test)
        result2 = knn.kneighbors(self.X_test)
        
        np.testing.assert_array_equal(result1[0], result2[0])
        np.testing.assert_array_equal(result1[1], result2[1])
    
    def test_custom_n_neighbors(self):
        """Test using different n_neighbors than initialized."""
        knn = KNearestNeighbors(n_neighbors=5)
        knn.fit(self.X_train_simple)
        
        distances, indices = knn.find_similar(self.X_test, n_neighbors=2)
        
        # Should return 2 neighbors even though model was initialized with 5
        self.assertEqual(distances.shape[1], 2)
        self.assertEqual(indices.shape[1], 2)
    
    def test_all_neighbors(self):
        """Test requesting all possible neighbors."""
        knn = KNearestNeighbors(n_neighbors=3)
        knn.fit(self.X_train_simple)
        
        # Request all 5 training points as neighbors
        distances, indices = knn.find_similar(self.X_test, n_neighbors=5)
        
        self.assertEqual(distances.shape[1], 5)
        self.assertEqual(indices.shape[1], 5)
    
    def test_too_many_neighbors(self):
        """Test requesting more neighbors than available."""
        knn = KNearestNeighbors(n_neighbors=10)
        knn.fit(self.X_train_simple)  # Only 5 training points
        
        with self.assertRaises(ValueError):
            knn.find_similar(self.X_test, n_neighbors=10)
    
    def test_save_load_model(self):
        """Test model persistence."""
        knn = KNearestNeighbors(n_neighbors=3, metric='cosine')
        knn.fit(self.X_train_simple)
        
        # Create temporary directory
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, 'test_knn.pkl')
            
            # Save model
            knn.save_model(model_path)
            self.assertTrue(os.path.exists(model_path))
            
            # Load model
            knn_loaded = KNearestNeighbors.load_model(model_path)
            
            # Check parameters
            self.assertEqual(knn_loaded.n_neighbors, knn.n_neighbors)
            self.assertEqual(knn_loaded.metric, knn.metric)
            
            # Check training data
            np.testing.assert_array_equal(knn_loaded.X_train, knn.X_train)
            
            # Check predictions match
            pred1 = knn.find_similar(self.X_test)
            pred2 = knn_loaded.find_similar(self.X_test)
            
            np.testing.assert_array_almost_equal(pred1[0], pred2[0])
            np.testing.assert_array_equal(pred1[1], pred2[1])
    
    def test_get_params(self):
        """Test getting model parameters."""
        knn = KNearestNeighbors(n_neighbors=7, metric='manhattan')
        params = knn.get_params()
        
        self.assertEqual(params['n_neighbors'], 7)
        self.assertEqual(params['metric'], 'manhattan')
        self.assertIn('n_samples', params)
        self.assertIn('n_features', params)
    
    def test_repr(self):
        """Test string representation."""
        knn = KNearestNeighbors(n_neighbors=5, metric='euclidean')
        repr_str = repr(knn)
        
        self.assertIn('KNearestNeighbors', repr_str)
        self.assertIn('n_neighbors=5', repr_str)
        self.assertIn('euclidean', repr_str)
    
    def test_unfitted_model(self):
        """Test using model before fitting."""
        knn = KNearestNeighbors()
        
        with self.assertRaises(ValueError):
            knn.find_similar(self.X_test)


class TestMovieRecommender(unittest.TestCase):
    """Test cases for MovieRecommendationKNN wrapper."""
    
    def setUp(self):
        """Set up test data."""
        # Create temporary movie data
        self.temp_dir = tempfile.mkdtemp()
        
        # Create sample movie dataset
        self.movies_df = pd.DataFrame({
            'title': ['Movie A', 'Movie B', 'Movie C', 'Movie D', 'Movie E'],
            'popularity_normalized': [0.8, 0.6, 0.9, 0.3, 0.7],
            'vote_average_normalized': [0.9, 0.7, 0.8, 0.4, 0.6],
            'vote_count_normalized': [0.7, 0.5, 0.6, 0.2, 0.4],
            'weighted_rating_normalized': [0.85, 0.65, 0.75, 0.35, 0.55]
        })
        
        self.csv_path = os.path.join(self.temp_dir, 'test_movies.csv')
        self.movies_df.to_csv(self.csv_path, index=False)
        
        # Create sample TF-IDF matrix
        self.tfidf_matrix = sparse.random(5, 10, density=0.3, random_state=42)
        self.tfidf_path = os.path.join(self.temp_dir, 'test_tfidf.npz')
        sparse.save_npz(self.tfidf_path, self.tfidf_matrix)
    
    def tearDown(self):
        """Clean up temporary files."""
        shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """Test recommender initialization."""
        recommender = MovieRecommendationKNN(n_neighbors=10, metric='cosine')
        
        self.assertEqual(recommender.n_neighbors, 10)
        self.assertEqual(recommender.metric, 'cosine')
        self.assertIsNone(recommender.df_movies)
    
    def test_load_data(self):
        """Test loading movie data."""
        recommender = MovieRecommendationKNN()
        recommender.load_data(self.csv_path, self.tfidf_path)
        
        self.assertIsNotNone(recommender.df_movies)
        self.assertEqual(len(recommender.df_movies), 5)
        self.assertIsNotNone(recommender.tfidf_matrix)
    
    def test_load_data_without_tfidf(self):
        """Test loading data without TF-IDF."""
        recommender = MovieRecommendationKNN()
        recommender.load_data(self.csv_path, tfidf_path=None)
        
        self.assertIsNotNone(recommender.df_movies)
        self.assertIsNone(recommender.tfidf_matrix)
    
    def test_fit(self):
        """Test fitting the recommender."""
        recommender = MovieRecommendationKNN()
        recommender.load_data(self.csv_path, self.tfidf_path)
        recommender.fit(include_tfidf=True, tfidf_weight=0.3)
        
        self.assertIsNotNone(recommender.knn_model)
        self.assertIsNotNone(recommender.knn_model.X_train)
    
    def test_find_similar_movies_by_title(self):
        """Test finding similar movies by title."""
        recommender = MovieRecommendationKNN(n_neighbors=3)
        recommender.load_data(self.csv_path, self.tfidf_path)
        recommender.fit(include_tfidf=False)
        
        recs = recommender.find_similar_movies('Movie A', n_recommendations=3)
        
        self.assertEqual(len(recs), 3)
        self.assertIn('title', recs.columns)
        self.assertIn('similarity_score', recs.columns)
        self.assertIn('rank', recs.columns)
        
        # Should not include the query movie itself
        self.assertNotIn('Movie A', recs['title'].values)
    
    def test_find_similar_movies_by_index(self):
        """Test finding similar movies by index."""
        recommender = MovieRecommendationKNN(n_neighbors=3)
        recommender.load_data(self.csv_path, self.tfidf_path)
        recommender.fit(include_tfidf=False)
        
        recs = recommender.find_similar_movies(movie_index=0, n_recommendations=2)
        
        self.assertEqual(len(recs), 2)
        self.assertNotEqual(recs.iloc[0]['title'], 'Movie A')
    
    def test_invalid_movie_title(self):
        """Test with non-existent movie title."""
        recommender = MovieRecommendationKNN()
        recommender.load_data(self.csv_path, self.tfidf_path)
        recommender.fit()
        
        with self.assertRaises(ValueError):
            recommender.find_similar_movies('Non-existent Movie')
    
    def test_save_load_recommender(self):
        """Test saving and loading recommender."""
        recommender = MovieRecommendationKNN(n_neighbors=5)
        recommender.load_data(self.csv_path, self.tfidf_path)
        recommender.fit(include_tfidf=True)
        
        model_path = os.path.join(self.temp_dir, 'recommender.pkl')
        recommender.save_model(model_path)
        
        loaded_recommender = MovieRecommendationKNN.load_model(model_path)
        
        self.assertEqual(loaded_recommender.n_neighbors, 5)
        self.assertIsNotNone(loaded_recommender.knn_model)
        
        # Compare recommendations
        recs1 = recommender.find_similar_movies('Movie A', n_recommendations=2)
        recs2 = loaded_recommender.find_similar_movies('Movie A', n_recommendations=2)
        
        pd.testing.assert_frame_equal(recs1, recs2)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""
    
    def test_single_training_sample(self):
        """Test with only one training sample."""
        knn = KNearestNeighbors(n_neighbors=1)
        X_train = np.array([[1.0, 2.0]])
        knn.fit(X_train)
        
        X_test = np.array([[1.5, 2.5]])
        distances, indices = knn.find_similar(X_test, n_neighbors=1)
        
        self.assertEqual(indices[0, 0], 0)
    
    def test_identical_points(self):
        """Test with identical training points."""
        knn = KNearestNeighbors(n_neighbors=2)
        X_train = np.array([
            [1.0, 2.0],
            [1.0, 2.0],
            [3.0, 4.0]
        ])
        knn.fit(X_train)
        
        X_test = np.array([[1.0, 2.0]])
        distances, indices = knn.find_similar(X_test, n_neighbors=2)
        
        # Distance to identical points should be 0
        np.testing.assert_almost_equal(distances[0, 0], 0.0)
    
    def test_high_dimensional_data(self):
        """Test with high-dimensional data."""
        np.random.seed(42)
        X_train = np.random.randn(50, 1000)
        X_test = np.random.randn(5, 1000)
        
        knn = KNearestNeighbors(n_neighbors=5)
        knn.fit(X_train)
        
        distances, indices = knn.find_similar(X_test)
        
        self.assertEqual(distances.shape, (5, 5))
        self.assertEqual(indices.shape, (5, 5))
    
    def test_sparse_features(self):
        """Test with sparse TF-IDF features."""
        # This is tested in TestMovieRecommender, but we can add more
        pass


def run_tests(verbose=True):
    """Run all tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestKNearestNeighbors))
    suite.addTests(loader.loadTestsFromTestCase(TestMovieRecommender))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2 if verbose else 1)
    result = runner.run(suite)
    
    return result


if __name__ == '__main__':
    print("=" * 70)
    print("ML-KNN Test Suite")
    print("=" * 70)
    
    result = run_tests(verbose=True)
    
    print("\n" + "=" * 70)
    print("Test Summary:")
    print(f"  Tests Run: {result.testsRun}")
    print(f"  Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"  Failures: {len(result.failures)}")
    print(f"  Errors: {len(result.errors)}")
    print("=" * 70)
    
    sys.exit(0 if result.wasSuccessful() else 1)
