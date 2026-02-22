"""
Model Generator and Utilities for KNN Movie Recommendation System.

This module provides factory functions and utilities for creating,
training, and comparing KNN recommendation models.

Functions:
    - create_knn_model: Factory function to create and train KNN models
    - compare_multiple_models: Compare different KNN configurations
    - run_demo_mode: Interactive demo of the recommendation system
    - generate_recommendation_report: Create detailed performance reports

Author: Naga Malleswara Rao Maddali
Date: February 21, 2026
"""

import os
import sys
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.knn import KNearestNeighbors
from src.models.movie_recommender import MovieRecommendationKNN

warnings.filterwarnings('ignore')


def create_knn_model(
    n_neighbors: int = 10,
    metric: str = 'cosine',
    data_path: Optional[str] = None,
    tfidf_path: Optional[str] = None,
    include_tfidf: bool = True,
    tfidf_weight: float = 0.3,
    auto_fit: bool = True,
    verbose: bool = True
) -> MovieRecommendationKNN:
    """
    Factory function to create and optionally train a KNN recommendation model.
    
    Parameters:
    -----------
    n_neighbors : int, default=10
        Number of nearest neighbors to consider
        
    metric : str, default='cosine'
        Distance metric to use ('euclidean', 'cosine', 'manhattan', 'minkowski')
        
    data_path : str, optional
        Path to preprocessed movie data CSV
        If None, uses default path
        
    tfidf_path : str, optional  
        Path to TF-IDF matrix NPZ file
        If None, uses default path
        
    include_tfidf : bool, default=True
        Whether to include TF-IDF text features
        
    tfidf_weight : float, default=0.3
        Weight for TF-IDF features (0-1)
        
    auto_fit : bool, default=True
        Whether to automatically fit the model on data
        
    verbose : bool, default=True
        Whether to print progress information
        
    Returns:
    --------
    model : MovieRecommendationKNN
        Initialized (and optionally fitted) recommendation model
        
    Examples:
    ---------
    >>> # Create and train model with defaults
    >>> model = create_knn_model()
    >>> 
    >>> # Create model with custom configuration
    >>> model = create_knn_model(
    ...     n_neighbors=15,
    ...     metric='euclidean',
    ...     tfidf_weight=0.5
    ... )
    >>> 
    >>> # Create model without auto-fitting
    >>> model = create_knn_model(auto_fit=False)
    >>> model.load_data(data_path='custom/path.csv')
    >>> model.fit()
    """
    if verbose:
        print("=" * 70)
        print("KNN Movie Recommendation Model Generator")
        print("=" * 70)
        print(f"Configuration:")
        print(f"  - K Neighbors: {n_neighbors}")
        print(f"  - Distance Metric: {metric}")
        print(f"  - Include TF-IDF: {include_tfidf}")
        print(f"  - TF-IDF Weight: {tfidf_weight}")
        print("=" * 70)
    
    # Initialize model
    model = MovieRecommendationKNN(
        n_neighbors=n_neighbors,
        metric=metric
    )
    
    if auto_fit:
        # Determine data paths
        if data_path is None:
            base_path = Path(__file__).parent.parent.parent
            data_path = base_path / "data" / "processed" / "movies_knn_ready.csv"
            
        if tfidf_path is None and include_tfidf:
            base_path = Path(__file__).parent.parent.parent
            tfidf_path = base_path / "output" / "tfidf_matrix.npz"
        
        # Load data
        if verbose:
            print("\n📂 Loading data...")
            start_time = time.time()
            
        model.load_data(
            csv_path=str(data_path),
            tfidf_path=str(tfidf_path) if include_tfidf else None
        )
        
        if verbose:
            load_time = time.time() - start_time
            print(f"✓ Data loaded successfully ({load_time:.2f}s)")
            print(f"  - Movies: {len(model.df_movies)}")
            if include_tfidf:
                print(f"  - TF-IDF Features: {model.tfidf_matrix.shape[1]}")
        
        # Fit model
        if verbose:
            print(f"\n🔧 Building KNN similarity index...")
            start_time = time.time()
            
        model.fit(
            include_tfidf=include_tfidf,
            tfidf_weight=tfidf_weight
        )
        
        if verbose:
            fit_time = time.time() - start_time
            print(f"✓ Model fitted successfully ({fit_time:.2f}s)")
            print(f"  - Total Features: {model.knn_model.X_train.shape[1]}")
            print("=" * 70)
    
    return model


def compare_multiple_models(
    configs: List[Dict[str, Any]],
    test_movies: Optional[List[str]] = None,
    n_recommendations: int = 10,
    data_path: Optional[str] = None,
    tfidf_path: Optional[str] = None,
    save_results: bool = True,
    output_dir: str = "../output"
) -> pd.DataFrame:
    """
    Compare multiple KNN model configurations.
    
    Parameters:
    -----------
    configs : list of dict
        List of configuration dictionaries for each model
        Each dict should contain: 'name', 'n_neighbors', 'metric', 
        'include_tfidf', 'tfidf_weight'
        
    test_movies : list of str, optional
        Movie titles to test recommendations on
        If None, uses a default set
        
    n_recommendations : int, default=10
        Number of recommendations to generate per test movie
        
    data_path : str, optional
        Path to preprocessed movie data
        
    tfidf_path : str, optional
        Path to TF-IDF matrix
        
    save_results : bool, default=True
        Whether to save comparison results to CSV
        
    output_dir : str, default='../output'
        Directory to save results
        
    Returns:
    --------
    results_df : pd.DataFrame
        Comparison metrics for each configuration
        
    Examples:
    ---------
    >>> configs = [
    ...     {'name': 'Cosine_K10', 'n_neighbors': 10, 'metric': 'cosine',
    ...      'include_tfidf': True, 'tfidf_weight': 0.3},
    ...     {'name': 'Euclidean_K15', 'n_neighbors': 15, 'metric': 'euclidean',
    ...      'include_tfidf': True, 'tfidf_weight': 0.5},
    ... ]
    >>> results = compare_multiple_models(configs)
    """
    print("=" * 70)
    print("KNN Model Comparison")
    print("=" * 70)
    
    # Default test movies
    if test_movies is None:
        test_movies = [
            "The Matrix",
            "Inception",
            "The Shawshank Redemption",
            "Pulp Fiction",
            "The Dark Knight"
        ]
    
    print(f"\nTest Movies: {', '.join(test_movies)}")
    print(f"Configurations to compare: {len(configs)}")
    print("=" * 70)
    
    results = []
    
    for i, config in enumerate(configs, 1):
        print(f"\n[{i}/{len(configs)}] Training: {config['name']}")
        print(f"  Config: k={config['n_neighbors']}, metric={config['metric']}, "
              f"tfidf_weight={config.get('tfidf_weight', 0.0)}")
        
        # Check for numeric-only configurations which produce artificially high similarities
        include_tfidf = config.get('include_tfidf', True)
        tfidf_weight = config.get('tfidf_weight', 0.3)
        
        if not include_tfidf or tfidf_weight == 0.0:
            print(f"  ⚠️ WARNING: Configuration uses numeric features only.")
            print(f"     This produces artifically high similarity scores (>0.99).")
            print(f"     Recommendation: set tfidf_weight > 0.0 to include text features.")
        
        try:
            # Create and train model
            start_time = time.time()
            
            model = create_knn_model(
                n_neighbors=config['n_neighbors'],
                metric=config['metric'],
                data_path=data_path,
                tfidf_path=tfidf_path,
                include_tfidf=include_tfidf,
                tfidf_weight=tfidf_weight,
                auto_fit=True,
                verbose=False
            )
            
            train_time = time.time() - start_time
            
            # Test recommendations
            avg_similarity = 0.0
            successful_tests = 0
            anomaly_detected = False
            
            for movie in test_movies:
                try:
                    recs = model.find_similar_movies(
                        movie_title=movie,
                        n_recommendations=n_recommendations
                    )
                    # Validate: similarity should be between 0 and 1
                    if 'similarity_score' in recs.columns:
                        similarity = recs['similarity_score'].mean()
                        # Skip if all similarities are 1.0 (likely numeric-only features)
                        if similarity < 1.0:
                            avg_similarity += similarity
                            successful_tests += 1
                        else:
                            if not anomaly_detected:
                                print(f"    ⚠️ High similarity score detected (>{0.99:.2f}) - likely numeric-only features")
                                anomaly_detected = True
                except Exception as e:
                    print(f"    ⚠️ Failed to get recommendations for '{movie}': {e}")
            
            if successful_tests == 0:
                avg_similarity = 0.0
                if not anomaly_detected:
                    print(f"    ⚠️ No successful recommendations for {config['name']}")
            else:
                avg_similarity = avg_similarity / successful_tests
            
            # Store results (skip full evaluation for speed in comparison)
            results.append({
                'Model': config['name'],
                'K': config['n_neighbors'],
                'Metric': config['metric'],
                'TF-IDF': config.get('include_tfidf', True),
                'TF-IDF Weight': config.get('tfidf_weight', 0.3),
                'Avg Similarity': avg_similarity,
                'Training Time (s)': train_time,
                'Test Success Rate': successful_tests / len(test_movies)
            })
            
            print(f"  ✓ Avg Similarity: {avg_similarity:.4f}")
            print(f"  ✓ Training Time: {train_time:.2f}s")
            
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            results.append({
                'Model': config['name'],
                'K': config['n_neighbors'],
                'Metric': config['metric'],
                'TF-IDF': config.get('include_tfidf', True),
                'TF-IDF Weight': config.get('tfidf_weight', 0.3),
                'Avg Similarity': 0.0,
                'Training Time (s)': 0.0,
                'Test Success Rate': 0.0
            })
    
    results_df = pd.DataFrame(results)
    
    print("\n" + "=" * 70)
    print("Comparison Results:")
    print("=" * 70)
    print(results_df.to_string(index=False))
    print("=" * 70)
    
    # Save results
    if save_results:
        os.makedirs(output_dir, exist_ok=True)
        output_path = Path(output_dir) / "knn_model_comparison.csv"
        results_df.to_csv(output_path, index=False)
        print(f"\n💾 Results saved to: {output_path}")
    
    # Visualize comparison
    _plot_comparison(results_df, output_dir)
    
    return results_df


def run_demo_mode(
    model: Optional[MovieRecommendationKNN] = None,
    interactive: bool = True,
    demo_movies: Optional[List[str]] = None
) -> None:
    """
    Run interactive demo of the recommendation system.
    
    Parameters:
    -----------
    model : MovieRecommendationKNN, optional
        Pre-trained model to use
        If None, creates a new model with default settings
        
    interactive : bool, default=True
        Whether to run in interactive mode (user input)
        If False, runs automated demo
        
    demo_movies : list of str, optional
        Movies to demonstrate in automated mode
        
    Examples:
    ---------
    >>> # Interactive demo
    >>> run_demo_mode()
    >>> 
    >>> # Automated demo with custom model
    >>> model = create_knn_model(metric='euclidean')
    >>> run_demo_mode(model, interactive=False)
    """
    print("\n" + "=" * 70)
    print("🎬 KNN MOVIE RECOMMENDATION SYSTEM - DEMO MODE")
    print("=" * 70)
    
    # Create model if not provided
    if model is None:
        print("\n📦 Initializing recommendation system...")
        model = create_knn_model(verbose=True)
    
    if interactive:
        _run_interactive_demo(model)
    else:
        _run_automated_demo(model, demo_movies)


def _run_interactive_demo(model: MovieRecommendationKNN) -> None:
    """Run interactive demo with user input."""
    print("\n" + "=" * 70)
    print("Interactive Mode: Enter movie titles to get recommendations")
    print("Type 'quit' or 'exit' to stop")
    print("Type 'random' to get a random movie recommendation")
    print("=" * 70)
    
    while True:
        print("\n" + "-" * 70)
        user_input = input("\n🎬 Enter movie title: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Thanks for using the recommendation system!")
            break
        
        if user_input.lower() == 'random':
            # Pick a random popular movie
            random_idx = np.random.randint(0, min(100, len(model.df_movies)))
            movie_title = model.df_movies.iloc[random_idx]['title']
            print(f"\n🎲 Random movie selected: '{movie_title}'")
        else:
            movie_title = user_input
        
        try:
            # Get recommendations
            print(f"\n🔍 Finding movies similar to '{movie_title}'...")
            recs = model.find_similar_movies(
                movie_title=movie_title,
                n_recommendations=10
            )
            
            # Display results
            print(f"\n✨ Top 10 Recommendations:\n")
            base_cols = ['rank', 'title', 'similarity_score']
            optional_cols = ['rating', 'year', 'popularity']
            display_cols = base_cols + [col for col in optional_cols if col in recs.columns]
            print(recs[display_cols].to_string(index=False))
            
            # Visualize
            visualize = input("\n📊 Visualize similarity scores? (y/n): ").strip().lower()
            if visualize == 'y':
                model.plot_recommendations(
                    movie_title=movie_title,
                    n_recommendations=10
                )
                
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("💡 Tip: Try checking the movie title spelling or try another movie")


def _run_automated_demo(
    model: MovieRecommendationKNN,
    demo_movies: Optional[List[str]] = None
) -> None:
    """Run automated demo with predefined movies."""
    if demo_movies is None:
        demo_movies = [
            "The Matrix",
            "Inception",
            "The Shawshank Redemption"
        ]
    
    print("\n" + "=" * 70)
    print(f"Automated Demo: Showing recommendations for {len(demo_movies)} movies")
    print("=" * 70)
    
    for i, movie in enumerate(demo_movies, 1):
        print(f"\n[{i}/{len(demo_movies)}] 🎬 Movie: '{movie}'")
        print("-" * 70)
        
        try:
            recs = model.find_similar_movies(
                movie_title=movie,
                n_recommendations=5
            )
            
            print(f"\n✨ Top 5 Similar Movies:\n")
            print(recs[['rank', 'title', 'similarity_score']].to_string(index=False))
            
        except Exception as e:
            print(f"❌ Error: {e}")
        
        if i < len(demo_movies):
            time.sleep(1)  # Brief pause between demos


def generate_recommendation_report(
    model: MovieRecommendationKNN,
    movie_title: str,
    n_recommendations: int = 20,
    output_dir: str = "../output",
    include_plots: bool = True
) -> Dict[str, Any]:
    """
    Generate comprehensive recommendation report for a movie.
    
    Parameters:
    -----------
    model : MovieRecommendationKNN
        Trained recommendation model
        
    movie_title : str
        Movie to generate recommendations for
        
    n_recommendations : int, default=20
        Number of recommendations to include
        
    output_dir : str, default='../output'
        Directory to save report
        
    include_plots : bool, default=True
        Whether to generate visualization plots
        
    Returns:
    --------
    report : dict
        Recommendation report with metrics and analysis
        
    Examples:
    ---------
    >>> model = create_knn_model()
    >>> report = generate_recommendation_report(model, "The Matrix")
    """
    print(f"\n📝 Generating recommendation report for '{movie_title}'...")
    
    # Get recommendations
    try:
        recs = model.find_similar_movies(
            movie_title=movie_title,
            n_recommendations=n_recommendations
        )
    except Exception as e:
        print(f"❌ Error generating recommendations: {e}")
        return {}
    
    # Calculate metrics
    report = {
        'movie': movie_title,
        'timestamp': pd.Timestamp.now().isoformat(),
        'n_recommendations': n_recommendations,
        'model_config': {
            'k': model.knn_model.n_neighbors,
            'metric': model.knn_model.metric,
            'tfidf_included': model.tfidf_matrix is not None
        },
        'metrics': {
            'mean_similarity': recs['similarity_score'].mean(),
            'median_similarity': recs['similarity_score'].median(),
            'min_similarity': recs['similarity_score'].min(),
            'max_similarity': recs['similarity_score'].max(),
            'std_similarity': recs['similarity_score'].std()
        },
        'recommendations': recs.to_dict('records')
    }
    
    # Save report
    os.makedirs(output_dir, exist_ok=True)
    report_path = Path(output_dir) / f"recommendation_report_{movie_title.replace(' ', '_')}.json"
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"✓ Report saved to: {report_path}")
    
    # Generate plots
    if include_plots:
        try:
            fig, _ = model.plot_recommendations(
                movie_title,
                n_recommendations,
                show=False
            )
            if fig is not None:
                plot_path = Path(output_dir) / f"recommendations_{movie_title.replace(' ', '_')}.png"
                fig.savefig(plot_path, dpi=300, bbox_inches='tight')
                print(f"✓ Plot saved to: {plot_path}")
                plt.close(fig)
        except Exception as e:
            print(f"⚠️ Could not generate plot: {e}")
    
    return report


def _plot_comparison(results_df: pd.DataFrame, output_dir: str) -> None:
    """Create visualization comparing model configurations."""
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('KNN Model Configuration Comparison', fontsize=16, fontweight='bold')
        
        # Plot 1: Average Similarity by Model
        ax1 = axes[0]
        results_sorted = results_df.sort_values('Avg Similarity', ascending=False)
        colors = ['green' if x < 1.0 else 'orange' for x in results_sorted['Avg Similarity']]
        ax1.barh(results_sorted['Model'], results_sorted['Avg Similarity'], color=colors)
        ax1.set_xlabel('Average Similarity Score')
        ax1.set_title('Model Performance (Higher is Better)')
        ax1.set_xlim(0, 1.0)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Training Time vs Success Rate
        ax2 = axes[1]
        scatter = ax2.scatter(results_df['Training Time (s)'], 
                             results_df['Test Success Rate'],
                             s=results_df['Avg Similarity']*200,  # Size by similarity
                             alpha=0.6, 
                             c=range(len(results_df)), 
                             cmap='viridis')
        ax2.set_xlabel('Training Time (seconds)')
        ax2.set_ylabel('Test Success Rate')
        ax2.set_title('Training Speed vs Success (bubble size = avg similarity)')
        ax2.grid(True, alpha=0.3)
        
        # Add model labels to points
        for idx, row in results_df.iterrows():
            ax2.annotate(row['Model'], 
                        (row['Training Time (s)'], row['Test Success Rate']),
                        fontsize=8, alpha=0.7)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = Path(output_dir) / "knn_model_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📊 Comparison plot saved to: {plot_path}")
        plt.close()
        
    except Exception as e:
        print(f"⚠️ Could not create comparison plot: {e}")


if __name__ == "__main__":
    # Example usage
    print("Model Generator Utility Functions")
    print("Import this module to use the factory functions")
    
    # Quick demo
    print("\n" + "=" * 70)
    print("Quick Demo:")
    print("=" * 70)
    
    # Create default model
    model = create_knn_model()
    
    # Run automated demo
    run_demo_mode(model, interactive=False)
