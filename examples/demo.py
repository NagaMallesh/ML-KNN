"""
Demo and Examples for ML-KNN Movie Recommendation System.

This script demonstrates various usage patterns for the KNN recommendation system.

Author: Naga Malleswara Rao Maddali
Date: February 21, 2026
"""

import sys
from pathlib import Path
import numpy as np

# Add parent to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.model_generator import create_knn_model, run_demo_mode, generate_recommendation_report


def example_1_basic_usage():
    """Example 1: Basic usage with default settings."""
    print("\n" + "=" * 70)
    print("Example 1: Basic Usage")
    print("=" * 70)
    
    # Create and train model
    model = create_knn_model(verbose=True)
    
    # Get recommendations
    print("\n🎬 Getting recommendations for 'The Matrix'...")
    recs = model.find_similar_movies("The Matrix", n_recommendations=10)
    
    print("\n✨ Top 10 Similar Movies:\n")
    # Display available columns
    base_cols = ['rank', 'title', 'similarity_score']
    optional_cols = ['rating', 'year', 'popularity']
    display_cols = base_cols + [col for col in optional_cols if col in recs.columns]
    print(recs[display_cols].to_string(index=False))


def example_2_custom_configuration():
    """Example 2: Custom model configuration."""
    print("\n" + "=" * 70)
    print("Example 2: Custom Configuration")
    print("=" * 70)
    
    # Create model with custom settings
    model = create_knn_model(
        n_neighbors=15,
        metric='euclidean',
        tfidf_weight=0.5,
        verbose=False
    )
    
    print("\n🔧 Custom Configuration:")
    print(f"  - K Neighbors: 15")
    print(f"  - Metric: Euclidean")
    print(f"  - TF-IDF Weight: 0.5")
    
    # Get recommendations
    recs = model.find_similar_movies("Inception", n_recommendations=5)
    
    print("\n✨ Top 5 Similar to 'Inception':\n")
    print(recs[['rank', 'title', 'similarity_score']].to_string(index=False))


def example_3_different_metrics():
    """Example 3: Compare different distance metrics."""
    print("\n" + "=" * 70)
    print("Example 3: Comparing Distance Metrics")
    print("=" * 70)
    
    movie = "The Dark Knight"
    metrics = ['euclidean', 'cosine', 'manhattan']
    
    for metric in metrics:
        print(f"\n📊 Using {metric.upper()} distance:")
        print("-" * 70)
        
        model = create_knn_model(
            n_neighbors=10,
            metric=metric,
            verbose=False
        )
        
        recs = model.find_similar_movies(movie, n_recommendations=3)
        
        print(f"\nTop 3 similar to '{movie}':")
        for _, row in recs.iterrows():
            print(f"  {row['rank']}. {row['title']} (similarity: {row['similarity_score']:.3f})")


def example_4_with_without_tfidf():
    """Example 4: Compare with and without TF-IDF text features."""
    print("\n" + "=" * 70)
    print("Example 4: Impact of TF-IDF Text Features")
    print("=" * 70)
    
    movie = "Pulp Fiction"
    
    # Without TF-IDF
    print("\n🔴 WITHOUT TF-IDF (numeric features only):")
    print("-" * 70)
    model_no_tfidf = create_knn_model(
        include_tfidf=False,
        verbose=False
    )
    recs_no_tfidf = model_no_tfidf.find_similar_movies(movie, n_recommendations=5)
    print(recs_no_tfidf[['rank', 'title', 'similarity_score']].to_string(index=False))
    
    # With TF-IDF
    print("\n🟢 WITH TF-IDF (numeric + text features):")
    print("-" * 70)
    model_with_tfidf = create_knn_model(
        include_tfidf=True,
        tfidf_weight=0.3,
        verbose=False
    )
    recs_with_tfidf = model_with_tfidf.find_similar_movies(movie, n_recommendations=5)
    print(recs_with_tfidf[['rank', 'title', 'similarity_score']].to_string(index=False))


def example_5_detailed_report():
    """Example 5: Generate detailed recommendation report."""
    print("\n" + "=" * 70)
    print("Example 5: Detailed Recommendation Report")
    print("=" * 70)
    
    # Create model
    model = create_knn_model(verbose=False)
    
    # Generate report
    report = generate_recommendation_report(
        model=model,
        movie_title="Inception",
        n_recommendations=15,
        output_dir="../output",
        include_plots=False
    )
    
    print("\n📊 Report Metrics:")
    for key, value in report['metrics'].items():
        print(f"  {key:20s}: {value:.4f}")
    
    print(f"\n💾 Full report saved to: output/recommendation_report_Inception.json")


def example_6_model_evaluation():
    """Example 6: Evaluate model performance."""
    print("\n" + "=" * 70)
    print("Example 6: Model Evaluation")
    print("=" * 70)
    
    # Create model
    model = create_knn_model(verbose=False)
    
    # Evaluate
    print("\n🔬 Evaluating model on sample data...")
    metrics = model.evaluate_model(sample_size=100)
    
    print("\n📈 Evaluation Metrics:")
    print("-" * 70)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key:30s}: {value:.4f}")
        else:
            print(f"  {key:30s}: {value}")


def example_7_batch_recommendations():
    """Example 7: Get recommendations for multiple movies."""
    print("\n" + "=" * 70)
    print("Example 7: Batch Recommendations")
    print("=" * 70)
    
    # Movies to get recommendations for
    movies = [
        "The Matrix",
        "The Shawshank Redemption",
        "Forrest Gump"
    ]
    
    # Create model
    model = create_knn_model(verbose=False)
    
    print("\n🎬 Getting recommendations for multiple movies...\n")
    
    for movie in movies:
        try:
            recs = model.find_similar_movies(movie, n_recommendations=3)
            print(f"'{movie}' → Top 3:")
            for _, row in recs.iterrows():
                print(f"  {row['rank']}. {row['title']} ({row['similarity_score']:.3f})")
            print()
        except Exception as e:
            print(f"'{movie}' → Error: {e}\n")


def example_8_save_load_model():
    """Example 8: Save and load trained model."""
    print("\n" + "=" * 70)
    print("Example 8: Model Persistence")
    print("=" * 70)
    
    # Train and save model
    print("\n💾 Training and saving model...")
    model = create_knn_model(verbose=False)
    model.save_model('../output/knn_recommender.pkl')
    print("✓ Model saved to: output/knn_recommender.pkl")
    
    # Load model
    print("\n📂 Loading saved model...")
    from src.models.movie_recommender import MovieRecommendationKNN
    loaded_model = MovieRecommendationKNN.load_model('../output/knn_recommender.pkl')
    print("✓ Model loaded successfully")
    
    # Test loaded model
    print("\n🧪 Testing loaded model...")
    recs = loaded_model.find_similar_movies("The Godfather", n_recommendations=5)
    print("\nTop 5 similar to 'The Godfather':")
    print(recs[['rank', 'title', 'similarity_score']].to_string(index=False))


def run_all_examples():
    """Run all examples in sequence."""
    examples = [
        example_1_basic_usage,
        example_2_custom_configuration,
        example_3_different_metrics,
        example_4_with_without_tfidf,
        example_5_detailed_report,
        example_6_model_evaluation,
        example_7_batch_recommendations,
        example_8_save_load_model
    ]
    
    print("\n" + "=" * 70)
    print("🎬 ML-KNN MOVIE RECOMMENDATION SYSTEM - EXAMPLES")
    print("=" * 70)
    print(f"\nRunning {len(examples)} examples...")
    
    for i, example_func in enumerate(examples, 1):
        try:
            print(f"\n\n{'#' * 70}")
            print(f"# {i}/{len(examples)}: {example_func.__doc__.strip()}")
            print('#' * 70)
            example_func()
        except Exception as e:
            print(f"\n❌ Example {i} failed: {e}")
            import traceback
            traceback.print_exc()
        
        if i < len(examples):
            input("\nPress Enter to continue to next example...")
    
    print("\n\n" + "=" * 70)
    print("✅ All examples completed!")
    print("=" * 70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='ML-KNN Examples')
    parser.add_argument('--example', type=int, choices=range(1, 9),
                       help='Run specific example (1-8)')
    parser.add_argument('--all', action='store_true',
                       help='Run all examples')
    parser.add_argument('--interactive', action='store_true',
                       help='Run interactive demo')
    
    args = parser.parse_args()
    
    if args.interactive:
        # Run interactive demo
        model = create_knn_model()
        run_demo_mode(model, interactive=True)
        
    elif args.example:
        # Run specific example
        example_map = {
            1: example_1_basic_usage,
            2: example_2_custom_configuration,
            3: example_3_different_metrics,
            4: example_4_with_without_tfidf,
            5: example_5_detailed_report,
            6: example_6_model_evaluation,
            7: example_7_batch_recommendations,
            8: example_8_save_load_model
        }
        example_map[args.example]()
        
    elif args.all:
        # Run all examples
        run_all_examples()
        
    else:
        # Default: run basic example
        print("💡 Tip: Use --all to run all examples, --interactive for demo mode")
        print("   Or use --example N to run a specific example (1-8)\n")
        example_1_basic_usage()
