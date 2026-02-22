"""
Main CLI Interface for ML-KNN Movie Recommendation System.

This script provides a command-line interface for training and using
the KNN recommendation system with various modes.

Usage:
    python main.py --demo                  # Run interactive demo
    python main.py --movie "The Matrix"    # Get recommendations for a movie
    python main.py --compare               # Compare different configurations
    python main.py --evaluate              # Evaluate model performance
    python main.py --benchmark             # Run benchmarks

Author: Naga Malleswara Rao Maddali
Date: February 21, 2026
"""

import argparse
import sys
import warnings
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils.model_generator import (
    create_knn_model,
    compare_multiple_models,
    run_demo_mode,
    generate_recommendation_report
)

warnings.filterwarnings('ignore')


def main():
    """Main entry point for the CLI."""
    # Show help if no arguments provided
    if len(sys.argv) == 1:
        print("\n" + "=" * 70)
        print("🎬 ML-KNN MOVIE RECOMMENDATION SYSTEM")
        print("=" * 70)
        print("\nUsage: python main.py [MODE] [OPTIONS]")
        print("\nAvailable Modes:")
        print("  --demo              Run interactive demo mode")
        print("  --movie \"TITLE\"     Get recommendations for a specific movie")
        print("  --compare           Compare different model configurations")
        print("  --evaluate          Evaluate model performance")
        print("  --report \"TITLE\"    Generate detailed recommendation report")
        print("\nQuick Start:")
        print("  python main.py --demo                    # Interactive demo")
        print("  python main.py --movie \"The Matrix\"      # Get recommendations")
        print("  python main.py --compare                 # Compare models")
        print("\nFor more options:")
        print("  python main.py --help")
        print("=" * 70 + "\n")
        sys.exit(0)
    
    parser = argparse.ArgumentParser(
        description='ML-KNN Movie Recommendation System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive demo mode
  python main.py --demo
  
  # Get recommendations for a specific movie
  python main.py --movie "The Matrix" --n 15
  
  # Compare different model configurations
  python main.py --compare
  
  # Evaluate model performance
  python main.py --evaluate
  
  # Generate detailed report
  python main.py --report "Inception" --n 20
  
  # Custom model configuration
  python main.py --movie "Pulp Fiction" --metric cosine --k 10 --tfidf-weight 0.4
        """
    )
    
    # Mode selection
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--demo', action='store_true',
                           help='Run interactive demo mode')
    mode_group.add_argument('--movie', type=str, metavar='TITLE',
                           help='Get recommendations for a specific movie')
    mode_group.add_argument('--compare', action='store_true',
                           help='Compare multiple model configurations')
    mode_group.add_argument('--evaluate', action='store_true',
                           help='Evaluate model performance')
    mode_group.add_argument('--report', type=str, metavar='TITLE',
                           help='Generate detailed recommendation report')
    
    # Model configuration
    parser.add_argument('--k', '--neighbors', type=int, default=10,
                       metavar='N', dest='k',
                       help='Number of neighbors (default: 10)')
    parser.add_argument('--metric', type=str, default='cosine',
                       choices=['euclidean', 'manhattan', 'cosine', 'minkowski'],
                       help='Distance metric (default: cosine)')
    parser.add_argument('--tfidf-weight', type=float, default=0.3,
                       metavar='W',
                       help='Weight for TF-IDF features 0-1 (default: 0.3)')
    parser.add_argument('--no-tfidf', action='store_true',
                       help='Disable TF-IDF text features')
    
    # Output options
    parser.add_argument('--n', '--num-recommendations', type=int, default=10,
                       metavar='N', dest='n_recs',
                       help='Number of recommendations (default: 10)')
    parser.add_argument('--plot', action='store_true',
                       help='Show visualization plots')
    parser.add_argument('--output-dir', type=str, default='output',
                       metavar='DIR',
                       help='Output directory (default: output)')
    
    # Data paths
    parser.add_argument('--data', type=str, default=None,
                       metavar='PATH',
                       help='Path to preprocessed movie data CSV')
    parser.add_argument('--tfidf', type=str, default=None,
                       metavar='PATH',
                       help='Path to TF-IDF matrix NPZ file')
    
    # Other options
    parser.add_argument('--quiet', action='store_true',
                       help='Suppress verbose output')
    parser.add_argument('--interactive', action='store_true',
                       help='Run in interactive mode (for --demo)')
    
    args = parser.parse_args()
    
    # Execute selected mode
    try:
        if args.demo:
            run_demo_mode_cli(args)
        elif args.movie:
            get_movie_recommendations_cli(args)
        elif args.compare:
            compare_models_cli(args)
        elif args.evaluate:
            evaluate_model_cli(args)
        elif args.report:
            generate_report_cli(args)
    except KeyboardInterrupt:
        print("\n\n⚠️ Operation cancelled by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        if not args.quiet:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def run_demo_mode_cli(args):
    """Run demo mode."""
    print("\n" + "=" * 70)
    print("🎬 KNN MOVIE RECOMMENDATION SYSTEM")
    print("=" * 70)
    
    # Create model
    model = create_knn_model(
        n_neighbors=args.k,
        metric=args.metric,
        data_path=args.data,
        tfidf_path=args.tfidf,
        include_tfidf=not args.no_tfidf,
        tfidf_weight=args.tfidf_weight,
        verbose=not args.quiet
    )
    
    # Run demo
    run_demo_mode(
        model=model,
        interactive=args.interactive or True  # Default to interactive
    )


def get_movie_recommendations_cli(args):
    """Get recommendations for a specific movie."""
    print("\n" + "=" * 70)
    print("🎬 Movie Recommendations")
    print("=" * 70)
    
    # Create model
    model = create_knn_model(
        n_neighbors=args.k,
        metric=args.metric,
        data_path=args.data,
        tfidf_path=args.tfidf,
        include_tfidf=not args.no_tfidf,
        tfidf_weight=args.tfidf_weight,
        verbose=not args.quiet
    )
    
    # Get recommendations
    print(f"\n🔍 Finding movies similar to '{args.movie}'...")
    try:
        recs = model.find_similar_movies(
            movie_title=args.movie,
            n_recommendations=args.n_recs
        )
        
        print(f"\n✨ Top {args.n_recs} Recommendations:\n")
        # Select columns that exist in the DataFrame
        base_cols = ['rank', 'title', 'similarity_score']
        optional_cols = ['rating', 'year', 'popularity']
        display_cols = base_cols + [col for col in optional_cols if col in recs.columns]
        print(recs[display_cols].to_string(index=False))
        
        if 'rating' in recs.columns:
            print("\nNote: Ratings are relative scores (0-10 scale, normalized within dataset)")
        
        # Show plot if requested
        if args.plot:
            print("\n📊 Generating visualization...")
            model.plot_recommendations(args.movie, args.n_recs)
        
        print("\n" + "=" * 70)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Tip: Check the movie title spelling or try another movie")


def compare_models_cli(args):
    """Compare multiple model configurations."""
    print("\n" + "=" * 70)
    print("🔬 Model Configuration Comparison")
    print("=" * 70)
    
    # Define configurations to compare
    configs = [
        {
            'name': 'Cosine_K10_TF0.3',
            'n_neighbors': 10,
            'metric': 'cosine',
            'include_tfidf': True,
            'tfidf_weight': 0.3
        },
        {
            'name': 'Cosine_K15_TF0.3',
            'n_neighbors': 15,
            'metric': 'cosine',
            'include_tfidf': True,
            'tfidf_weight': 0.3
        },
        {
            'name': 'Cosine_K10_TF0.5',
            'n_neighbors': 10,
            'metric': 'cosine',
            'include_tfidf': True,
            'tfidf_weight': 0.5
        },
        {
            'name': 'Euclidean_K10_TF0.3',
            'n_neighbors': 10,
            'metric': 'euclidean',
            'include_tfidf': True,
            'tfidf_weight': 0.3
        },
        {
            'name': 'Manhattan_K10_TF0.3',
            'n_neighbors': 10,
            'metric': 'manhattan',
            'include_tfidf': True,
            'tfidf_weight': 0.3
        }
    ]
    
    # Run comparison
    results = compare_multiple_models(
        configs=configs,
        n_recommendations=args.n_recs,
        data_path=args.data,
        tfidf_path=args.tfidf,
        save_results=True,
        output_dir=args.output_dir
    )
    
    # Show best model
    if not results.empty:
        best_model = results.loc[results['Avg Similarity'].idxmax()]
        print("\n🏆 Best Configuration:")
        print(f"  Model: {best_model['Model']}")
        print(f"  Avg Similarity: {best_model['Avg Similarity']:.4f}")
        print(f"  K: {int(best_model['K'])}")
        print(f"  Metric: {best_model['Metric']}")


def evaluate_model_cli(args):
    """Evaluate model performance."""
    print("\n" + "=" * 70)
    print("📊 Model Evaluation")
    print("=" * 70)
    
    # Create model
    model = create_knn_model(
        n_neighbors=args.k,
        metric=args.metric,
        data_path=args.data,
        tfidf_path=args.tfidf,
        include_tfidf=not args.no_tfidf,
        tfidf_weight=args.tfidf_weight,
        verbose=not args.quiet
    )
    
    # Evaluate
    print("\n🔬 Evaluating model performance...")
    metrics = model.evaluate_model(test_size=0.02, k_values=[5, 10, 20])
    
    print("\n📈 Evaluation Metrics:")
    print("=" * 70)
    for key, value in metrics.items():
        if isinstance(value, float):
            if 'rate' in key.lower() or 'coverage' in key.lower():
                print(f"  {key:30s}: {value:.2%}")
            else:
                print(f"  {key:30s}: {value:.4f}")
        else:
            print(f"  {key:30s}: {value}")
    print("=" * 70)
    
    # Test on example movies
    print("\n🎬 Testing on Example Movies:")
    print("=" * 70)
    
    test_movies = [
        "The Matrix",
        "Inception",
        "The Shawshank Redemption",
        "Pulp Fiction",
        "The Dark Knight"
    ]
    
    for movie in test_movies:
        try:
            recs = model.find_similar_movies(movie, n_recommendations=3)
            print(f"\n'{movie}' → Top 3 similar:")
            for _, row in recs.iterrows():
                print(f"  {row['rank']}. {row['title']} (similarity: {row['similarity_score']:.3f})")
        except Exception as e:
            print(f"\n'{movie}' → Error: {e}")


def generate_report_cli(args):
    """Generate detailed recommendation report."""
    print("\n" + "=" * 70)
    print("📝 Generating Recommendation Report")
    print("=" * 70)
    
    # Create model
    model = create_knn_model(
        n_neighbors=args.k,
        metric=args.metric,
        data_path=args.data,
        tfidf_path=args.tfidf,
        include_tfidf=not args.no_tfidf,
        tfidf_weight=args.tfidf_weight,
        verbose=not args.quiet
    )
    
    # Generate report
    report = generate_recommendation_report(
        model=model,
        movie_title=args.report,
        n_recommendations=args.n_recs,
        output_dir=args.output_dir,
        include_plots=args.plot
    )
    
    if report:
        print("\n✅ Report generated successfully!")
        print(f"\n📊 Quick Stats:")
        print(f"  Mean Similarity: {report['metrics']['mean_similarity']:.4f}")
        print(f"  Median Similarity: {report['metrics']['median_similarity']:.4f}")
        print(f"  Top Recommendation: {report['recommendations'][0]['title']}")
        print(f"    (Similarity: {report['recommendations'][0]['similarity_score']:.4f})")


if __name__ == "__main__":
    main()
