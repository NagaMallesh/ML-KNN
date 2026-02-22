"""
Interactive Main Interface for ML-KNN Movie Recommendation System.

This script provides an interactive menu-driven interface where users
select options by entering numbers rather than command-line arguments.

Author: Naga Malleswara Rao Maddali
Date: February 21, 2026
"""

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


def show_menu():
    """Display main menu options."""
    print("\n🎯 Choose Recommendation Mode:")
    print("1. Interactive Demo Mode")
    print("2. Get Movie Recommendations")
    print("3. Compare Model Configurations")
    print("4. Evaluate Model Performance")
    print("5. Generate Detailed Report")
    print("6. Quick Test (Sample Movies)")
    print("7. Exit")
    print()


def show_help():
    """Display command line help."""
    print("\n📖 Usage:")
    print("  python main.py                 # Show interactive menu")
    print("  python main.py --demo          # Run interactive demo")
    print("  python main.py --quick         # Quick test with sample movies")
    print()


def get_model_config():
    """Prompt user for model configuration."""
    print("\n" + "-" * 70)
    print("MODEL CONFIGURATION")
    print("-" * 70)
    
    # K neighbors
    while True:
        try:
            k = input("Number of neighbors (default 10): ").strip()
            if k == '':
                k = 10
                break
            k = int(k)
            if k > 0:
                break
            print("❌ Must be positive")
        except ValueError:
            print("❌ Please enter a valid number")
    
    # Distance metric
    print("\nDistance metrics:")
    print("  1. Cosine (best for text features)")
    print("  2. Euclidean (standard distance)")
    print("  3. Manhattan (L1 distance)")
    print("  4. Minkowski (generalized)")
    
    while True:
        metric_choice = input("Select metric (default 1): ").strip()
        if metric_choice == '' or metric_choice == '1':
            metric = 'cosine'
            break
        elif metric_choice == '2':
            metric = 'euclidean'
            break
        elif metric_choice == '3':
            metric = 'manhattan'
            break
        elif metric_choice == '4':
            metric = 'minkowski'
            break
        else:
            print("❌ Invalid choice")
    
    # TF-IDF
    while True:
        tfidf_choice = input("\nInclude TF-IDF text features? (Y/n): ").strip().lower()
        if tfidf_choice in ['', 'y', 'yes']:
            include_tfidf = True
            # Get TF-IDF weight
            while True:
                try:
                    weight = input("TF-IDF weight 0-1 (default 0.3): ").strip()
                    if weight == '':
                        tfidf_weight = 0.3
                        break
                    tfidf_weight = float(weight)
                    if 0 <= tfidf_weight <= 1:
                        break
                    print("❌ Must be between 0 and 1")
                except ValueError:
                    print("❌ Please enter a valid number")
            break
        elif tfidf_choice in ['n', 'no']:
            include_tfidf = False
            tfidf_weight = 0.0
            break
        else:
            print("❌ Please enter Y or N")
    
    print("\n✅ Configuration set:")
    print(f"   K={k}, Metric={metric}, TF-IDF={include_tfidf}", end="")
    if include_tfidf:
        print(f" (weight={tfidf_weight})")
    else:
        print()
    
    return {
        'n_neighbors': k,
        'metric': metric,
        'include_tfidf': include_tfidf,
        'tfidf_weight': tfidf_weight
    }


def run_movie_recommendations():
    """Option 2: Get Movie Recommendations."""
    print("\n" + "=" * 60)
    print("MOVIE RECOMMENDATIONS")
    print("=" * 60)
    
    movie_title = input("\nEnter movie title: ").strip()
    if not movie_title:
        print("❌ No movie title entered")
        return
    
    n_str = input("Number of recommendations (default 10): ").strip()
    n_recs = int(n_str) if n_str else 10
    
    use_defaults = input("\nUse default model configuration? (Y/n): ").strip().lower()
    
    if use_defaults in ['', 'y', 'yes']:
        model = create_knn_model(verbose=False)
    else:
        config = get_model_config()
        model = create_knn_model(**config, verbose=False)
    
    print(f"\n🔍 Finding movies similar to '{movie_title}'...")
    try:
        recs = model.find_similar_movies(
            movie_title=movie_title,
            n_recommendations=n_recs
        )
        
        print(f"\n✨ Top {n_recs} Recommendations:\n")
        base_cols = ['rank', 'title', 'similarity_score']
        optional_cols = ['rating', 'year', 'popularity']
        display_cols = base_cols + [col for col in optional_cols if col in recs.columns]
        print(recs[display_cols].to_string(index=False))
        
        if 'rating' in recs.columns:
            print("\nNote: Ratings are relative scores (0-10 scale)")
    except Exception as e:
        print(f"❌ Error: {e}")


def run_compare_models():
    """Option 3: Compare Model Configurations."""
    print("\n" + "=" * 60)
    print("COMPARE MODEL CONFIGURATIONS")
    print("=" * 60)
    
    print("\nThis will compare different KNN configurations:")
    print("  - Different K values (10, 15, 20)")
    print("  - Different metrics (Cosine, Euclidean)")
    print("  - Different TF-IDF weights (0.3, 0.5)")
    
    proceed = input("\nProceed with comparison? (Y/n): ").strip().lower()
    
    if proceed not in ['', 'y', 'yes']:
        print("Cancelled.")
        return
    
    configs = [
        {'name': 'Cosine_K10_TF0.3', 'n_neighbors': 10, 'metric': 'cosine', 
         'include_tfidf': True, 'tfidf_weight': 0.3},
        {'name': 'Cosine_K15_TF0.3', 'n_neighbors': 15, 'metric': 'cosine',
         'include_tfidf': True, 'tfidf_weight': 0.3},
        {'name': 'Cosine_K10_TF0.5', 'n_neighbors': 10, 'metric': 'cosine',
         'include_tfidf': True, 'tfidf_weight': 0.5},
        {'name': 'Euclidean_K10_TF0.3', 'n_neighbors': 10, 'metric': 'euclidean',
         'include_tfidf': True, 'tfidf_weight': 0.3},
        {'name': 'Manhattan_K10_TF0.3', 'n_neighbors': 10, 'metric': 'manhattan',
         'include_tfidf': True, 'tfidf_weight': 0.3}
    ]
    
    results = compare_multiple_models(
        configs=configs,
        n_recommendations=10,
        save_results=True,
        output_dir='output'
    )
    
    if not results.empty:
        print("\n🏆 Best Configuration:")
        # Filter out suspicious results (exact 1.0 similarity)
        valid_results = results[results['Avg Similarity'] < 1.0]
        
        if not valid_results.empty:
            best = valid_results.loc[valid_results['Avg Similarity'].idxmax()]
            print(f"   Model: {best['Model']}")
            print(f"   Avg Similarity: {best['Avg Similarity']:.4f}")
            print(f"   Training Time: {best['Training Time (s)']:.2f}s")
        else:
            print("   ⚠️ No valid results (all showed anomalous similarities)")
            print("   This may indicate a data or configuration issue.")
            print("   Try running individual model evaluation instead.")


def run_evaluate_model():
    """Option 4: Evaluate Model Performance."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    use_defaults = input("\nUse default configuration? (Y/n): ").strip().lower()
    
    if use_defaults in ['', 'y', 'yes']:
        model = create_knn_model(verbose=False)
    else:
        config = get_model_config()
        model = create_knn_model(**config, verbose=False)
    
    test_str = input("\nTest size as percentage (default 2%): ").strip()
    test_size = int(test_str) / 100 if test_str else 0.02
    
    print(f"\n🔬 Evaluating model on {test_size*100:.0f}% of data...")
    metrics = model.evaluate_model(test_size=test_size, k_values=[5, 10, 20])
    
    print("\n📈 Evaluation Metrics Summary:")
    print("=" * 60)
    for key, value in sorted(metrics.items()):
        if isinstance(value, float):
            if 'rate' in key.lower() or 'coverage' in key.lower():
                print(f"  {key:30s}: {value:.2%}")
            else:
                print(f"  {key:30s}: {value:.4f}")
        else:
            print(f"  {key:30s}: {value}")
    print("=" * 60)


def run_generate_report():
    """Option 5: Generate Detailed Report."""
    print("\n" + "=" * 60)
    print("GENERATE DETAILED REPORT")
    print("=" * 60)
    
    movie_title = input("\nEnter movie title: ").strip()
    if not movie_title:
        print("❌ No movie title entered")
        return
    
    n_str = input("Number of recommendations (default 20): ").strip()
    n_recs = int(n_str) if n_str else 20
    
    use_defaults = input("\nUse default configuration? (Y/n): ").strip().lower()
    
    if use_defaults in ['', 'y', 'yes']:
        model = create_knn_model(verbose=False)
    else:
        config = get_model_config()
        model = create_knn_model(**config, verbose=False)
    
    include_plots_str = input("\nInclude visualization plots? (Y/n): ").strip().lower()
    include_plots = include_plots_str in ['', 'y', 'yes']
    
    report = generate_recommendation_report(
        model=model,
        movie_title=movie_title,
        n_recommendations=n_recs,
        output_dir='output',
        include_plots=include_plots
    )
    
    if report:
        print("\n✅ Report generated successfully!")
        print(f"  Mean Similarity: {report['metrics']['mean_similarity']:.4f}")
        print(f"  Top Recommendation: {report['recommendations'][0]['title']}")


def run_quick_test():
    """Option 6: Quick Test with Sample Movies."""
    print("\n" + "=" * 60)
    print("QUICK TEST - Sample Movies")
    print("=" * 60)
    
    sample_movies = ["The Matrix", "Inception", "The Shawshank Redemption"]
    
    print("\nTesting with:")
    for i, movie in enumerate(sample_movies, 1):
        print(f"  {i}. {movie}")
    
    print("\n📦 Initializing model...")
    model = create_knn_model(verbose=False)
    
    for i, movie in enumerate(sample_movies, 1):
        print(f"\n[{i}/{len(sample_movies)}] 🎬 {movie}")
        print("-" * 60)
        
        try:
            recs = model.find_similar_movies(movie, n_recommendations=5)
            print("\nTop 5 similar movies:")
            print(recs[['rank', 'title', 'similarity_score']].to_string(index=False))
        except Exception as e:
            print(f"❌ Error: {e}")


def main():
    """Main entry point for interactive interface."""
    print("=" * 60)
    print("     ML-KNN MOVIE RECOMMENDATION SYSTEM")
    print("     K-Nearest Neighbors from Scratch")
    print("=" * 60)
    
    try:
        # Check command line arguments
        if len(sys.argv) > 1:
            mode = sys.argv[1].lower()
            if mode == '--demo':
                print("Running interactive demo mode...")
                model = create_knn_model(verbose=True)
                run_demo_mode(model, interactive=True)
            elif mode == '--quick':
                print("Running quick test...")
                run_quick_test()
            else:
                print(f"Unknown option: {mode}")
                show_help()
        else:
            # Default: Show menu and let user choose
            show_menu()
            choice = input("Choose an option (1-7): ").strip()
            
            if choice == '1':
                run_interactive_demo()
            elif choice == '2':
                run_movie_recommendations()
            elif choice == '3':
                run_compare_models()
            elif choice == '4':
                run_evaluate_model()
            elif choice == '5':
                run_generate_report()
            elif choice == '6':
                run_quick_test()
            elif choice == '7':
                print("Goodbye!")
                return
            else:
                print("Invalid choice. Running interactive demo by default...")
                run_interactive_demo()
    
    except KeyboardInterrupt:
        print("\nApplication terminated by user.")
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()


def run_interactive_demo():
    """Option 1: Interactive Demo Mode."""
    print("\n" + "=" * 60)
    print("INTERACTIVE DEMO MODE")
    print("=" * 60)
    
    use_defaults = input("\nUse default configuration? (Y/n): ").strip().lower()
    
    if use_defaults in ['', 'y', 'yes']:
        model = create_knn_model(verbose=True)
    else:
        config = get_model_config()
        model = create_knn_model(**config, verbose=True)
    
    print("\nStarting interactive demo...")
    print("(Type 'quit' to exit, 'random' for random movie)")
    
    run_demo_mode(model, interactive=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user. Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
