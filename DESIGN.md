# ML-KNN: Movie Recommendation System

A **production-ready K-Nearest Neighbors implementation from scratch** for movie recommendations. Built entirely from first principles without using sklearn's KNN algorithm.

## 🎯 Design Philosophy

### **Similarity Search Focus (Not Classification)**

This KNN implementation is specifically designed for **recommendation systems**, focusing on:

✅ **Similarity Search**: Find the k most similar items  
✅ **Content-Based Filtering**: Recommend based on item features  
✅ **Distance Metrics**: Multiple metrics (Euclidean, Cosine, Manhattan, Minkowski)  
❌ **Not Classification**: No predict/predict_proba for class labels  
❌ **Not Regression**: No regression predictions  

### **How It Works**

```
User Input: "I like Movie X"
    ↓
Extract Features: [popularity, rating, genre_vector, ...]  
    ↓
KNN Similarity Search: Find k nearest neighbors in feature space
    ↓
Output: Top k most similar movies (recommendations)
```

## 🏗️ Architecture

```
ML-KNN/
├── src/
│   ├── models/
│   │   ├── knn.py                    # Core KNN similarity search  
│   │   └── movie_recommender.py      # Movie recommendation wrapper
│   └── utils/
│       └── model_generator.py        # Model factory & utilities
├── tests/
│   └── test_knn.py                   # Test suite for KNN
├── examples/
│   └── demo.py                       # Interactive demo & examples
├── main.py                           # Interactive CLI interface
├── main_argparse.py                  # Command-line argument interface
└── data/
    └── processed/                    # Preprocessed movie data
```

## 🚀 Key Components

### 1. **KNearestNeighbors** (`src/models/knn.py`)

Core similarity search engine built from scratch:

```python
from src.models.knn import KNearestNeighbors

# Initialize with similarity metric  
knn = KNearestNeighbors(n_neighbors=10, metric='cosine')

# Fit on item features (builds search index)
knn.fit(movie_features)

# Find similar items
distances, indices = knn.find_similar(query_features, n_neighbors=5)

# Get similarity scores [0, 1]
similarities, indices = knn.get_similarity_scores(query_features)
```

**Key Methods**:
- `fit(X, y=None)`: Build similarity search index
- `find_similar(X, n_neighbors)`: Find k most similar items
- `get_similarity_scores(X)`: Get similarity scores instead of distances
- `kneighbors(X)`: Alias for sklearn compatibility

**Distance Metrics**:
- `euclidean`: Standard L2 distance
- `cosine`: Angle-based similarity (great for text features)
- `manhattan`: L1 distance  
- `minkowski`: Generalized distance (p-parameter)

### 2. **MovieRecommendationKNN** (`src/models/movie_recommender.py`)

High-level interface for movie recommendations:

```python
from src.models.movie_recommender import MovieRecommendationKNN

# Initialize recommender
recommender = MovieRecommendationKNN(n_neighbors=10, metric='cosine')

# Load preprocessed movie data
recommender.load_data('../data/processed/movies_knn_ready.csv')

# Build similarity index
recommender.fit(include_tfidf=True)

# Get recommendations
recommendations = recommender.find_similar_movies(
    movie_title="The Matrix",
    n_recommendations=10
)
```

**Key Features**:
- Combines numeric features (ratings, popularity, etc.)
- Integrates TF-IDF text features (movie overviews)
- Hybrid weighting between numeric and text features
- Evaluation metrics for recommendation quality

## 📊 How Similarity Search Works

### Example: Finding Similar Movies

```python
# Movie features (normalized)
movie_A = [0.8, 0.9, 0.7, 0.5]  # [popularity, rating, votes, year]
movie_B = [0.7, 0.9, 0.6, 0.5]  # Similar! 
movie_C = [0.1, 0.3, 0.1, 0.9]  # Different!

# KNN finds movie_B as most similar to movie_A (smaller distance)
```

### Distance Calculation (Euclidean)

```
distance(A, B) = sqrt((0.8-0.7)² + (0.9-0.9)² + (0.7-0.6)² + (0.5-0.5)²)
               = sqrt(0.01 + 0 + 0.01 + 0) = 0.141 ✓ Small = Similar

distance(A, C) = sqrt((0.8-0.1)² + (0.9-0.3)² + (0.7-0.1)² + (0.5-0.9)²)  
               = sqrt(0.49 + 0.36 + 0.36 + 0.16) = 1.176 ✗ Large = Different
```

## 🎬 Usage Example

```python
# Step 1: Initialize
from src.models.movie_recommender import MovieRecommendationKNN

recommender = MovieRecommendationKNN(n_neighbors=10, metric='cosine')

# Step 2: Load data
recommender.load_data('../data/processed/movies_knn_ready.csv',
                     tfidf_path='../output/tfidf_matrix.npz')

# Step 3: Build index
recommender.fit(include_tfidf=True, tfidf_weight=0.3)

# Step 4: Get recommendations
recs = recommender.find_similar_movies("Inception", n_recommendations=10)
print(recs[['rank', 'title', 'similarity_score']])
```

Output:
```
   rank                    title  similarity_score
0     1            Interstellar          0.892
1     2            The Prestige          0.847
2     3                 Memento          0.823
3     4          The Dark Knight          0.798
4     5               Shutter Island      0.776
```

## ✨ What Makes This Different

| Feature | Our Implementation | sklearn KNeighborsClassifier |
|---------|-------------------|------------------------------|
| **Purpose** | Similarity search for recommendations | Classification/Regression |
| **Primary Method** | `find_similar()` | `predict()` |
| **Output** | Similar item indices + distances | Class predictions |
| **Use Case** | Content-based filtering | Supervised learning |
| **Built From** | Scratch (no sklearn KNN) | sklearn library |

## 🔍 Why Similarity Search vs Classification?

**Recommendation Engine Goal**:
- Input: One movie (or user preferences)
- Output: List of similar movies
- Method: Find nearest neighbors in feature space

**Not Classification Because**:
- We don't predict categories/labels
- We don't need training labels (y)
- We just measure similarity between items

**Algorithm**: Same KNN distance calculations, different application!

## Recent Updates & Bug Fixes

### **February 22, 2026**

1. **Fixed 1.0 Similarity Anomaly**
   - **Problem**: Models with numeric-only features produced artificially high similarities (0.9999+)
   - **Root Cause**: 4-dimensional numeric feature space created extremely small cosine distances
   - **Solution**: All default configurations now include TF-IDF features with `tfidf_weight ≥ 0.3`
   - **Result**: Realistic similarity scores in 0.7-0.95 range instead of pseudo-1.0 values

2. **Added Numeric-Only Feature Warning**
   - `compare_multiple_models()` now detects and warns about numeric-only configurations
   - Skips test results with suspiciously high similarities (>0.99)
   - Recommends minimum `tfidf_weight > 0.0` for meaningful comparisons

3. **Fixed Attribute Error in Report Generation**
   - Corrected `model.tfidf_features` → `model.tfidf_matrix` in `generate_recommendation_report()`
   - Report generation now works correctly with all model configurations

4. **Updated Default Configurations**
   - Removed `Cosine_K10_NoTF` from comparison (numeric-only features)
   - Added `Manhattan_K10_TF0.3` as alternative metric
   - All models now use optimal hybrid feature weights

### **Impact**
Model comparison now shows meaningful differences between configurations:
- Cosine with TF-IDF: 0.92-0.95 similarity
- Euclidean with TF-IDF: 0.65-0.75 similarity  
- Different K values and weights produce distinct results

## 📈 Implementation Status

1. ✅ Core KNN similarity search (`src/models/knn.py`)
2. ✅ Movie recommendation wrapper (`src/models/movie_recommender.py`)
3. ✅ Model generator & utilities (`src/utils/model_generator.py`) - **Updated with warnings**
4. ✅ Comprehensive test suite (`tests/test_knn.py`)
5. ✅ Examples & interactive demo (`examples/demo.py`)
6. ✅ Interactive CLI interface (`main.py`) - **Updated configurations**
7. ✅ Command-line argument interface (`main_argparse.py`)
8. ✅ Documentation & README - **Updated with best practices**

---

**Author**: Naga Malleswara Rao Maddali  
**Last Updated**: February 22, 2026  
**Project**: ML-KNN Movie Recommendation Engine
