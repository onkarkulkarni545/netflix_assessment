# Netflix Movies and TV Shows Clustering Analysis

## Problem Statement
This project applies unsupervised machine learning techniques to group Netflix's catalog of movies and TV shows into meaningful clusters based on their descriptive features—without relying on user interaction data.

### Background
Netflix offers thousands of movies and TV shows to a global user base. While this vast library enhances choice, it also introduces complexity in content discovery. Traditional recommendation systems may falter with new titles (cold start problem), unfamiliar genres, or inconsistent metadata.

### The Challenge
To address these limitations, this project explores unsupervised learning techniques, specifically clustering, to discover hidden patterns and inherent groupings among Netflix titles based on content-related attributes.

## Objectives
- **Data Cleaning**: Handle missing values, inconsistent text data, and unnecessary features
- **Feature Engineering**: Extract features from text-based fields using NLP techniques
- **Dimensionality Reduction**: Apply PCA to handle high-dimensional TF-IDF vectors
- **Clustering Algorithms**: Implement and compare K-Means and Hierarchical Agglomerative Clustering
- **Evaluation Metrics**: Assess cluster quality using Silhouette Score, Calinski-Harabasz Score, and Davies-Bouldin Score
- **Visualization**: Create word clouds, bar charts, and dimensionality-reduced scatter plots
- **Recommendation System**: Develop content-based recommendations using cosine similarity

## Dataset
- **File**: `NETFLIX MOVIES AND TV SHOWS CLUSTERING (1) (1).csv`
- **Features**: show_id, type, title, director, cast, country, date_added, release_year, rating, duration, listed_in, description

## Installation

1. Install Python (3.7 or higher)
2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

Run the clustering analysis:
```bash
python netflix_clustering_analysis.py
```

## Output Files

The script generates the following files:

### Visualizations
1. **clustering_evaluation_metrics.png** - Comprehensive evaluation metrics (Elbow, Silhouette, Calinski-Harabasz, Davies-Bouldin)
2. **cluster_visualization_kmeans.png** - 2D PCA visualization of K-Means clusters
3. **cluster_visualization_hierarchical.png** - 2D PCA visualization of Hierarchical clusters
4. **cluster_wordclouds.png** - Word clouds showing key terms for each cluster
5. **cluster_distribution.png** - Bar chart showing cluster sizes
6. **cluster_content_type.png** - Content type distribution across clusters

### Data Files
7. **netflix_clustered_data.csv** - Original data with cluster assignments (both K-Means and Hierarchical)
8. **cluster_summary.csv** - Summary statistics for each cluster

### Recommendation System
The script also provides a `get_recommendations(title, top_n=10)` function for content-based recommendations using cosine similarity.

## Methodology

### 1. Data Preprocessing
   - Handle missing values in director, cast, country, rating fields
   - Combine relevant text features (type, genre, description, cast, director, country)
   - Clean and normalize text data

### 2. Feature Engineering
   - TF-IDF vectorization with 5000 features
   - Bigram analysis (1-2 grams) for better context
   - Stop words removal

### 3. Optimal Cluster Selection
   - Elbow method analysis
   - Silhouette Score evaluation (higher is better)
   - Calinski-Harabasz Score (higher is better)
   - Davies-Bouldin Score (lower is better)

### 4. Clustering Algorithms
   - **K-Means Clustering**: Partition-based clustering
   - **Hierarchical Agglomerative Clustering**: Bottom-up hierarchical approach
   - Comparison of both methods using evaluation metrics

### 5. Dimensionality Reduction
   - PCA (Principal Component Analysis) for 2D visualization
   - Variance explained analysis

### 6. Visualization
   - PCA scatter plots for both clustering methods
   - Word clouds for each cluster
   - Cluster distribution charts
   - Content type analysis by cluster

### 7. Recommendation System
   - Cosine similarity matrix computation
   - Content-based filtering
   - Top-N recommendations for any title

## Key Insights

The clustering analysis groups Netflix content into distinct categories based on:
- **Content type**: Movie vs TV Show distribution
- **Genre combinations**: Action, Drama, Comedy, International, etc.
- **Geographic origin**: Country-specific content patterns
- **Cast and director patterns**: Collaboration networks
- **Content descriptions**: Thematic similarities

## Technologies Used
- **Python 3.x**: Core programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical operations
- **Scikit-learn**: Machine learning algorithms (K-Means, Hierarchical, PCA, TF-IDF)
- **Matplotlib & Seaborn**: Data visualization
- **WordCloud**: Text visualization
- **SciPy**: Scientific computing and hierarchical clustering


## Broader Impact

Clustering-based content grouping enables Netflix (or any streaming platform) to:

1. **Cold Start Problem**: Recommend newly added or low-traffic content by identifying its similarity to popular shows
2. **Content Discovery**: Enable genre-level exploration beyond traditional classification
3. **Regional Insights**: Identify regional or genre-specific viewing trends for better content acquisition strategies
4. **User Experience**: Improve the experience for exploratory viewers who want to browse by theme or mood instead of rigid categories
5. **Personalization**: Support personalized recommendations by suggesting content from similar clusters

## Evaluation Metrics Explained

- **Silhouette Score** (Range: -1 to 1): Measures how similar an object is to its own cluster compared to other clusters. Higher values indicate better-defined clusters.

- **Calinski-Harabasz Score** (Higher is better): Ratio of between-cluster dispersion to within-cluster dispersion. Higher values indicate dense, well-separated clusters.

- **Davies-Bouldin Score** (Lower is better): Average similarity ratio of each cluster with its most similar cluster. Lower values indicate better separation between clusters.

## Future Enhancements

- Incorporate user interaction data for hybrid recommendations
- Implement DBSCAN for density-based clustering
- Add sentiment analysis on descriptions
- Create interactive dashboard for cluster exploration
- Implement real-time recommendation API

## License

This project is for educational purposes.
