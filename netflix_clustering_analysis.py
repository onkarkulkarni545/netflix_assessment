"""
Netflix Movies and TV Shows Clustering Analysis
This script performs clustering analysis on Netflix content to group similar movies/shows

Problem Statement:
Apply unsupervised machine learning techniques to group Netflix's catalog of movies 
and TV shows into meaningful clusters based on their descriptive features.

Objectives:
- Handle missing values and clean the dataset
- Engineer features using NLP techniques
- Apply dimensionality reduction (PCA)
- Implement K-Means and Hierarchical Clustering
- Evaluate using Silhouette, Calinski-Harabasz, and Davies-Bouldin scores
- Visualize clusters with word clouds and scatter plots
- Develop content-based recommendation system using cosine similarity
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics.pairwise import cosine_similarity
from scipy.cluster.hierarchy import dendrogram, linkage
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

# Load the dataset
print("Loading Netflix dataset...")
df = pd.read_csv('NETFLIX MOVIES AND TV SHOWS CLUSTERING (1) (1).csv')

print(f"Dataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())

# Data Overview
print("\n" + "="*50)
print("DATA OVERVIEW")
print("="*50)
print(f"\nDataset Info:")
print(df.info())

print(f"\nMissing Values:")
print(df.isnull().sum())

print(f"\nBasic Statistics:")
print(df.describe())

# Handle missing values
print("\n" + "="*50)
print("DATA PREPROCESSING")
print("="*50)

# Fill missing values
df['director'] = df['director'].fillna('Unknown')
df['cast'] = df['cast'].fillna('Unknown')
df['country'] = df['country'].fillna('Unknown')
df['date_added'] = df['date_added'].fillna('Unknown')
df['rating'] = df['rating'].fillna('Unknown')

print("Missing values handled.")

# Create a combined text feature for clustering
df['combined_features'] = (
    df['type'] + ' ' + 
    df['listed_in'] + ' ' + 
    df['description'] + ' ' + 
    df['director'] + ' ' + 
    df['cast'] + ' ' + 
    df['country']
)

print("Combined features created for clustering.")


# Exploratory Data Analysis
print("\n" + "="*50)
print("EXPLORATORY DATA ANALYSIS")
print("="*50)

# Content type distribution
print("\nContent Type Distribution:")
print(df['type'].value_counts())

# Top countries
print("\nTop 10 Countries:")
top_countries = df['country'].str.split(',').explode().str.strip().value_counts().head(10)
print(top_countries)

# Top genres
print("\nTop 10 Genres:")
top_genres = df['listed_in'].str.split(',').explode().str.strip().value_counts().head(10)
print(top_genres)

# Rating distribution
print("\nRating Distribution:")
print(df['rating'].value_counts())

# Text Vectorization using TF-IDF
print("\n" + "="*50)
print("TEXT VECTORIZATION")
print("="*50)

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words='english',
    ngram_range=(1, 2),
    min_df=2
)

print("Applying TF-IDF vectorization...")
tfidf_matrix = tfidf.fit_transform(df['combined_features'])
print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")

# Determine optimal number of clusters using Elbow Method and Evaluation Metrics
print("\n" + "="*50)
print("FINDING OPTIMAL NUMBER OF CLUSTERS")
print("="*50)

inertias = []
silhouette_scores = []
calinski_scores = []
davies_bouldin_scores = []
K_range = range(2, 11)

print("Calculating metrics for different K values...")
print(f"{'K':<5} {'Inertia':<12} {'Silhouette':<12} {'Calinski-H':<12} {'Davies-B':<12}")
print("-" * 60)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(tfidf_matrix)
    
    inertias.append(kmeans.inertia_)
    
    # Calculate evaluation metrics
    sil_score = silhouette_score(tfidf_matrix, labels, sample_size=2000)
    cal_score = calinski_harabasz_score(tfidf_matrix.toarray(), labels)
    db_score = davies_bouldin_score(tfidf_matrix.toarray(), labels)
    
    silhouette_scores.append(sil_score)
    calinski_scores.append(cal_score)
    davies_bouldin_scores.append(db_score)
    
    print(f"{k:<5} {kmeans.inertia_:<12.2f} {sil_score:<12.4f} {cal_score:<12.2f} {db_score:<12.4f}")

# Plot Elbow curve and evaluation metrics
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Elbow Method
axes[0, 0].plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
axes[0, 0].set_xlabel('Number of Clusters (K)', fontsize=11)
axes[0, 0].set_ylabel('Inertia', fontsize=11)
axes[0, 0].set_title('Elbow Method For Optimal K', fontsize=12, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3)

# Silhouette Score (higher is better)
axes[0, 1].plot(K_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
axes[0, 1].set_xlabel('Number of Clusters (K)', fontsize=11)
axes[0, 1].set_ylabel('Silhouette Score', fontsize=11)
axes[0, 1].set_title('Silhouette Score (Higher is Better)', fontsize=12, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)

# Calinski-Harabasz Score (higher is better)
axes[1, 0].plot(K_range, calinski_scores, 'ro-', linewidth=2, markersize=8)
axes[1, 0].set_xlabel('Number of Clusters (K)', fontsize=11)
axes[1, 0].set_ylabel('Calinski-Harabasz Score', fontsize=11)
axes[1, 0].set_title('Calinski-Harabasz Score (Higher is Better)', fontsize=12, fontweight='bold')
axes[1, 0].grid(True, alpha=0.3)

# Davies-Bouldin Score (lower is better)
axes[1, 1].plot(K_range, davies_bouldin_scores, 'mo-', linewidth=2, markersize=8)
axes[1, 1].set_xlabel('Number of Clusters (K)', fontsize=11)
axes[1, 1].set_ylabel('Davies-Bouldin Score', fontsize=11)
axes[1, 1].set_title('Davies-Bouldin Score (Lower is Better)', fontsize=12, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('clustering_evaluation_metrics.png', dpi=300, bbox_inches='tight')
print("\nEvaluation metrics plot saved as 'clustering_evaluation_metrics.png'")
plt.close()


# Apply K-Means Clustering with optimal K
print("\n" + "="*50)
print("K-MEANS CLUSTERING")
print("="*50)

optimal_k = 6  # Based on elbow method and evaluation metrics
print(f"Using K={optimal_k} clusters")

kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10, max_iter=300)
df['cluster_kmeans'] = kmeans.fit_predict(tfidf_matrix)

# Calculate final metrics for K-Means
kmeans_silhouette = silhouette_score(tfidf_matrix, df['cluster_kmeans'], sample_size=2000)
kmeans_calinski = calinski_harabasz_score(tfidf_matrix.toarray(), df['cluster_kmeans'])
kmeans_davies = davies_bouldin_score(tfidf_matrix.toarray(), df['cluster_kmeans'])

print(f"\nK-Means Clustering Metrics (K={optimal_k}):")
print(f"  Silhouette Score: {kmeans_silhouette:.4f}")
print(f"  Calinski-Harabasz Score: {kmeans_calinski:.2f}")
print(f"  Davies-Bouldin Score: {kmeans_davies:.4f}")

print(f"\nK-Means Cluster distribution:")
print(df['cluster_kmeans'].value_counts().sort_index())

# Apply Hierarchical Agglomerative Clustering
print("\n" + "="*50)
print("HIERARCHICAL AGGLOMERATIVE CLUSTERING")
print("="*50)

print(f"Applying Hierarchical Clustering with {optimal_k} clusters...")
hierarchical = AgglomerativeClustering(n_clusters=optimal_k, linkage='ward')
df['cluster_hierarchical'] = hierarchical.fit_predict(tfidf_matrix.toarray())

# Calculate metrics for Hierarchical Clustering
hier_silhouette = silhouette_score(tfidf_matrix, df['cluster_hierarchical'], sample_size=2000)
hier_calinski = calinski_harabasz_score(tfidf_matrix.toarray(), df['cluster_hierarchical'])
hier_davies = davies_bouldin_score(tfidf_matrix.toarray(), df['cluster_hierarchical'])

print(f"\nHierarchical Clustering Metrics (K={optimal_k}):")
print(f"  Silhouette Score: {hier_silhouette:.4f}")
print(f"  Calinski-Harabasz Score: {hier_calinski:.2f}")
print(f"  Davies-Bouldin Score: {hier_davies:.4f}")

print(f"\nHierarchical Cluster distribution:")
print(df['cluster_hierarchical'].value_counts().sort_index())

# Compare both methods
print("\n" + "="*50)
print("CLUSTERING METHODS COMPARISON")
print("="*50)
print(f"{'Metric':<30} {'K-Means':<15} {'Hierarchical':<15}")
print("-" * 60)
print(f"{'Silhouette Score':<30} {kmeans_silhouette:<15.4f} {hier_silhouette:<15.4f}")
print(f"{'Calinski-Harabasz Score':<30} {kmeans_calinski:<15.2f} {hier_calinski:<15.2f}")
print(f"{'Davies-Bouldin Score':<30} {kmeans_davies:<15.4f} {hier_davies:<15.4f}")

# Use K-Means clusters for further analysis (typically performs better)
df['cluster'] = df['cluster_kmeans']

# Analyze clusters
print("\n" + "="*50)
print("CLUSTER ANALYSIS")
print("="*50)

for i in range(optimal_k):
    print(f"\n--- CLUSTER {i} ---")
    cluster_data = df[df['cluster'] == i]
    print(f"Size: {len(cluster_data)} items")
    
    # Most common type
    print(f"Type: {cluster_data['type'].value_counts().head(1).to_dict()}")
    
    # Most common genres
    genres = cluster_data['listed_in'].str.split(',').explode().str.strip().value_counts().head(3)
    print(f"Top Genres: {genres.to_dict()}")
    
    # Most common countries
    countries = cluster_data['country'].str.split(',').explode().str.strip().value_counts().head(3)
    print(f"Top Countries: {countries.to_dict()}")
    
    # Sample titles
    print(f"Sample Titles: {cluster_data['title'].head(3).tolist()}")

# Dimensionality Reduction for Visualization
print("\n" + "="*50)
print("VISUALIZATION - PCA & WORD CLOUDS")
print("="*50)

print("Applying PCA for 2D visualization...")
pca = PCA(n_components=2, random_state=42)
reduced_features = pca.fit_transform(tfidf_matrix.toarray())

print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total variance explained: {sum(pca.explained_variance_ratio_):.2%}")

# Create PCA visualization for K-Means
plt.figure(figsize=(14, 10))
scatter = plt.scatter(
    reduced_features[:, 0], 
    reduced_features[:, 1], 
    c=df['cluster'], 
    cmap='viridis', 
    alpha=0.6,
    s=50,
    edgecolors='black',
    linewidth=0.5
)
plt.colorbar(scatter, label='Cluster')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)', fontsize=12)
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)', fontsize=12)
plt.title('Netflix Content Clusters - K-Means (PCA Visualization)', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.savefig('cluster_visualization_kmeans.png', dpi=300, bbox_inches='tight')
print("K-Means cluster visualization saved as 'cluster_visualization_kmeans.png'")
plt.close()

# Create PCA visualization for Hierarchical
plt.figure(figsize=(14, 10))
scatter = plt.scatter(
    reduced_features[:, 0], 
    reduced_features[:, 1], 
    c=df['cluster_hierarchical'], 
    cmap='plasma', 
    alpha=0.6,
    s=50,
    edgecolors='black',
    linewidth=0.5
)
plt.colorbar(scatter, label='Cluster')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)', fontsize=12)
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)', fontsize=12)
plt.title('Netflix Content Clusters - Hierarchical (PCA Visualization)', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.savefig('cluster_visualization_hierarchical.png', dpi=300, bbox_inches='tight')
print("Hierarchical cluster visualization saved as 'cluster_visualization_hierarchical.png'")
plt.close()

# Generate Word Clouds for each cluster
print("\nGenerating word clouds for each cluster...")
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
axes = axes.flatten()

for i in range(optimal_k):
    cluster_data = df[df['cluster'] == i]
    text = ' '.join(cluster_data['combined_features'].values)
    
    wordcloud = WordCloud(
        width=800, 
        height=400, 
        background_color='white',
        colormap='viridis',
        max_words=100,
        relative_scaling=0.5,
        min_font_size=10
    ).generate(text)
    
    axes[i].imshow(wordcloud, interpolation='bilinear')
    axes[i].set_title(f'Cluster {i} (n={len(cluster_data)})', fontsize=14, fontweight='bold')
    axes[i].axis('off')

plt.tight_layout()
plt.savefig('cluster_wordclouds.png', dpi=300, bbox_inches='tight')
print("Word clouds saved as 'cluster_wordclouds.png'")
plt.close()


# Additional Visualizations
print("\nCreating additional visualizations...")

# Cluster size distribution
plt.figure(figsize=(10, 6))
cluster_counts = df['cluster'].value_counts().sort_index()
plt.bar(cluster_counts.index, cluster_counts.values, color='steelblue', alpha=0.7)
plt.xlabel('Cluster')
plt.ylabel('Number of Items')
plt.title('Distribution of Items Across Clusters')
plt.grid(True, alpha=0.3)
plt.savefig('cluster_distribution.png', dpi=300, bbox_inches='tight')
print("Cluster distribution saved as 'cluster_distribution.png'")
plt.close()

# Content type by cluster
plt.figure(figsize=(12, 6))
cluster_type = pd.crosstab(df['cluster'], df['type'])
cluster_type.plot(kind='bar', stacked=True, color=['#E50914', '#564d4d'], alpha=0.8)
plt.xlabel('Cluster')
plt.ylabel('Count')
plt.title('Content Type Distribution by Cluster')
plt.legend(title='Type')
plt.xticks(rotation=0)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('cluster_content_type.png', dpi=300, bbox_inches='tight')
print("Content type by cluster saved as 'cluster_content_type.png'")
plt.close()

# Save results
print("\n" + "="*50)
print("SAVING RESULTS")
print("="*50)

# Save clustered data
output_file = 'netflix_clustered_data.csv'
df.to_csv(output_file, index=False)
print(f"Clustered data saved to '{output_file}'")

# Create summary report
summary = []
for i in range(optimal_k):
    cluster_data = df[df['cluster'] == i]
    summary.append({
        'Cluster': i,
        'Size': len(cluster_data),
        'Movies': len(cluster_data[cluster_data['type'] == 'Movie']),
        'TV Shows': len(cluster_data[cluster_data['type'] == 'TV Show']),
        'Top Genre': cluster_data['listed_in'].str.split(',').explode().str.strip().value_counts().index[0],
        'Top Country': cluster_data['country'].str.split(',').explode().str.strip().value_counts().index[0]
    })

summary_df = pd.DataFrame(summary)
summary_df.to_csv('cluster_summary.csv', index=False)
print(f"Cluster summary saved to 'cluster_summary.csv'")

# Content-Based Recommendation System
print("\n" + "="*50)
print("CONTENT-BASED RECOMMENDATION SYSTEM")
print("="*50)

print("Building recommendation system using cosine similarity...")

# Calculate cosine similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
print(f"Cosine similarity matrix shape: {cosine_sim.shape}")

# Create a function to get recommendations
def get_recommendations(title, cosine_sim=cosine_sim, df=df, top_n=10):
    """
    Get top N recommendations for a given title based on cosine similarity
    """
    # Get the index of the title
    try:
        idx = df[df['title'].str.lower() == title.lower()].index[0]
    except:
        return f"Title '{title}' not found in the dataset."
    
    # Get similarity scores for all titles
    sim_scores = list(enumerate(cosine_sim[idx]))
    
    # Sort by similarity score (descending)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Get top N similar titles (excluding the title itself)
    sim_scores = sim_scores[1:top_n+1]
    
    # Get title indices
    title_indices = [i[0] for i in sim_scores]
    similarity_scores = [i[1] for i in sim_scores]
    
    # Return recommendations
    recommendations = df.iloc[title_indices][['title', 'type', 'listed_in', 'cluster']].copy()
    recommendations['similarity_score'] = similarity_scores
    
    return recommendations

# Test the recommendation system with sample titles
print("\n" + "="*50)
print("SAMPLE RECOMMENDATIONS")
print("="*50)

# Get some sample titles from different clusters
sample_titles = []
for cluster_id in range(min(3, optimal_k)):
    cluster_titles = df[df['cluster'] == cluster_id]['title'].head(1).values
    if len(cluster_titles) > 0:
        sample_titles.append(cluster_titles[0])

for sample_title in sample_titles:
    print(f"\n{'='*70}")
    print(f"Recommendations for: '{sample_title}'")
    print('='*70)
    recommendations = get_recommendations(sample_title, top_n=5)
    if isinstance(recommendations, str):
        print(recommendations)
    else:
        for idx, row in recommendations.iterrows():
            print(f"\n{row['title']}")
            print(f"  Type: {row['type']}")
            print(f"  Genres: {row['listed_in']}")
            print(f"  Cluster: {row['cluster']}")
            print(f"  Similarity: {row['similarity_score']:.4f}")

# Save recommendation function for later use
print("\n\nRecommendation system ready!")
print("You can use get_recommendations(title, top_n=10) to get recommendations for any title.")

print("\n" + "="*50)
print("ANALYSIS COMPLETE!")
print("="*50)
print("\nGenerated Files:")
print("1. clustering_evaluation_metrics.png - Comprehensive evaluation metrics")
print("2. cluster_visualization_kmeans.png - K-Means PCA visualization")
print("3. cluster_visualization_hierarchical.png - Hierarchical PCA visualization")
print("4. cluster_wordclouds.png - Word clouds for each cluster")
print("5. cluster_distribution.png - Cluster size distribution")
print("6. cluster_content_type.png - Content type by cluster")
print("7. netflix_clustered_data.csv - Full dataset with cluster labels")
print("8. cluster_summary.csv - Summary statistics for each cluster")
print("\nRecommendation System: Use get_recommendations(title, top_n=10) function")
