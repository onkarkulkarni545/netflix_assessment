# Quick Start Guide - Netflix Clustering Project

## Prerequisites
- Python 3.7 or higher installed
- pip package manager

## Installation Steps

### Step 1: Install Required Packages
```bash
pip install -r requirements.txt
```

### Step 2: Verify Dataset
Make sure you have the dataset file in the same directory:
- `NETFLIX MOVIES AND TV SHOWS CLUSTERING (1) (1).csv`

### Step 3: Run the Analysis
```bash
python netflix_clustering_analysis.py
```

The script will:
- Load and preprocess the data
- Perform exploratory data analysis
- Apply TF-IDF vectorization
- Find optimal number of clusters
- Run K-Means and Hierarchical clustering
- Generate visualizations
- Create recommendation system
- Save all results

## Expected Runtime
- Small dataset (< 1000 rows): ~1-2 minutes
- Medium dataset (1000-5000 rows): ~3-5 minutes
- Large dataset (> 5000 rows): ~5-10 minutes

## Output Files Location
All generated files will be saved in the current directory:
- PNG images for visualizations
- CSV files for clustered data

## Using Jupyter Notebook (Alternative)
If you prefer interactive analysis:
```bash
jupyter notebook netflix_clustering_notebook.ipynb
```

## Troubleshooting

### Issue: Module not found
**Solution**: Install missing package
```bash
pip install <package-name>
```

### Issue: Memory error
**Solution**: Reduce TF-IDF features or use sampling
- Edit `max_features=5000` to a lower value (e.g., 3000)

### Issue: Slow execution
**Solution**: Reduce sample size for metrics calculation
- Edit `sample_size=2000` to a lower value (e.g., 1000)

## Getting Recommendations

After running the script, you can use the recommendation function:

```python
# Example usage
recommendations = get_recommendations('Stranger Things', top_n=10)
print(recommendations)
```

## Next Steps

1. Explore the generated visualizations
2. Analyze cluster characteristics in `cluster_summary.csv`
3. Test the recommendation system with different titles
4. Experiment with different numbers of clusters
5. Try different clustering algorithms

## Support

For issues or questions:
1. Check the README.md for detailed documentation
2. Review the problem statement in `Problem Statement - Netflix Movies.txt`
3. Examine the code comments in `netflix_clustering_analysis.py`
