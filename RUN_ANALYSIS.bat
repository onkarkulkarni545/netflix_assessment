@echo off
echo ========================================
echo Netflix Clustering Analysis
echo ========================================
echo.
echo Installing required packages...
pip install -r requirements.txt
echo.
echo ========================================
echo Running clustering analysis...
echo ========================================
echo.
python netflix_clustering_analysis.py
echo.
echo ========================================
echo Analysis Complete!
echo Check the generated PNG and CSV files
echo ========================================
pause
