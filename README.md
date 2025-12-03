# Clustering Algorithms Assignment

This repository contains comprehensive implementations of various clustering algorithms and their applications across different data types including numerical data, time series, text, images, and audio.

## 📋 Assignment Overview

This assignment explores clustering techniques ranging from fundamental algorithms implemented from scratch to state-of-the-art methods using pre-trained models and embeddings. Each notebook includes proper documentation, visualizations, and clustering quality metrics.

## 📂 Assignment Structure

### Part A: K-Means Clustering from Scratch
**File:** `kmeans_scratch.ipynb`

- Implementation of K-Means algorithm without using libraries
- Custom distance calculation and centroid updates
- Elbow method for optimal K selection
- Silhouette score analysis
- Visualization of cluster formation process

**Key Concepts:**
- Euclidean distance computation
- Centroid initialization (random, k-means++)
- Iterative cluster assignment
- Convergence criteria

### Part B: Hierarchical Clustering
**File:** `hierarchical_clustering.ipynb`

- Agglomerative and divisive clustering
- Dendrogram visualization
- Linkage methods (single, complete, average, ward)
- Optimal number of clusters determination
- Clustering quality metrics

**Libraries Used:** scipy, scikit-learn

### Part C: Gaussian Mixture Models (GMM)
**File:** `gaussian_mixture_models.ipynb`

- Probabilistic clustering approach
- Expectation-Maximization algorithm
- Comparison with K-Means
- BIC/AIC for model selection
- Covariance structure exploration

**Libraries Used:** scikit-learn

### Part D: DBSCAN Clustering with PyCaret
**File:** `dbscan_pycaret.ipynb`

- Density-based clustering
- Handling noise and outliers
- Automatic parameter tuning with PyCaret
- Comparison with distance-based methods
- Application on non-spherical clusters

**Libraries Used:** pycaret

### Part E: Anomaly Detection with PyOD
**File:** `anomaly_detection_pyod.ipynb`

- Univariate and multivariate anomaly detection
- Multiple detection algorithms (LOF, Isolation Forest, etc.)
- Time series anomaly detection
- Visualization of anomalies
- Performance metrics (precision, recall, F1)

**Libraries Used:** pyod, pandas

### Part F: Time Series Clustering with Pretrained Models
**File:** `timeseries_clustering.ipynb`

- Feature extraction from time series
- DTW (Dynamic Time Warping) distance
- Pretrained model embeddings
- Clustering stock market data
- Temporal pattern recognition

**Libraries Used:** tslearn, tensorflow/pytorch

### Part G: Document Clustering with LLM Embeddings
**File:** `doc_clustering_llm.ipynb`

- Text preprocessing and cleaning
- State-of-the-art embeddings (Sentence-BERT, OpenAI)
- Semantic similarity computation
- Topic clustering
- Visualization with t-SNE/UMAP

**Libraries Used:** sentence-transformers, sklearn

### Part H: Image Clustering with ImageBind
**File:** `image_clustering_imagebind.ipynb`

- ImageBind multimodal embeddings
- Feature extraction from images
- Visual similarity clustering
- Cross-modal applications
- Cluster visualization

**Libraries Used:** imagebind, torch

### Part I: Audio Clustering with ImageBind
**File:** `audio_clustering_imagebind.ipynb`

- Audio feature extraction
- Spectral analysis
- ImageBind audio embeddings
- Music genre clustering
- Audio pattern recognition

**Libraries Used:** imagebind, librosa, torch

## 🎯 Clustering Quality Metrics

All notebooks include appropriate evaluation metrics:

- **Silhouette Score**: Measures how similar an object is to its own cluster
- **Davies-Bouldin Index**: Ratio of within-cluster to between-cluster distances
- **Calinski-Harabasz Score**: Ratio of between-cluster to within-cluster dispersion
- **Elbow Method**: Optimal K selection using within-cluster sum of squares
- **Dendrogram Analysis**: For hierarchical clustering
- **BIC/AIC**: For probabilistic models

## 🚀 Getting Started

### Prerequisites

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy
pip install pycaret pyod tslearn sentence-transformers
pip install librosa torch torchvision
```

### Running the Notebooks

1. Clone the repository
2. Install dependencies
3. Open notebooks in Google Colab or Jupyter
4. Run cells sequentially

## 📊 Datasets

Datasets are sourced from:
- [Papers with Code Datasets](https://paperswithcode.com/datasets)
- UCI Machine Learning Repository
- Kaggle public datasets
- Synthetic data generation for demonstrations

## 🔍 Key Learning Outcomes

- Understanding fundamental clustering algorithms
- Implementing algorithms from scratch
- Applying advanced clustering techniques
- Working with different data modalities
- Evaluating clustering quality
- Using state-of-the-art embeddings
- Practical applications of clustering

## 📚 References

Each notebook contains specific references to:
- Research papers
- Documentation links
- Tutorial resources
- Example implementations

## 👤 Author

Parth Maradia

## 📝 License

Educational use only.

---

**Note:** Each notebook is self-contained with detailed explanations, visualizations, and complete implementations. Follow the progression from basic to advanced techniques for best learning experience.