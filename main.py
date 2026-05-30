from src.data_preprocessing import load_and_preprocess
from src.rfm_analysis import create_rfm
from src.pca_analysis import apply_pca
from src.clustering import elbow_method
from src.clustering import perform_clustering
from src.visualization import plot_elbow
from src.visualization import plot_clusters
from src.visualization import save_cluster_report

import pandas as pd

# Load Dataset
df = load_and_preprocess(
    "dataset/Mall_Customers.csv"
)

# RFM Analysis
rfm = create_rfm(df)

# PCA
pca_data = apply_pca(
    rfm[["Recency","Frequency","Monetary"]]
)

# Elbow Method
wcss = elbow_method(pca_data)

plot_elbow(wcss)

# Clustering
labels = perform_clustering(
    pca_data,
    n_clusters=5
)

rfm["Cluster"] = labels

# Visualization
plot_clusters(
    pca_data,
    labels
)

save_cluster_report(rfm)

print("Project Executed Successfully")