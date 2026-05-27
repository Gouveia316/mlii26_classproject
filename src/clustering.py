import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = BASE_DIR / "outputs"

SCALED_FEATURES_PATH = OUTPUT_DIR / "scaled_features_for_clustering.csv"
FEATURES_PATH = OUTPUT_DIR / "features_for_clustering.csv"
CLEAN_DATA_PATH = OUTPUT_DIR / "clean_admission_data.csv"

KMEANS_EVALUATION_PATH = OUTPUT_DIR / "kmeans_evaluation.csv"
CLUSTERED_DATA_PATH = OUTPUT_DIR / "clustered_admission_data.csv"
CLUSTER_SUMMARY_PATH = OUTPUT_DIR / "cluster_summary.csv"
PCA_COORDINATES_PATH = OUTPUT_DIR / "pca_coordinates.csv"
PCA_LOADINGS_PATH = OUTPUT_DIR / "pca_loadings.csv"


# ============================================================
# LOAD DATA
# ============================================================

def load_preprocessed_data():
    """
    Load the outputs created by preprocessing.py.
    """
    scaled_features = pd.read_csv(SCALED_FEATURES_PATH)
    original_features = pd.read_csv(FEATURES_PATH)
    clean_data = pd.read_csv(CLEAN_DATA_PATH)

    return scaled_features, original_features, clean_data


# ============================================================
# K-MEANS EVALUATION
# ============================================================

def evaluate_kmeans(scaled_features, k_min=2, k_max=10):
    """
    Test several values of k using:
    - inertia
    - silhouette score

    Inertia helps with the elbow method.
    Silhouette helps measure how separated the clusters are.
    """
    results = []

    for k in range(k_min, k_max + 1):
        print(f"Testing K-Means with k={k}...")

        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = kmeans.fit_predict(scaled_features)

        inertia = kmeans.inertia_
        silhouette = silhouette_score(scaled_features, labels)

        results.append({
            "k": k,
            "inertia": inertia,
            "silhouette_score": silhouette
        })

    evaluation_df = pd.DataFrame(results)

    return evaluation_df


# ============================================================
# FINAL K-MEANS MODEL
# ============================================================

def run_kmeans(scaled_features, n_clusters=4):
    """
    Run final K-Means model.

    You can change n_clusters after checking kmeans_evaluation.csv.
    """
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(scaled_features)

    return labels, kmeans


# ============================================================
# SECOND UNSUPERVISED MODEL
# ============================================================

def run_hierarchical_clustering(scaled_features, n_clusters=4):
    """
    Run Agglomerative Clustering as a second unsupervised algorithm.

    This helps satisfy the project requirement of applying at least two methods.
    """
    hierarchical = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )

    labels = hierarchical.fit_predict(scaled_features)

    return labels


def run_dbscan(scaled_features):
    """
    Optional DBSCAN model.

    DBSCAN may not work perfectly here because medical datasets can be high-dimensional
    and sparse. Still useful as an alternative exploration method.
    """
    dbscan = DBSCAN(
        eps=3,
        min_samples=20
    )

    labels = dbscan.fit_predict(scaled_features)

    return labels


# ============================================================
# PCA
# ============================================================

def run_pca(scaled_features, n_components=2):
    """
    Reduce features to 2D using PCA for visualization.
    """
    pca = PCA(n_components=n_components, random_state=42)

    pca_coordinates = pca.fit_transform(scaled_features)

    pca_df = pd.DataFrame(
        pca_coordinates,
        columns=["pca_1", "pca_2"]
    )

    explained_variance = pca.explained_variance_ratio_

    print(f"PCA 1 explains: {explained_variance[0]:.2%} of variance")
    print(f"PCA 2 explains: {explained_variance[1]:.2%} of variance")
    print(f"Total explained variance: {explained_variance.sum():.2%}")

    return pca_df, pca


def get_pca_loadings(pca, feature_names):
    """
    Get PCA loadings to understand which variables influence the PCA axes.
    """
    loadings = pd.DataFrame(
        pca.components_.T,
        columns=["pca_1_loading", "pca_2_loading"],
        index=feature_names
    )

    loadings = loadings.reset_index().rename(columns={"index": "feature"})

    loadings["abs_pca_1_loading"] = loadings["pca_1_loading"].abs()
    loadings["abs_pca_2_loading"] = loadings["pca_2_loading"].abs()

    return loadings


# ============================================================
# CLUSTER INTERPRETATION
# ============================================================

def create_cluster_summary(clustered_data, original_features):
    """
    Create a summary table with the average value of each feature per cluster.

    This is useful to interpret the clusters.
    """
    summary = original_features.copy()
    summary["kmeans_cluster"] = clustered_data["kmeans_cluster"]

    cluster_summary = summary.groupby("kmeans_cluster").mean(numeric_only=True)

    cluster_summary["cluster_size"] = summary.groupby("kmeans_cluster").size()

    cluster_summary = cluster_summary.reset_index()

    return cluster_summary


def create_app_ready_pca_data(pca_df, clustered_data):
    """
    Create a lighter CSV for the web app.

    This file contains:
    - PCA coordinates
    - cluster labels
    - important readable variables
    """
    app_df = pca_df.copy()

    app_df["kmeans_cluster"] = clustered_data["kmeans_cluster"]
    app_df["hierarchical_cluster"] = clustered_data["hierarchical_cluster"]

    readable_cols = [
        "age",
        "gender",
        "rural",
        "type_of_admission_emergency_opd",
        "outcome",
        "duration_of_stay",
        "dm",
        "htn",
        "cad",
        "ckd",
        "heart_failure",
        "ef",
        "creatinine",
        "glucose",
        "bnp"
    ]

    for col in readable_cols:
        if col in clustered_data.columns:
            app_df[col] = clustered_data[col]

    return app_df


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_clustering_pipeline(n_clusters=4):
    print("Loading preprocessed data...")
    scaled_features, original_features, clean_data = load_preprocessed_data()

    print(f"Scaled features shape: {scaled_features.shape}")

    print("Evaluating K-Means...")
    evaluation_df = evaluate_kmeans(scaled_features, k_min=2, k_max=10)
    evaluation_df.to_csv(KMEANS_EVALUATION_PATH, index=False)

    print("K-Means evaluation results:")
    print(evaluation_df)

    print(f"Running final K-Means with k={n_clusters}...")
    kmeans_labels, kmeans_model = run_kmeans(
        scaled_features,
        n_clusters=n_clusters
    )

    print("Running Hierarchical Clustering...")
    hierarchical_labels = run_hierarchical_clustering(
        scaled_features,
        n_clusters=n_clusters
    )

    print("Running PCA...")
    pca_df, pca_model = run_pca(scaled_features, n_components=2)

    print("Creating final clustered dataset...")
    clustered_data = clean_data.copy()
    clustered_data["kmeans_cluster"] = kmeans_labels
    clustered_data["hierarchical_cluster"] = hierarchical_labels

    print("Creating cluster summary...")
    cluster_summary = create_cluster_summary(
        clustered_data,
        original_features
    )

    print("Creating PCA loadings...")
    pca_loadings = get_pca_loadings(
        pca_model,
        scaled_features.columns
    )

    print("Creating app-ready PCA data...")
    app_pca_df = create_app_ready_pca_data(
        pca_df,
        clustered_data
    )

    print("Saving outputs...")
    clustered_data.to_csv(CLUSTERED_DATA_PATH, index=False)
    cluster_summary.to_csv(CLUSTER_SUMMARY_PATH, index=False)
    app_pca_df.to_csv(PCA_COORDINATES_PATH, index=False)
    pca_loadings.to_csv(PCA_LOADINGS_PATH, index=False)

    print("Done.")
    print(f"K-Means evaluation saved to: {KMEANS_EVALUATION_PATH}")
    print(f"Clustered data saved to: {CLUSTERED_DATA_PATH}")
    print(f"Cluster summary saved to: {CLUSTER_SUMMARY_PATH}")
    print(f"PCA coordinates saved to: {PCA_COORDINATES_PATH}")
    print(f"PCA loadings saved to: {PCA_LOADINGS_PATH}")


if __name__ == "__main__":
    run_clustering_pipeline(n_clusters=2)