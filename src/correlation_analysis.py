import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = BASE_DIR / "outputs"

FEATURES_PATH = OUTPUT_DIR / "features_for_clustering.csv"

CORRELATION_MATRIX_PATH = OUTPUT_DIR / "correlation_matrix.csv"
HIGH_CORRELATION_PAIRS_PATH = OUTPUT_DIR / "high_correlation_pairs.csv"
REDUCED_FEATURES_PATH = OUTPUT_DIR / "features_for_clustering_reduced.csv"


# ============================================================
# CONFIG
# ============================================================

CORRELATION_THRESHOLD = 0.80


# ============================================================
# LOAD DATA
# ============================================================

def load_features() -> pd.DataFrame:
    return pd.read_csv(FEATURES_PATH)


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def calculate_correlation_matrix(features: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Pearson correlation matrix.

    Pearson correlation is fine here because the dataset used for clustering
    is already numeric. However, binary variables should be interpreted carefully.
    """
    return features.corr(method="pearson")


def find_highly_correlated_pairs(corr_matrix: pd.DataFrame, threshold: float = 0.80) -> pd.DataFrame:
    """
    Find pairs of variables with absolute correlation above the threshold.
    """
    pairs = []

    columns = corr_matrix.columns

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            col_1 = columns[i]
            col_2 = columns[j]
            corr_value = corr_matrix.loc[col_1, col_2]

            if abs(corr_value) >= threshold:
                pairs.append({
                    "feature_1": col_1,
                    "feature_2": col_2,
                    "correlation": corr_value,
                    "absolute_correlation": abs(corr_value)
                })

    high_corr_df = pd.DataFrame(pairs)

    if not high_corr_df.empty:
        high_corr_df = high_corr_df.sort_values(
            by="absolute_correlation",
            ascending=False
        )

    return high_corr_df


def suggest_features_to_remove(high_corr_df: pd.DataFrame) -> list:
    """
    Suggest variables to remove from highly correlated pairs.

    This uses a simple rule-based approach:
    - Prefer keeping operational/resource variables
    - Prefer keeping continuous clinical variables over diagnosis flags
    - Remove variables that are more redundant or less useful for interpretation
    """

    preferred_keep = {
        "duration_of_stay",
        "duration_of_intensive_unit_stay",
        "emergency_admission",
        "age",
        "creatinine",
        "urea",
        "ef",
        "heart_failure",
        "shock",
        "cardiogenic_shock"
    }

    suggested_remove = set()

    for _, row in high_corr_df.iterrows():
        feature_1 = row["feature_1"]
        feature_2 = row["feature_2"]

        if feature_1 in suggested_remove or feature_2 in suggested_remove:
            continue

        if feature_1 in preferred_keep and feature_2 not in preferred_keep:
            suggested_remove.add(feature_2)

        elif feature_2 in preferred_keep and feature_1 not in preferred_keep:
            suggested_remove.add(feature_1)

        else:
            # If neither is clearly preferred, remove the second feature by default.
            suggested_remove.add(feature_2)

    return sorted(list(suggested_remove))


def create_reduced_feature_set(features: pd.DataFrame, features_to_remove: list) -> pd.DataFrame:
    """
    Remove suggested highly correlated variables.
    """
    existing_features_to_remove = [
        col for col in features_to_remove
        if col in features.columns
    ]

    reduced_features = features.drop(columns=existing_features_to_remove)

    return reduced_features


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_correlation_analysis():
    print("Loading clustering features...")
    features = load_features()

    print(f"Original feature shape: {features.shape}")

    print("Calculating correlation matrix...")
    corr_matrix = calculate_correlation_matrix(features)

    print("Finding highly correlated feature pairs...")
    high_corr_df = find_highly_correlated_pairs(
        corr_matrix,
        threshold=CORRELATION_THRESHOLD
    )

    print("Saving correlation outputs...")
    corr_matrix.to_csv(CORRELATION_MATRIX_PATH)
    high_corr_df.to_csv(HIGH_CORRELATION_PAIRS_PATH, index=False)

    if high_corr_df.empty:
        print("No highly correlated pairs found.")
        reduced_features = features.copy()
        features_to_remove = []
    else:
        print("Highly correlated pairs found:")
        print(high_corr_df)

        features_to_remove = suggest_features_to_remove(high_corr_df)

        print("Suggested features to remove:")
        print(features_to_remove)

        reduced_features = create_reduced_feature_set(
            features,
            features_to_remove
        )

    reduced_features.to_csv(REDUCED_FEATURES_PATH, index=False)

    print("Done.")
    print(f"Correlation matrix saved to: {CORRELATION_MATRIX_PATH}")
    print(f"High correlation pairs saved to: {HIGH_CORRELATION_PAIRS_PATH}")
    print(f"Reduced features saved to: {REDUCED_FEATURES_PATH}")
    print(f"Reduced feature shape: {reduced_features.shape}")


if __name__ == "__main__":
    run_correlation_analysis()