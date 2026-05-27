import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = BASE_DIR / "data" / "HDHI Admission data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def load_data(path: Path) -> pd.DataFrame:
    """
    Load the raw HDHI admission dataset.
    """
    df = pd.read_csv(path)
    return df


# ============================================================
# BASIC CLEANING
# ============================================================

def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean column names:
    - remove leading/trailing spaces
    - lowercase
    - replace spaces and symbols with underscores
    """
    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace(".", "", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace("/", "_", regex=False)
    )

    return df


def clean_string_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip spaces from string columns and replace obvious invalid symbols.
    """
    df = df.copy()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({
            "nan": np.nan,
            "NaN": np.nan,
            "EMPTY": np.nan,
            "": np.nan,
            "\\": np.nan
        })

    return df


def convert_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert admission and discharge dates.
    The dataset has mixed-looking date formats, so dayfirst=True is safer here.
    """
    df = df.copy()

    if "doa" in df.columns:
        df["admission_date"] = pd.to_datetime(df["doa"], errors="coerce", dayfirst=True)

    if "dod" in df.columns:
        df["discharge_date"] = pd.to_datetime(df["dod"], errors="coerce", dayfirst=True)

    return df


def convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert lab-related columns that may have been read as text into numeric values.
    """
    df = df.copy()

    numeric_cols = [
        "hb",
        "tlc",
        "platelets",
        "glucose",
        "urea",
        "creatinine",
        "bnp",
        "ef",
        "chest_infection"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def encode_categorical_variables(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode simple categorical variables into numeric format.
    """
    df = df.copy()

    if "gender" in df.columns:
        df["gender_male"] = df["gender"].map({
            "M": 1,
            "F": 0
        })

    if "rural" in df.columns:
        df["rural_binary"] = df["rural"].map({
            "R": 1,
            "U": 0
        })

    if "type_of_admission_emergency_opd" in df.columns:
        df["emergency_admission"] = df["type_of_admission_emergency_opd"].map({
            "E": 1,
            "O": 0
        })

    return df


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create simple date-based features from admission date.
    """
    df = df.copy()

    if "admission_date" in df.columns:
        df["admission_month"] = df["admission_date"].dt.month
        df["admission_day_of_week"] = df["admission_date"].dt.dayofweek

    return df


# ============================================================
# MISSING VALUES
# ============================================================

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values.

    Strategy:
    - BNP has many missing values, so we create a missing flag.
    - Numeric values are filled with the median.
    - Categorical values are filled with the mode.
    """
    df = df.copy()

    if "bnp" in df.columns:
        df["bnp_missing"] = df["bnp"].isna().astype(int)

    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns

    for col in numeric_cols:
        median_value = df[col].median()
        df[col] = df[col].fillna(median_value)

    categorical_cols = df.select_dtypes(include="object").columns

    for col in categorical_cols:
        if df[col].isna().sum() > 0:
            mode_value = df[col].mode()
            if len(mode_value) > 0:
                df[col] = df[col].fillna(mode_value[0])

    return df


# ============================================================
# FEATURE SELECTION
# ============================================================

def select_features_for_clustering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select a curated set of variables for clustering.

    Goal:
    Create patient groups that are useful for hospital operations:
    - patient complexity
    - emergency pressure
    - resource needs
    - length of stay
    - clinical severity

    BNP is excluded from clustering because it has many missing values.
    It remains available in clean_admission_data.csv for interpretation.
    """
    df = df.copy()

    selected_features = [
        # Demographics
        "age",
        "gender_male",
        "rural_binary",

        # Admission / operations
        "emergency_admission",
        "duration_of_stay",
        "duration_of_intensive_unit_stay",

        # Lab / clinical severity
        "hb",
        "tlc",
        "platelets",
        "glucose",
        "urea",
        "creatinine",
        "ef",

        # Medical history / comorbidities
        "smoking",
        "alcohol",
        "dm",
        "htn",
        "cad",

        # Acute cardiac severity
        "heart_failure",
        "shock",
        "cardiogenic_shock",
        "acs",
        "stemi",
        "nstemi",
        "usa"
    ]

    available_features = [
        col for col in selected_features
        if col in df.columns
    ]

    missing_features = [
        col for col in selected_features
        if col not in df.columns
    ]

    if missing_features:
        print("Warning: these selected features were not found and will be ignored:")
        print(missing_features)

    feature_df = df[available_features].copy()

    return feature_df


def scale_features(feature_df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize features for clustering.

    This is important because K-Means and PCA are distance-based.
    """
    scaler = StandardScaler()

    scaled_array = scaler.fit_transform(feature_df)

    scaled_df = pd.DataFrame(
        scaled_array,
        columns=feature_df.columns,
        index=feature_df.index
    )

    return scaled_df


# ============================================================
# MAIN PIPELINE
# ============================================================

def preprocess_data() -> None:
    print("Loading data...")
    df = load_data(RAW_DATA_PATH)

    print(f"Raw data shape: {df.shape}")

    print("Cleaning column names...")
    df = clean_column_names(df)

    print("Cleaning string values...")
    df = clean_string_values(df)

    print("Converting dates...")
    df = convert_dates(df)

    print("Converting numeric columns...")
    df = convert_numeric_columns(df)

    print("Encoding categorical variables...")
    df = encode_categorical_variables(df)

    print("Creating time features...")
    df = create_time_features(df)

    print("Handling missing values...")
    clean_df = handle_missing_values(df)

    print("Selecting clustering features...")
    feature_df = select_features_for_clustering(clean_df)

    print("Scaling features...")
    scaled_df = scale_features(feature_df)

    print("Saving outputs...")

    clean_df.to_csv(OUTPUT_DIR / "clean_admission_data.csv", index=False)
    feature_df.to_csv(OUTPUT_DIR / "features_for_clustering.csv", index=False)
    scaled_df.to_csv(OUTPUT_DIR / "scaled_features_for_clustering.csv", index=False)

    print("Done.")
    print(f"Clean data saved to: {OUTPUT_DIR / 'clean_admission_data.csv'}")
    print(f"Features saved to: {OUTPUT_DIR / 'features_for_clustering.csv'}")
    print(f"Scaled features saved to: {OUTPUT_DIR / 'scaled_features_for_clustering.csv'}")
    print(f"Final feature matrix shape: {scaled_df.shape}")


if __name__ == "__main__":
    preprocess_data()