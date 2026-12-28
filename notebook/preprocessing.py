import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_data(filepath: str) -> pd.DataFrame:
    """Load the raw CSV dataset."""
    return pd.read_csv(filepath)


def inspect_data(df: pd.DataFrame) -> None:
    """Print shape, data types, and explicit NaN counts."""
    print(f"Shape: {df.shape}")
    print("\n--- Data Types ---")
    print(df.dtypes)
    print("\n--- Explicit Missing Values (NaN) ---")
    print(df.isna().sum())


def drop_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop completely empty rows (all NaN) and reset index."""
    df = df.dropna(how="all").reset_index(drop=True)
    return df


# --- Column-by-Column Cleaning ---

def drop_identifier_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop non-predictive identifier/text columns:
    - instance_id: unique row ID
    - track_name: high-cardinality song title
    - obtained_date: data collection date
    """
    cols_to_drop = [c for c in ["instance_id", "track_name", "obtained_date"] if c in df.columns]
    return df.drop(columns=cols_to_drop)


def clean_artist_name(df: pd.DataFrame) -> pd.DataFrame:
    """Replace 'empty_field' placeholder in artist_name with 'Unknown' or drop column."""
    # Because artist_name has thousands of unique values, we clean the placeholder first.
    # For ML modelling, you can either frequency-encode it or drop it.
    df["artist_name"] = df["artist_name"].replace("empty_field", np.nan)
    df["artist_name"] = df["artist_name"].fillna("Unknown")
    return df


def encode_artist_name_freq(df: pd.DataFrame) -> pd.DataFrame:
    """Convert artist_name into a numeric frequency count (how often the artist appears)."""
    freq = df["artist_name"].value_counts()
    df["artist_freq"] = df["artist_name"].map(freq)
    return df.drop(columns=["artist_name"])


def clean_popularity(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure popularity is numeric and impute any missing values with median."""
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce")
    df["popularity"] = df["popularity"].fillna(df["popularity"].median())
    return df


def clean_audio_numerics(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Ensure a numeric audio feature column has no NaNs (fill with median)."""
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col] = df[col].fillna(df[col].median())
    return df


def clean_duration_ms(df: pd.DataFrame) -> pd.DataFrame:
    """Replace disguised missing value (-1.0) in duration_ms with NaN, then median."""
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df["duration_ms"] = df["duration_ms"].replace(-1.0, np.nan)
    df["duration_ms"] = df["duration_ms"].fillna(df["duration_ms"].median())
    return df


def clean_tempo(df: pd.DataFrame) -> pd.DataFrame:
    """Replace disguised missing value ('?') in tempo with NaN, convert to float, fill median."""
    df["tempo"] = df["tempo"].replace("?", np.nan)
    df["tempo"] = pd.to_numeric(df["tempo"], errors="coerce")
    df["tempo"] = df["tempo"].fillna(df["tempo"].median())
    return df


def encode_key(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the musical 'key' column (categorical nominal data)."""
    df["key"] = df["key"].fillna(df["key"].mode()[0])
    df = pd.get_dummies(df, columns=["key"], prefix="key", dtype=int)
    return df


def encode_mode(df: pd.DataFrame) -> pd.DataFrame:
    """Binary encode 'mode' (Major -> 1, Minor -> 0)."""
    df["mode"] = df["mode"].fillna(df["mode"].mode()[0])
    df["mode"] = df["mode"].map({"Major": 1, "Minor": 0})
    return df


def encode_target_genre(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Label-encode the target column 'music_genre' and return the mapping dictionary."""
    df = df.dropna(subset=["music_genre"]).copy()
    le = LabelEncoder()
    df["music_genre"] = le.fit_transform(df["music_genre"])
    label_mapping = dict(zip(le.classes_, range(len(le.classes_))))
    return df, label_mapping


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove any exact duplicate rows."""
    return df.drop_duplicates().reset_index(drop=True)


def scale_features(df: pd.DataFrame, target_col: str = "music_genre") -> pd.DataFrame:
    """Standardize numerical feature columns using StandardScaler (leaves target untouched)."""
    feature_cols = [c for c in df.columns if c != target_col and not c.startswith("key_") and c != "mode"]
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    return df


def save_cleaned_data(df: pd.DataFrame, output_path: str) -> None:
    """Export the cleaned dataset to CSV."""
    df.to_csv(output_path, index=False)
    print(f"Saved cleaned dataset to {output_path} | Shape: {df.shape}")

def find_missing_values(df: pd.DataFrame) -> None:
    """Identify both explicit NaNs and disguised missing values across all columns."""
    print("=== 1. Explicit Missing Values (NaN) ===")
    na_counts = df.isna().sum()
    print(na_counts[na_counts > 0])
    print(f"\nCompletely empty rows (all NaN): {df.isna().all(axis=1).sum()}")

    print("\n=== 2. Disguised Missing Values ===")
    if "tempo" in df.columns:
        print(f"tempo == '?'            : {(df['tempo'] == '?').sum()}")
    if "duration_ms" in df.columns:
        print(f"duration_ms == -1.0     : {(df['duration_ms'] == -1.0).sum()}")
    if "artist_name" in df.columns:
        print(f"artist_name == 'empty_field': {(df['artist_name'] == 'empty_field').sum()}")

def find_duplicate_values(df: pd.DataFrame) -> None:
    """Identify exact duplicate rows and duplicate tracks (by artist + track name)."""
    exact_dups = df.duplicated().sum()
    print(f"=== Duplicate Values Check ===")
    print(f"Exact duplicate rows (all columns match): {exact_dups}")

    if "track_name" in df.columns and "artist_name" in df.columns:
        song_dups = df.duplicated(subset=["artist_name", "track_name"]).sum()
        print(f"Duplicate songs (same artist_name + track_name): {song_dups}")

    if exact_dups > 0:
        print("\nSample of exact duplicate rows:")
        print(df[df.duplicated(keep=False)].head(6))