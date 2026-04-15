# src/preprocessing.py

import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_data(path: str) -> pd.DataFrame:
    """
    Load dataset from given path
    """
    try:
        df = pd.read_csv(path)
        print("✅ Data loaded successfully")
        return df
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        raise


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values (simple strategy)
    """
    # Fill numeric columns with mean
    df = df.fillna(df.mean(numeric_only=True))
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows
    """
    initial_shape = df.shape
    df = df.drop_duplicates()
    print(f"🔹 Removed {initial_shape[0] - df.shape[0]} duplicate rows")
    return df


def preprocess_data(df: pd.DataFrame):
    """
    Full preprocessing pipeline:
    - Handle missing values
    - Remove duplicates
    - Scale features
    """
    # Step 1: Clean data
    df = handle_missing_values(df)
    df = remove_duplicates(df)

    # Step 2: Select numeric columns
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    df_numeric = df[numeric_cols]

    # Step 3: Scale
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df_numeric)

    print("✅ Preprocessing completed")

    return scaled_data, scaler, df