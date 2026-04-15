# main.py

import os
import pandas as pd

from src.preprocessing import load_data, preprocess_data
from src.feature_engineering import create_features
from src.model import train_isolation_forest, save_model
from src.utils import convert_anomaly_labels


def main():
    print("🚀 Starting Flight Anomaly Detection Pipeline...")

    # Ensure folders exist
    os.makedirs("models", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    # Step 1: Load data
    data_path = "data/raw/flight_data.csv"
    df = load_data(data_path)

    # Step 2: Feature Engineering
    df = create_features(df)

    # Step 3: Preprocessing
    scaled_data, scaler, df_clean = preprocess_data(df)

    # Step 4: Train model
    model = train_isolation_forest(scaled_data)

    # Step 5: Predict anomalies
    predictions = model.predict(scaled_data)
    df_clean['anomaly'] = convert_anomaly_labels(predictions)

    # Step 6: Save model
    model_path = "models/isolation_forest.pkl"
    save_model(model, model_path)

    # Step 7: Save processed data
    output_path = "data/processed/output.csv"
    df_clean.to_csv(output_path, index=False)

    print("✅ Pipeline completed successfully!")
    print(f"📁 Model saved at: {model_path}")
    print(f"📊 Output saved at: {output_path}")

    # Show few rows
    print("\n🔍 Sample Output:")
    print(df_clean.head())


if __name__ == "__main__":
    main()