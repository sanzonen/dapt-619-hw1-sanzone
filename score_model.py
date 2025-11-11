"""
Scoring script for Linear Regression model on Geyser dataset.
Reads the dataset, applies the trained model, and exports predictions.
"""

import os
import joblib
import pandas as pd


def main():
    # Define paths
    model_path = "./models/linear_regression_pipeline.joblib"
    data_path = "./data/raw/geyser.tsv"
    output_dir = "./data/scored/"
    output_path = os.path.join(output_dir, "scored_dataset.csv")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Load the trained model
    print("Loading trained model...")
    pipeline = joblib.load(model_path)
    
    # Load the dataset
    print("Loading Geyser dataset...")
    df = pd.read_csv(data_path, sep='\t')  # Use tab separator for .tsv file
    
    # Print column names for debugging
    print(f"Dataset columns: {df.columns.tolist()}")
    
    # Make predictions
    print("Generating predictions...")
    predictions = pipeline.predict(df[["eruptions"]])
    
    # Add predictions to the dataset
    df["predicted_waiting"] = predictions
    
    # Export scored dataset
    print(f"Exporting scored dataset to {output_path}...")
    df.to_csv(output_path, index=False)
    
    print("Scoring complete!")
    print(f"Scored dataset saved with {len(df)} rows and {len(df.columns)} columns.")


if __name__ == "__main__":
    main()