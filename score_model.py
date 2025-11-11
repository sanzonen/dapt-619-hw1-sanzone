"""
Scoring script for Linear Regression model on Geyser dataset.
Reads the dataset, applies the trained model, and exports predictions.
"""

import os
import joblib
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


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
    
    # Create plot of actual vs. predicted waiting times
    print("Creating plot...")
    plots_dir = "./plots"
    os.makedirs(plots_dir, exist_ok=True)
    
    # Set style for better-looking plots
    sns.set_style("whitegrid")
    
    # Create scatter plot
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=df["waiting"], y=df["predicted_waiting"], alpha=0.6)
    
    # Add perfect prediction line (diagonal)
    min_val = min(df["waiting"].min(), df["predicted_waiting"].min())
    max_val = max(df["waiting"].max(), df["predicted_waiting"].max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction', linewidth=2)
    
    # Labels and title
    plt.xlabel("Actual Waiting Time (minutes)", fontsize=12)
    plt.ylabel("Predicted Waiting Time (minutes)", fontsize=12)
    plt.title("Actual vs. Predicted Waiting Times", fontsize=14, fontweight='bold')
    plt.legend()
    plt.tight_layout()
    
    # Save the plot
    plot_path = os.path.join(plots_dir, "geyser_predictions.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()