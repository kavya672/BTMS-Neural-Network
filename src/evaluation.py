
"""
Evaluation utilities for the battery thermal-management model.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression


OUTPUT_NAMES = [
    "max_temp_c",
    "delta_t_c",
    "pressure_drop_pa"
]


def evaluate_model(
    model,
    data: dict,
    output_scaler,
    results_dir: str = "outputs/metrics"
) -> pd.DataFrame:
    """
    Evaluate the trained neural network on the untouched test set.

    Predictions are converted back to their original units before
    calculating metrics.
    """

    import torch

    model.eval()

    # Convert test inputs into PyTorch tensors
    X_test = torch.tensor(data["X_test"], dtype=torch.float32)

    # Generate predictions without calculating gradients
    with torch.no_grad():
        predictions_scaled = model(X_test).cpu().numpy()

    # Convert predictions and actual values back to original units
    predictions = output_scaler.inverse_transform(predictions_scaled)
    actual = output_scaler.inverse_transform(data["y_test"])

    results = []

    # Calculate metrics separately for each output
    for index, name in enumerate(OUTPUT_NAMES):
        actual_values = actual[:, index]
        predicted_values = predictions[:, index]

        results.append({
            "output": name,
            "MAE": mean_absolute_error(
                actual_values, predicted_values
            ),
            "RMSE": np.sqrt(
                mean_squared_error(actual_values, predicted_values)
            ),
            "R2": r2_score(actual_values, predicted_values)
        })

    metrics_df = pd.DataFrame(results)

    # Save evaluation metrics
    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_df.to_csv(
        output_dir / "neural_network_metrics.csv",
        index=False
    )

    print("\nNeural Network Test Results:")
    print(metrics_df.to_string(index=False))

    return metrics_df


def evaluate_baseline(
    data: dict,
    output_scaler,
    results_dir: str = "outputs/metrics"
) -> pd.DataFrame:
    """
    Train a Linear Regression baseline and evaluate it on test data.
    """

    # Train baseline using training data only
    baseline = LinearRegression()
    baseline.fit(data["X_train"], data["y_train"])

    # Predict scaled outputs
    predictions_scaled = baseline.predict(data["X_test"])

    # Convert predictions and actual values to original units
    predictions = output_scaler.inverse_transform(predictions_scaled)
    actual = output_scaler.inverse_transform(data["y_test"])

    results = []

    for index, name in enumerate(OUTPUT_NAMES):
        actual_values = actual[:, index]
        predicted_values = predictions[:, index]

        results.append({
            "output": name,
            "MAE": mean_absolute_error(
                actual_values, predicted_values
            ),
            "RMSE": np.sqrt(
                mean_squared_error(actual_values, predicted_values)
            ),
            "R2": r2_score(actual_values, predicted_values)
        })

    metrics_df = pd.DataFrame(results)

    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_df.to_csv(
        output_dir / "linear_regression_metrics.csv",
        index=False
    )

    print("\nLinear Regression Baseline Results:")
    print(metrics_df.to_string(index=False))

    return metrics_df


def plot_training_history(
    history: dict,
    save_path: str = "outputs/plots/training_loss.png"
) -> None:
    """
    Plot training and validation loss across epochs.
    """

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5))

    plt.plot(
        history["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Battery Thermal Network - Training History")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Training graph saved at: {output_path}")
