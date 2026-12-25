
"""
Preprocessing utilities for the battery thermal-management project.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import INPUT_COLUMNS, OUTPUT_COLUMNS, RANDOM_SEED


def split_and_scale_data(
    df: pd.DataFrame,
    scaler_dir: str = "saved_models"
) -> dict:
    """
    Split the dataset and scale input and output features.

    The scalers are fitted only on the training data to prevent
    data leakage.
    """

    # Separate input features and target outputs
    X = df[INPUT_COLUMNS].to_numpy(dtype=np.float32)
    y = df[OUTPUT_COLUMNS].to_numpy(dtype=np.float32)

    # First split: 90% remaining data and 10% test data
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.10,
        random_state=RANDOM_SEED
    )

    # Second split: 80% training and 10% validation overall
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=1 / 9,
        random_state=RANDOM_SEED
    )

    # Create separate scalers for inputs and outputs
    input_scaler = StandardScaler()
    output_scaler = StandardScaler()

    # Fit scalers using training data only
    X_train_scaled = input_scaler.fit_transform(X_train)
    y_train_scaled = output_scaler.fit_transform(y_train)

    # Use the same fitted scalers for validation and test data
    X_val_scaled = input_scaler.transform(X_val)
    X_test_scaled = input_scaler.transform(X_test)

    y_val_scaled = output_scaler.transform(y_val)
    y_test_scaled = output_scaler.transform(y_test)

    # Save scalers for future predictions
    save_dir = Path(scaler_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(input_scaler, save_dir / "input_scaler.joblib")
    joblib.dump(output_scaler, save_dir / "output_scaler.joblib")

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train_scaled,
        "y_val": y_val_scaled,
        "y_test": y_test_scaled,
        "input_scaler": input_scaler,
        "output_scaler": output_scaler
    }
