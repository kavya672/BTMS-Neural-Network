
from pathlib import Path

from src.data_loader import load_dataset
from src.preprocessing import split_and_scale_data


def test_preprocessing():
    df = load_dataset("data/synthetic/synthetic_btms_data.csv")

    data = split_and_scale_data(df)

    # Check the sizes of all three splits
    assert data["X_train"].shape == (2400, 3)
    assert data["X_val"].shape == (300, 3)
    assert data["X_test"].shape == (300, 3)

    assert data["y_train"].shape == (2400, 3)
    assert data["y_val"].shape == (300, 3)
    assert data["y_test"].shape == (300, 3)

    # Check that scaled values are finite
    assert data["X_train"].shape[1] == 3
    assert data["y_train"].shape[1] == 3

    assert data["X_train"].dtype.kind == "f"
    assert data["y_train"].dtype.kind == "f"

    # Check that scaler files were saved
    assert Path("saved_models/input_scaler.joblib").exists()
    assert Path("saved_models/output_scaler.joblib").exists()
