
from src.data_loader import load_dataset
from src.preprocessing import split_and_scale_data
from src.training import train_model

from src.prediction import (
    load_prediction_components,
    predict_battery_conditions
)


def test_prediction_pipeline(tmp_path):
    # Prepare the dataset and scalers
    df = load_dataset("data/synthetic/synthetic_btms_data.csv")

    scaler_dir = tmp_path / "scalers"

    data = split_and_scale_data(
        df,
        scaler_dir=str(scaler_dir)
    )

    # Train a small model for testing
    model_path = tmp_path / "model.pth"

    train_model(
        data,
        epochs=2,
        batch_size=64,
        patience=2,
        model_path=str(model_path)
    )

    # Load saved prediction components
    model, input_scaler, output_scaler = (
        load_prediction_components(
            model_path=str(model_path),
            scaler_dir=str(scaler_dir)
        )
    )

    # Test prediction using valid inputs
    result = predict_battery_conditions(
        model,
        input_scaler,
        output_scaler,
        reynolds=550,
        inlet_temp_c=25,
        np_conc_pct=2,
        mc_passes=5
    )

    # Check that all three outputs are returned
    assert len(result["predictions"]) == 3
    assert len(result["uncertainty"]) == 3

    assert result["status"] in [
        "SAFE", "WARNING", "CRITICAL"
    ]

    assert result["extrapolation"] is False

    # Test extrapolation detection
    outside_result = predict_battery_conditions(
        model,
        input_scaler,
        output_scaler,
        reynolds=750,
        inlet_temp_c=25,
        np_conc_pct=2,
        mc_passes=5
    )

    assert outside_result["extrapolation"] is True
    assert outside_result["trust"] == "LOW"
