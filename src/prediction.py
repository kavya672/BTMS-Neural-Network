
"""
Prediction and uncertainty estimation for battery thermal management.
"""

from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn

from models.battery_model import BatteryThermalNet
from src.safety import classify_safety, get_recommendation


# Expected input ranges from the synthetic training dataset
INPUT_RANGES = {
    "reynolds": (400, 700),
    "inlet_temp_c": (15, 35),
    "np_conc_pct": (0, 4)
}

OUTPUT_NAMES = [
    "max_temp_c",
    "delta_t_c",
    "pressure_drop_pa"
]

# Provisional uncertainty thresholds in original output units.
# These are illustrative, not validated engineering safety limits.
UNCERTAINTY_LIMITS = {
    "max_temp_c": 2.0,
    "delta_t_c": 0.75,
    "pressure_drop_pa": 200.0
}


def load_prediction_components(
    model_path: str = "saved_models/best_battery_model.pth",
    scaler_dir: str = "saved_models"
):
    """Load the trained model and saved preprocessing scalers."""

    device = torch.device("cpu")

    model = BatteryThermalNet()
    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    input_scaler = joblib.load(
        Path(scaler_dir) / "input_scaler.joblib"
    )

    output_scaler = joblib.load(
        Path(scaler_dir) / "output_scaler.joblib"
    )

    return model, input_scaler, output_scaler


def predict_battery_conditions(
    model,
    input_scaler,
    output_scaler,
    reynolds: float,
    inlet_temp_c: float,
    np_conc_pct: float,
    mc_passes: int = 50
) -> dict:
    """
    Predict battery thermal outputs and estimate uncertainty.

    Returns predictions, uncertainty, safety status and recommendations.
    """

    if mc_passes < 2:
        raise ValueError("mc_passes must be at least 2.")

    values = np.array(
        [[reynolds, inlet_temp_c, np_conc_pct]],
        dtype=np.float32
    )

    if not np.isfinite(values).all():
        raise ValueError("All input values must be finite.")

    # Detect inputs outside the training ranges
    extrapolation = any(
        values[0, index] < lower
        or values[0, index] > upper
        for index, (lower, upper) in enumerate(INPUT_RANGES.values())
    )

    # Scale inputs using the saved training scaler
    scaled_values = input_scaler.transform(values)

    input_tensor = torch.tensor(
        scaled_values,
        dtype=torch.float32
    )

    # Keep the full model in evaluation mode, but activate dropout.
    model.eval()

    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()

    predictions = []

    with torch.no_grad():
        for _ in range(mc_passes):
            prediction = model(input_tensor).cpu().numpy()
            predictions.append(prediction[0])

    # Restore evaluation mode after MC Dropout
    model.eval()

    predictions = np.array(predictions)

    # Convert all predictions to original units
    predictions_original = output_scaler.inverse_transform(predictions)

    mean_prediction = predictions_original.mean(axis=0)
    uncertainty = predictions_original.std(axis=0, ddof=1)

    results = {
        name: float(mean_prediction[index])
        for index, name in enumerate(OUTPUT_NAMES)
    }

    uncertainty_results = {
        name: float(uncertainty[index])
        for index, name in enumerate(OUTPUT_NAMES)
    }

    # Classify using the mean predicted temperature values
    status = classify_safety(
        results["max_temp_c"],
        results["delta_t_c"]
    )

    # Check whether prediction uncertainty exceeds provisional limits
    high_uncertainty = any(
        uncertainty_results[name] > UNCERTAINTY_LIMITS[name]
        for name in OUTPUT_NAMES
    )

    # Conservatively raise the status by one level if uncertainty is high
    if high_uncertainty:
        if status == "SAFE":
            status = "WARNING"
        elif status == "WARNING":
            status = "CRITICAL"

    recommendation = get_recommendation(status)

    if extrapolation:
        recommendation += (
            " Input is outside the training range: prediction has "
            "low trust and should not be relied upon for control."
        )

    if high_uncertainty:
        recommendation += (
            " Prediction uncertainty is high; obtain engineering review."
        )

    return {
        "predictions": results,
        "uncertainty": uncertainty_results,
        "status": status,
        "recommendation": recommendation,
        "extrapolation": extrapolation,
        "high_uncertainty": high_uncertainty,
        "trust": "LOW" if extrapolation or high_uncertainty else "MODEL-BASED"
    }
