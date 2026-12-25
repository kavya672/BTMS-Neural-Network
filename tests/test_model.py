
import torch

from models.battery_model import BatteryThermalNet


def test_model_output_shape():
    model = BatteryThermalNet()

    # Four sample inputs, each containing three features
    sample_input = torch.randn(4, 3)

    predictions = model(sample_input)

    # Four predictions, each containing three output values
    assert predictions.shape == (4, 3)


def test_model_output_is_finite():
    model = BatteryThermalNet()
    sample_input = torch.randn(4, 3)

    predictions = model(sample_input)

    assert torch.isfinite(predictions).all()
