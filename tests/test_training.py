
from pathlib import Path

from src.data_loader import load_dataset
from src.preprocessing import split_and_scale_data
from src.training import train_model


def test_training_pipeline(tmp_path):
    # Load and preprocess the dataset
    df = load_dataset("data/synthetic/synthetic_btms_data.csv")
    data = split_and_scale_data(
        df,
        scaler_dir=str(tmp_path / "scalers")
    )

    # Train briefly to test the pipeline
    model_path = tmp_path / "test_model.pth"

    model, history = train_model(
        data,
        epochs=2,
        batch_size=64,
        patience=2,
        model_path=str(model_path)
    )

    # Check that training produced loss values
    assert len(history["train_loss"]) == 2
    assert len(history["val_loss"]) == 2

    # Check that losses are finite
    assert all(
        value >= 0 and value < float("inf")
        for value in history["train_loss"]
    )

    assert all(
        value >= 0 and value < float("inf")
        for value in history["val_loss"]
    )

    # Check that the model was saved
    assert model_path.exists()

    # Check that the model can generate three outputs
    import torch

    sample = torch.randn(1, 3)
    model.eval()

    with torch.no_grad():
        prediction = model(sample)

    assert prediction.shape == (1, 3)
