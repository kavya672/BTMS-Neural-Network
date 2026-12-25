
from pathlib import Path

from src.data_loader import load_dataset
from src.preprocessing import split_and_scale_data
from src.training import train_model
from src.evaluation import (
    evaluate_model,
    evaluate_baseline,
    plot_training_history
)


def test_evaluation_pipeline(tmp_path):
    df = load_dataset("data/synthetic/synthetic_btms_data.csv")

    data = split_and_scale_data(
        df,
        scaler_dir=str(tmp_path / "scalers")
    )

    model, history = train_model(
        data,
        epochs=2,
        batch_size=64,
        patience=2,
        model_path=str(tmp_path / "model.pth")
    )

    # Evaluate neural network
    nn_metrics = evaluate_model(
        model,
        data,
        data["output_scaler"],
        results_dir=str(tmp_path / "metrics")
    )

    assert len(nn_metrics) == 3
    assert all(column in nn_metrics.columns
               for column in ["MAE", "RMSE", "R2"])

    # Evaluate Linear Regression baseline
    baseline_metrics = evaluate_baseline(
        data,
        data["output_scaler"],
        results_dir=str(tmp_path / "metrics")
    )

    assert len(baseline_metrics) == 3

    # Generate training loss graph
    graph_path = tmp_path / "plots" / "training_loss.png"

    plot_training_history(
        history,
        save_path=str(graph_path)
    )

    assert graph_path.exists()
