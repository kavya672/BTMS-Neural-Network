
"""
Main command-line interface for the AI Battery Thermal Management System.
"""

import argparse

from src.data_generator import save_synthetic_data
from src.data_loader import load_dataset
from src.preprocessing import split_and_scale_data
from src.training import train_model
from src.evaluation import (
    evaluate_model,
    evaluate_baseline,
    plot_training_history
)
from src.prediction import (
    load_prediction_components,
    predict_battery_conditions
)


DATA_PATH = "data/synthetic/synthetic_btms_data.csv"
MODEL_PATH = "saved_models/best_battery_model.pth"
SCALER_DIR = "saved_models"


def generate_command(args):
    """Generate and save synthetic training data."""

    save_synthetic_data()

    print("\nSynthetic dataset generated successfully.")


def train_command(args):
    """Preprocess the dataset and train the neural network."""

    print("\nLoading dataset...")
    df = load_dataset(DATA_PATH)

    print("\nPreprocessing dataset...")
    data = split_and_scale_data(df, scaler_dir=SCALER_DIR)

    print("\nStarting neural network training...")

    model, history = train_model(
        data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        model_path=MODEL_PATH
    )

    plot_training_history(history)

    print("\nTraining completed successfully.")


def evaluate_command(args):
    """Evaluate the trained neural network and baseline."""

    print("\nLoading dataset...")
    df = load_dataset(DATA_PATH)

    print("\nPreparing test data...")
    data = split_and_scale_data(df, scaler_dir=SCALER_DIR)

    print("\nLoading trained model...")
    model, input_scaler, output_scaler = load_prediction_components(
        model_path=MODEL_PATH,
        scaler_dir=SCALER_DIR
    )

    print("\nEvaluating neural network...")
    evaluate_model(model, data, output_scaler)

    print("\nEvaluating Linear Regression baseline...")
    evaluate_baseline(data, output_scaler)

    print("\nEvaluation completed successfully.")


def predict_command(args):
    """Predict battery thermal conditions from user inputs."""

    model, input_scaler, output_scaler = load_prediction_components(
        model_path=MODEL_PATH,
        scaler_dir=SCALER_DIR
    )

    result = predict_battery_conditions(
        model,
        input_scaler,
        output_scaler,
        reynolds=args.reynolds,
        inlet_temp_c=args.inlet_temp,
        np_conc_pct=args.concentration
    )

    print("\n========== BATTERY THERMAL PREDICTION ==========")

    print("\nINPUT CONDITIONS")
    print(f"Reynolds number: {args.reynolds}")
    print(f"Inlet coolant temperature: {args.inlet_temp} °C")
    print(f"Al2O3 concentration: {args.concentration}%")

    print("\nPREDICTED OUTPUTS")

    for name, value in result["predictions"].items():
        print(f"{name}: {value:.3f}")

    print("\nPREDICTION UNCERTAINTY")

    for name, value in result["uncertainty"].items():
        print(f"{name}: ±{value:.3f}")

    print(f"\nSAFETY STATUS: {result['status']}")
    print(f"Trust level: {result['trust']}")
    print(f"Extrapolation detected: {result['extrapolation']}")
    print(f"High uncertainty: {result['high_uncertainty']}")

    print("\nRECOMMENDATION")
    print(result["recommendation"])

    print("\n=================================================")


def main():
    """Configure and run command-line operations."""

    parser = argparse.ArgumentParser(
        description="AI Battery Thermal Management System"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # Generate command
    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate synthetic dataset"
    )
    generate_parser.set_defaults(func=generate_command)

    # Train command
    train_parser = subparsers.add_parser(
        "train",
        help="Train the neural network"
    )

    train_parser.add_argument(
        "--epochs",
        type=int,
        default=200
    )

    train_parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    train_parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001
    )

    train_parser.add_argument(
        "--patience",
        type=int,
        default=20
    )

    train_parser.set_defaults(func=train_command)

    # Evaluate command
    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate the trained model"
    )
    evaluate_parser.set_defaults(func=evaluate_command)

    # Predict command
    predict_parser = subparsers.add_parser(
        "predict",
        help="Predict battery thermal conditions"
    )

    predict_parser.add_argument(
        "--reynolds",
        type=float,
        required=True
    )

    predict_parser.add_argument(
        "--inlet-temp",
        type=float,
        required=True
    )

    predict_parser.add_argument(
        "--concentration",
        type=float,
        required=True
    )

    predict_parser.set_defaults(func=predict_command)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
