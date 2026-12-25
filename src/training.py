
"""
Training pipeline for the battery thermal-management neural network.
"""

from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.battery_model import BatteryThermalNet


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(
    data: dict,
    epochs: int = 200,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    patience: int = 20,
    model_path: str = "saved_models/best_battery_model.pth",
    seed: int = 42
) -> tuple:
    """
    Train the neural network using training and validation data.

    Returns:
        Trained model and a dictionary containing loss history.
    """

    set_seed(seed)

    # CPU is the default device for this project
    device = torch.device("cpu")

    # Convert NumPy arrays into PyTorch tensors
    X_train = torch.tensor(data["X_train"], dtype=torch.float32)
    y_train = torch.tensor(data["y_train"], dtype=torch.float32)

    X_val = torch.tensor(data["X_val"], dtype=torch.float32)
    y_val = torch.tensor(data["y_val"], dtype=torch.float32)

    # Create batches for training
    train_dataset = TensorDataset(X_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    # Initialize model, loss function and optimizer
    model = BatteryThermalNet().to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    # Reduce learning rate when validation loss stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5
    )

    history = {
        "train_loss": [],
        "val_loss": []
    }

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    save_path = Path(model_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):

        # ---------------- TRAINING ----------------
        model.train()
        total_train_loss = 0.0

        for inputs, targets in train_loader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            # Clear gradients from the previous batch
            optimizer.zero_grad()

            # Forward propagation
            predictions = model(inputs)

            # Calculate prediction error
            loss = criterion(predictions, targets)

            # Backpropagation: calculate gradients
            loss.backward()

            # Adam updates the model weights
            optimizer.step()

            total_train_loss += loss.item() * inputs.size(0)

        average_train_loss = total_train_loss / len(train_dataset)

        # ---------------- VALIDATION ----------------
        model.eval()

        with torch.no_grad():
            val_predictions = model(X_val.to(device))
            val_loss = criterion(
                val_predictions,
                y_val.to(device)
            ).item()

        history["train_loss"].append(average_train_loss)
        history["val_loss"].append(val_loss)

        # Update learning rate using validation loss
        scheduler.step(val_loss)

        # Save the best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val_loss,
                    "epoch": epoch + 1
                },
                save_path
            )

        else:
            epochs_without_improvement += 1

        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            current_lr = optimizer.param_groups[0]["lr"]

            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Train Loss: {average_train_loss:.6f} "
                f"Val Loss: {val_loss:.6f} "
                f"LR: {current_lr:.6f}"
            )

        # Stop if validation loss does not improve
        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    # Restore the best model saved during training
    checkpoint = torch.load(
        save_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print(f"\nBest validation loss: {best_val_loss:.6f}")
    print(f"Best model saved at: {save_path}")

    return model, history
