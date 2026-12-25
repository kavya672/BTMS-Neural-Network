
"""
PyTorch neural network for battery thermal management.
"""

import torch
import torch.nn as nn


class BatteryThermalNet(nn.Module):
    """
    Predicts maximum battery temperature, temperature difference,
    and pressure drop from three cooling-system inputs.
    """

    def __init__(self, dropout_rate: float = 0.10):
        super().__init__()

        self.network = nn.Sequential(
            # Input layer: 3 features -> 32 neurons
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),

            # Hidden layer: 32 neurons -> 32 neurons
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),

            # Output layer: 32 neurons -> 3 predictions
            nn.Linear(32, 3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Pass input data through the neural network.
        """
        return self.network(x)
