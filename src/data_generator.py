
"""
Synthetic dataset generator for the Battery Thermal AI project.

IMPORTANT:
This dataset is generated using simplified physics-inspired
equations. It is NOT real CFD or experimental data.

It is intended only for learning and demonstrating ML workflows.
"""

import numpy as np
import pandas as pd

from src.config import (
    NUM_SAMPLES,
    RANDOM_SEED,
    INPUT_RANGES,
    ALL_COLUMNS,
    SYNTHETIC_DATA_DIR
)

from src.logger import get_logger


logger = get_logger(__name__)


def generate_synthetic_data(
    n_samples: int = NUM_SAMPLES,
    seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """
    Generate synthetic BTMS operating conditions and outputs.

    Args:
        n_samples: Number of observations to generate.
        seed: Random seed for reproducibility.

    Returns:
        Pandas DataFrame containing three inputs and
        three predicted-output targets.

    Raises:
        ValueError: If sample count is invalid.
    """

    if n_samples <= 0:
        raise ValueError("Number of samples must be positive.")

    logger.info(
        "Generating %d synthetic BTMS observations.", n_samples
    )

    rng = np.random.default_rng(seed)

    # --------------------------------------------------
    # STEP 1: GENERATE INPUT PARAMETERS
    # --------------------------------------------------

    reynolds = rng.uniform(
        *INPUT_RANGES["reynolds"], n_samples
    )

    inlet_temp = rng.uniform(
        *INPUT_RANGES["inlet_temp_c"], n_samples
    )

    np_conc = rng.uniform(
        *INPUT_RANGES["np_conc_pct"], n_samples
    )

    # --------------------------------------------------
    # STEP 2: CALCULATE MAXIMUM BATTERY TEMPERATURE
    # --------------------------------------------------

    noise_temp = rng.normal(0, 0.55, n_samples)

    max_temp = (
        42
        + 0.35 * (inlet_temp - 25)
        - 0.025 * (reynolds - 550)
        - 0.8 * (np_conc - 2)
        + noise_temp
    )

    # --------------------------------------------------
    # STEP 3: CALCULATE TEMPERATURE NON-UNIFORMITY
    # --------------------------------------------------

    noise_delta = rng.normal(0, 0.25, n_samples)

    delta_t = (
        4.8
        - 0.006 * (reynolds - 550)
        + 0.04 * (inlet_temp - 25)
        - 0.35 * (np_conc - 2)
        + noise_delta
    )

    # --------------------------------------------------
    # STEP 4: CALCULATE PRESSURE DROP
    # --------------------------------------------------

    noise_pressure = rng.normal(0, 40, n_samples)

    pressure_drop = (
        1800
        * (reynolds / 550) ** 1.8
        * (1 + 0.06 * np_conc)
        + noise_pressure
    )

    # Pressure drop cannot be negative.
    pressure_drop = np.maximum(pressure_drop, 0)

    # --------------------------------------------------
    # STEP 5: CREATE DATAFRAME
    # --------------------------------------------------

    data = pd.DataFrame({
        "reynolds": reynolds,
        "inlet_temp_c": inlet_temp,
        "np_conc_pct": np_conc,
        "max_temp_c": max_temp,
        "delta_t_c": delta_t,
        "pressure_drop_pa": pressure_drop
    })

    # Maintain the exact required column order.
    data = data[ALL_COLUMNS]

    logger.info(
        "Successfully generated %d observations.", len(data)
    )

    return data


def save_synthetic_data(
    data: pd.DataFrame
) -> str:
    """
    Save synthetic dataset as a CSV file.

    Args:
        data: Generated dataset.

    Returns:
        Path of the saved CSV file.
    """

    SYNTHETIC_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        SYNTHETIC_DATA_DIR / "synthetic_btms_data.csv"
    )

    data.to_csv(output_path, index=False)

    logger.info("Synthetic dataset saved to %s", output_path)

    return str(output_path)


def main() -> None:
    """Generate and save the default synthetic dataset."""

    data = generate_synthetic_data()

    output_path = save_synthetic_data(data)

    logger.info("Dataset preview:\n%s", data.head())

    logger.info("Dataset shape: %s", data.shape)

    logger.info("Dataset location: %s", output_path)


if __name__ == "__main__":
    main()
