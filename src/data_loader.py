
"""
Dataset loading and validation utilities.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ALL_COLUMNS,
    INPUT_COLUMNS,
    INPUT_RANGES
)

from src.logger import get_logger


logger = get_logger(__name__)


def validate_dataset(data: pd.DataFrame) -> None:
    """
    Validate dataset structure and numerical values.

    Raises:
        ValueError: If required columns are missing,
                    values are invalid or data is empty.
    """

    if data.empty:
        raise ValueError("Dataset is empty.")

    missing = set(ALL_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing columns: {sorted(missing)}"
        )

    # Check all six required columns.
    required_data = data[ALL_COLUMNS]

    if required_data.isna().any().any():
        raise ValueError("Dataset contains missing values (NaN).")

    values = required_data.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Dataset contains infinite or non-numeric values."
        )

    # Physical inputs should be within the specified
    # training domain when preparing a training dataset.
    for column in INPUT_COLUMNS:

        lower, upper = INPUT_RANGES[column]

        if not data[column].between(lower, upper).all():
            raise ValueError(
                f"Column '{column}' contains values outside "
                f"the training range [{lower}, {upper}]."
            )

    if (data["pressure_drop_pa"] < 0).any():
        raise ValueError("Pressure drop cannot be negative.")

    if (data["delta_t_c"] < 0).any():
        raise ValueError("Temperature difference cannot be negative.")

    logger.info("Dataset validation successful.")


def load_dataset(
    file_path: str | Path
) -> pd.DataFrame:
    """
    Load a CSV dataset and validate it.

    Args:
        file_path: Location of the CSV file.

    Returns:
        Validated Pandas DataFrame.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    try:
        data = pd.read_csv(path)

    except Exception as error:
        raise ValueError(
            f"Unable to read dataset: {error}"
        ) from error

    validate_dataset(data)

    logger.info(
        "Loaded dataset with %d rows and %d columns.",
        data.shape[0],
        data.shape[1]
    )

    return data
