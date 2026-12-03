"""Training-set mean used for the annual rooftop non-direct coefficient."""

import numpy as np

ROOF_NONDIRECT_TARGET = "nondirect_equivalent_coefficient_annual_roof"


def training_roof_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("No finite rooftop non-direct training targets are available.")
    mean = float(values.mean())
    if not 0.0 <= mean <= 1.5:
        raise ValueError("Rooftop non-direct training mean is outside [0, 1.5].")
    return mean


def predict_roof_mean(model_pack, row_count):
    if "roof_nondir_mean" not in model_pack:
        raise ValueError(
            "Model pack has no roof_nondir_mean. Rebuild it from the training "
            "CSV files with train_shade.py; an RF prediction is not a substitute."
        )
    mean = float(model_pack["roof_nondir_mean"])
    if not np.isfinite(mean) or not 0.0 <= mean <= 1.5:
        raise ValueError("Model pack roof_nondir_mean must be finite and in [0, 1.5].")
    return np.full(row_count, mean, dtype=float)
