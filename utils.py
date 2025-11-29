"""
Utility functions for data transformation and evaluation
"""
import numpy as np
import torch


def kelvin_to_mired(kelvin):
    """Convert Kelvin to Mired scale"""
    return 1000000.0 / kelvin


def mired_to_kelvin(mired):
    """Convert Mired to Kelvin"""
    return 1000000.0 / mired


def normalize_temperature(kelvin):
    """
    Normalize temperature from Kelvin to [0, 1] via Mired transformation.
    First convert to Mired, then normalize to [0, 1]
    """
    mired = kelvin_to_mired(kelvin)
    # Normalize mired from [MIRED_MIN, MIRED_MAX] to [0, 1]
    from config import MIRED_MIN, MIRED_MAX
    normalized = (mired - MIRED_MIN) / (MIRED_MAX - MIRED_MIN)
    return np.clip(normalized, 0.0, 1.0)


def denormalize_temperature(normalized):
    """
    Denormalize temperature from [0, 1] back to Kelvin.
    First denormalize to Mired, then convert to Kelvin
    """
    from config import MIRED_MIN, MIRED_MAX
    mired = normalized * (MIRED_MAX - MIRED_MIN) + MIRED_MIN
    kelvin = mired_to_kelvin(mired)
    return kelvin


def normalize_tint(tint):
    """Normalize tint from [-150, 150] to [0, 1]"""
    from config import TINT_MIN, TINT_MAX
    normalized = (tint - TINT_MIN) / (TINT_MAX - TINT_MIN)
    return np.clip(normalized, 0.0, 1.0)


def denormalize_tint(normalized):
    """Denormalize tint from [0, 1] back to [-150, 150]"""
    from config import TINT_MIN, TINT_MAX
    tint = normalized * (TINT_MAX - TINT_MIN) + TINT_MIN
    return tint


def calculate_mae(pred_kelvin, true_kelvin, pred_tint, true_tint):
    """Calculate Mean Absolute Error for Temperature and Tint"""
    temp_mae = np.mean(np.abs(pred_kelvin - true_kelvin))
    tint_mae = np.mean(np.abs(pred_tint - true_tint))
    return temp_mae, tint_mae


def calculate_score(temp_mae, tint_mae):
    """
    Calculate competition score: 1 / (1 + MAE)
    Note: The documentation mentions this formula but doesn't specify
    if it's per-image or averaged. We'll use averaged MAE.
    """
    combined_mae = (temp_mae + tint_mae) / 2.0
    return 1.0 / (1.0 + combined_mae)


def round_to_nearest_int(value):
    """Round to nearest integer as per submission requirement"""
    return int(round(value))


def clamp_temperature(kelvin):
    """Clamp temperature to valid range [2000, 50000]"""
    from config import TEMP_MIN, TEMP_MAX
    return np.clip(kelvin, TEMP_MIN, TEMP_MAX)


def clamp_tint(tint):
    """Clamp tint to valid range [-150, 150]"""
    from config import TINT_MIN, TINT_MAX
    return np.clip(tint, TINT_MIN, TINT_MAX)

