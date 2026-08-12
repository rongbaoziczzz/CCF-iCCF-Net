# -*- coding: utf-8 -*-
"""Noise-aware spectral preprocessing shared by retraining and attribution."""
from __future__ import annotations

import numpy as np


SMOOTH_WINDOW = 31


def _cosine_transition(
    wavelength: np.ndarray,
    start: float,
    end: float,
    low: float,
    high: float,
) -> np.ndarray:
    position = np.clip((wavelength - start) / (end - start), 0.0, 1.0)
    eased = 0.5 - 0.5 * np.cos(np.pi * position)
    return low + (high - low) * eased


def spectral_reliability_weights(wavelength: np.ndarray) -> np.ndarray:
    """Return a smooth instrument/domain-informed reliability profile.

    The low- and high-wavelength sensor edges are downweighted. The
    500-600 nm local feature region and 670-730 nm red-edge transition retain
    full weight. Intermediate regions remain available to the model but are
    prevented from dominating solely through broadband amplitude.
    """
    wavelength = np.asarray(wavelength, dtype=float)
    weights = np.full_like(wavelength, 0.72, dtype=float)

    weights[wavelength <= 450.0] = 0.18
    low_transition = (wavelength > 450.0) & (wavelength < 500.0)
    weights[low_transition] = _cosine_transition(
        wavelength[low_transition], 450.0, 500.0, 0.18, 1.0
    )

    weights[(wavelength >= 500.0) & (wavelength <= 600.0)] = 1.0
    weights[(wavelength > 600.0) & (wavelength < 650.0)] = 0.78
    red_edge_transition = (wavelength >= 650.0) & (wavelength < 670.0)
    weights[red_edge_transition] = _cosine_transition(
        wavelength[red_edge_transition], 650.0, 670.0, 0.78, 1.0
    )
    weights[(wavelength >= 670.0) & (wavelength <= 730.0)] = 1.0
    red_edge_exit = (wavelength > 730.0) & (wavelength < 760.0)
    weights[red_edge_exit] = _cosine_transition(
        wavelength[red_edge_exit], 730.0, 760.0, 1.0, 0.72
    )
    weights[(wavelength >= 760.0) & (wavelength <= 900.0)] = 0.72

    high_transition = (wavelength > 900.0) & (wavelength < 950.0)
    weights[high_transition] = _cosine_transition(
        wavelength[high_transition], 900.0, 950.0, 0.72, 0.18
    )
    weights[wavelength >= 950.0] = 0.18
    return weights.astype(np.float32)


def snv(values: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=1, keepdims=True)
    std = values.std(axis=1, keepdims=True)
    std[std < 1e-12] = 1.0
    return (values - mean) / std


def triangular_smooth(values: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """Apply symmetric triangular smoothing along the wavelength axis."""
    if window % 2 != 1 or window < 3:
        raise ValueError("window must be an odd integer >= 3")
    half = window // 2
    kernel = np.concatenate(
        [np.arange(1, half + 2, dtype=float), np.arange(half, 0, -1, dtype=float)]
    )
    kernel /= kernel.sum()
    padded = np.pad(np.asarray(values, dtype=float), ((0, 0), (half, half)), mode="reflect")
    return np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), 1, padded)


def noise_aware_spectral_channels(
    raw_reflectance: np.ndarray,
    wavelength: np.ndarray,
) -> np.ndarray:
    """Create smoothed SNV, first-derivative and second-derivative channels."""
    raw_reflectance = np.asarray(raw_reflectance, dtype=float)
    wavelength = np.asarray(wavelength, dtype=float)
    smoothed = triangular_smooth(raw_reflectance)
    base = snv(smoothed)
    first = triangular_smooth(np.gradient(base, wavelength, axis=1))
    second = triangular_smooth(np.gradient(first, wavelength, axis=1))
    channels = np.stack([snv(base), snv(first), snv(second)], axis=1)
    weights = spectral_reliability_weights(wavelength)[None, None, :]
    return (channels * weights).astype(np.float32)
