"""Normalized 128-point Sylvester Hadamard transform (H128) for STQ incoherent processing."""

from __future__ import annotations

import numpy as np

HAD_DIM: int = 128
HAD_SCALE: float = 0.08838834764831845  # 1 / sqrt(128)


def _build_h128() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < HAD_DIM:
        h = np.block([[h, h], [h, -h]])
    return (h * np.float32(HAD_SCALE)).astype(np.float32)


H128: np.ndarray = _build_h128()


def hadamard128(x: np.ndarray) -> np.ndarray:
    """Apply normalized 128-point Sylvester Hadamard along the last axis (size must be 128)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape[-1] != HAD_DIM:
        raise ValueError(f"last axis must be {HAD_DIM}, got {arr.shape[-1]}")
    # Exact FWHT (mathematically identical to arr @ H128 since H128 is symmetric)
    out = arr.copy()
    step = 1
    while step < HAD_DIM:
        out = out.reshape(*arr.shape[:-1], -1, 2, step)
        a = out[..., 0, :].copy()
        b = out[..., 1, :].copy()
        out[..., 0, :] = a + b
        out[..., 1, :] = a - b
        out = out.reshape(arr.shape)
        step <<= 1
    return (out * np.float32(HAD_SCALE)).astype(np.float32)


def prepare_input(x: np.ndarray, suh: np.ndarray) -> np.ndarray:
    """Pre-transform input activations: ``f16(H128(f16(x) * f16(suh)))`` in 128-wide blocks."""
    x_f32 = np.asarray(x, dtype=np.float16).astype(np.float32)
    s_f32 = np.asarray(suh, dtype=np.float16).astype(np.float32)
    if x_f32.shape[-1] % HAD_DIM != 0:
        raise ValueError(f"input dim must be a multiple of {HAD_DIM}")
    scaled = x_f32 * s_f32
    blocks = scaled.reshape(*x_f32.shape[:-1], -1, HAD_DIM)
    rot = hadamard128(blocks).reshape(x_f32.shape)
    return rot.astype(np.float16).astype(np.float32)


def finish_output(inner: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """Post-transform inner outputs: ``f16(H128(inner) * f16(svh))`` in 128-wide blocks."""
    y_f32 = np.asarray(inner, dtype=np.float32)
    s_f32 = np.asarray(svh, dtype=np.float16).astype(np.float32)
    if y_f32.shape[-1] % HAD_DIM != 0:
        raise ValueError(f"output dim must be a multiple of {HAD_DIM}")
    blocks = y_f32.reshape(*y_f32.shape[:-1], -1, HAD_DIM)
    rot = hadamard128(blocks).reshape(y_f32.shape)
    return (rot * s_f32).astype(np.float16).astype(np.float32)
