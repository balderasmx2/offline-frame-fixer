"""Color-blind structural signatures.

An AI plate (restyle, neural render) changes color, texture and lighting, so comparing pixels against the
source does not work. What survives a restyle is structure: where the edges are and how they move.
Each frame becomes a small, blurred gradient-magnitude map, normalised to zero mean and unit length, so
the dot product of two signatures is their normalised cross-correlation (1 = same structure).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .video import probe, read_frames

SIG_W, SIG_H = 192, 108


def signature(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    # local contrast normalisation: removes grading / exposure / style tone differences
    mu = cv2.GaussianBlur(g, (0, 0), 6)
    sd = np.sqrt(cv2.GaussianBlur((g - mu) ** 2, (0, 0), 6)) + 4.0
    g = (g - mu) / sd
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 1.5)
    v = mag.ravel()
    v = v - v.mean()
    n = np.linalg.norm(v)
    return (v / n if n > 1e-6 else v).astype(np.float32)


def clip_signatures(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(signatures [N, D], small gray frames [N, H, W]) for every frame of a clip, aspect forced to 16:9 grid."""
    sigs, smalls = [], []
    for g in read_frames(path, SIG_W, SIG_H, gray=True):
        sigs.append(signature(g))
        smalls.append(g)
    if not sigs:
        raise RuntimeError(f"could not decode any frame from {path}")
    return np.stack(sigs), np.stack(smalls)


def motion(smalls: np.ndarray) -> np.ndarray:
    """Mean absolute luma change from the previous frame (0 for frame 0)."""
    d = np.abs(np.diff(smalls.astype(np.int16), axis=0)).mean(axis=(1, 2))
    return np.concatenate([[0.0], d]).astype(np.float32)
