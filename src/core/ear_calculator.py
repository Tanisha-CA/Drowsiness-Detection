# src/core/ear_calculator.py
# ─────────────────────────────────────────────────────────────
# Eye Aspect Ratio (EAR) calculation.
#
# The EAR formula was proposed by Soukupová & Čech (2016):
#   EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2 × ‖p1−p4‖)
#
#   p1 ──────────────── p4   (horizontal — eye width)
#        p2        p3
#        p6        p5        (vertical — eyelid openness)
#
# An open eye has EAR ≈ 0.25–0.40.
# A closed eye drops to ≈ 0.0–0.15.
# ─────────────────────────────────────────────────────────────

from scipy.spatial import distance as dist
import numpy as np
from typing import List, Tuple


def eye_aspect_ratio(eye: List[Tuple[int, int]]) -> float:
    """
    Compute the Eye Aspect Ratio for a single eye.

    Parameters
    ----------
    eye : list of 6 (x, y) tuples
        Landmark points for one eye in order:
        [outer corner, upper-outer, upper-inner,
         inner corner, lower-inner, lower-outer]

    Returns
    -------
    float
        EAR value rounded to 4 decimal places.
    """
    # Vertical distances (eyelid separation)
    A = dist.euclidean(eye[1], eye[5])   # upper-outer ↔ lower-outer
    B = dist.euclidean(eye[2], eye[4])   # upper-inner ↔ lower-inner

    # Horizontal distance (eye width)
    C = dist.euclidean(eye[0], eye[3])   # outer corner ↔ inner corner

    # Guard against division by zero (shouldn't happen with valid landmarks)
    if C == 0:
        return 0.0

    ear = (A + B) / (2.0 * C)
    return round(float(ear), 4)


def average_ear(left_eye: List[Tuple[int, int]],
                right_eye: List[Tuple[int, int]]) -> float:
    """
    Average EAR across both eyes.

    Averaging improves robustness: if one eye is partially
    occluded or slightly off-axis, the other eye compensates.

    Parameters
    ----------
    left_eye  : list of 6 (x, y) tuples — left eye landmarks
    right_eye : list of 6 (x, y) tuples — right eye landmarks

    Returns
    -------
    float
        Mean EAR of both eyes, rounded to 4 decimal places.
    """
    left_ear  = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)
    return round((left_ear + right_ear) / 2.0, 4)


def ear_to_percentage(ear: float,
                      min_ear: float = 0.0,
                      max_ear: float = 0.40) -> int:
    """
    Convert an EAR value to a 0–100 eye-openness percentage.
    Useful for dashboard displays.
    """
    pct = ((ear - min_ear) / (max_ear - min_ear)) * 100
    return max(0, min(100, int(pct)))
