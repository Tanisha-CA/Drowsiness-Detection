# tests/test_ear.py
# ─────────────────────────────────────────────────────────────
# Unit tests for the EAR calculator module.
# Run with: python -m pytest tests/ -v
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.core.ear_calculator import eye_aspect_ratio, average_ear, ear_to_percentage


# ── EAR formula tests ─────────────────────────────────────────

class TestEyeAspectRatio:
    def test_open_eye_returns_reasonable_ear(self):
        """A fully open eye should return EAR ≈ 0.25–0.40."""
        # Simulated open eye: wide horizontal, reasonable vertical
        open_eye = [
            (0,  10),   # p1 - outer corner
            (10, 0),    # p2 - upper outer
            (20, 0),    # p3 - upper inner
            (30, 10),   # p4 - inner corner
            (20, 20),   # p5 - lower inner
            (10, 20),   # p6 - lower outer
        ]
        ear = eye_aspect_ratio(open_eye)
        assert 0.25 <= ear <= 0.45, f"Expected 0.25–0.45, got {ear}"

    def test_closed_eye_returns_low_ear(self):
        """A nearly closed eye should return EAR close to 0."""
        closed_eye = [
            (0,  10),
            (10, 10),   # no vertical separation
            (20, 10),
            (30, 10),
            (20, 11),   # nearly same y as upper
            (10, 11),
        ]
        ear = eye_aspect_ratio(closed_eye)
        assert ear < 0.10, f"Expected < 0.10 for closed eye, got {ear}"

    def test_zero_horizontal_distance_returns_zero(self):
        """Guard: if horizontal span is 0, return 0.0 (no division by zero)."""
        degenerate_eye = [(5, 5)] * 6  # all points at same location
        ear = eye_aspect_ratio(degenerate_eye)
        assert ear == 0.0

    def test_ear_returns_float(self):
        eye = [(0,0),(10,5),(20,5),(30,0),(20,5),(10,5)]
        assert isinstance(eye_aspect_ratio(eye), float)

    def test_ear_rounded_to_4_places(self):
        eye = [(0,0),(10,3),(20,3),(30,0),(20,3),(10,3)]
        ear = eye_aspect_ratio(eye)
        assert ear == round(ear, 4)


class TestAverageEar:
    def test_average_of_two_eyes(self):
        left  = [(0,10),(10,0),(20,0),(30,10),(20,20),(10,20)]
        right = [(40,10),(50,0),(60,0),(70,10),(60,20),(50,20)]
        avg = average_ear(left, right)
        assert isinstance(avg, float)
        assert avg == pytest.approx(eye_aspect_ratio(left), abs=0.05)

    def test_identical_eyes_return_same_as_single(self):
        eye = [(0,10),(10,0),(20,0),(30,10),(20,20),(10,20)]
        assert average_ear(eye, eye) == eye_aspect_ratio(eye)


class TestEarToPercentage:
    def test_zero_ear_is_zero_percent(self):
        assert ear_to_percentage(0.0) == 0

    def test_max_ear_is_100_percent(self):
        assert ear_to_percentage(0.40) == 100

    def test_clamps_below_zero(self):
        assert ear_to_percentage(-0.1) == 0

    def test_clamps_above_max(self):
        assert ear_to_percentage(0.99) == 100

    def test_midpoint(self):
        pct = ear_to_percentage(0.20)
        assert 45 <= pct <= 55
