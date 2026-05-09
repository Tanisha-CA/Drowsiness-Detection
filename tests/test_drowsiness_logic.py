# tests/test_drowsiness_logic.py
# ─────────────────────────────────────────────────────────────
# Unit tests for DrowsinessDetector.
# Run with: python -m pytest tests/ -v
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.core.drowsiness_logic import DrowsinessDetector, AlertLevel


THRESH = 0.25
L1     = 5    # use small values for fast tests
L2     = 10


class TestDrowsinessDetector:

    def _detector(self):
        return DrowsinessDetector(ear_threshold=THRESH,
                                  level1_frames=L1,
                                  level2_frames=L2)

    def test_no_alert_when_eyes_open(self):
        det = self._detector()
        for _ in range(20):
            state = det.update(0.35)
        assert state.alert_level == AlertLevel.NONE

    def test_warn_after_level1_frames(self):
        det = self._detector()
        for i in range(L1):
            state = det.update(0.20)
        assert state.alert_level == AlertLevel.WARN

    def test_danger_after_level2_frames(self):
        det = self._detector()
        for _ in range(L2):
            state = det.update(0.15)
        assert state.alert_level == AlertLevel.DANGER

    def test_counter_resets_when_eyes_open(self):
        det = self._detector()
        for _ in range(L1 - 1):
            det.update(0.20)
        det.update(0.35)  # open eye resets
        state = det.update(0.20)
        assert state.frame_counter == 1  # back to 1

    def test_alert_count_increments_on_new_event(self):
        det = self._detector()
        for _ in range(L1):
            det.update(0.20)
        assert det.total_alerts == 1

    def test_alert_count_only_increments_once_per_event(self):
        det = self._detector()
        for _ in range(L2):
            det.update(0.10)
        assert det.total_alerts == 1  # still one event, even at DANGER

    def test_two_separate_events(self):
        det = self._detector()
        # First event
        for _ in range(L1):
            det.update(0.10)
        # Reset by opening eyes
        for _ in range(5):
            det.update(0.35)
        # Second event
        for _ in range(L1):
            det.update(0.10)
        assert det.total_alerts == 2

    def test_manual_reset_clears_counter(self):
        det = self._detector()
        for _ in range(L1):
            det.update(0.10)
        det.reset()
        state = det.update(0.10)
        assert state.frame_counter == 1

    def test_ear_exactly_at_threshold_not_counted(self):
        """EAR == threshold should not increment counter (requires < not <=)."""
        det = self._detector()
        for _ in range(L1 + 5):
            state = det.update(THRESH)  # exactly at threshold
        assert state.alert_level == AlertLevel.NONE

    def test_ear_just_below_threshold_is_counted(self):
        det = self._detector()
        for _ in range(L1):
            state = det.update(THRESH - 0.001)
        assert state.alert_level == AlertLevel.WARN
