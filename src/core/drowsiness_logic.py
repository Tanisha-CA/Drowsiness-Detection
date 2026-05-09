# src/core/drowsiness_logic.py
# ─────────────────────────────────────────────────────────────
# Stateful drowsiness detector.
# Maintains a rolling frame counter and escalates alerts
# through two severity levels.
# ─────────────────────────────────────────────────────────────

import time
from dataclasses import dataclass, field
from enum import Enum

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import (
    EAR_THRESHOLD,
    ALERT_LEVEL_1_FRAMES,
    ALERT_LEVEL_2_FRAMES,
)


class AlertLevel(Enum):
    """Drowsiness severity levels."""
    NONE   = 0   # Eyes open — all good
    WARN   = 1   # Eyes closed for ~0.67 s
    DANGER = 2   # Eyes closed for ~1.33 s — critical


@dataclass
class DrowsinessState:
    """Snapshot of the detector's current state."""
    alert_level:   AlertLevel = AlertLevel.NONE
    frame_counter: int        = 0
    total_alerts:  int        = 0
    last_ear:      float      = 0.0
    session_start: float      = field(default_factory=time.time)

    @property
    def session_duration_s(self) -> float:
        return round(time.time() - self.session_start, 1)


class DrowsinessDetector:
    """
    Feed EAR values frame-by-frame. The detector raises the
    alert level when the EAR stays below the threshold for
    enough consecutive frames, and resets when the eyes reopen.

    Usage
    -----
    >>> detector = DrowsinessDetector()
    >>> state = detector.update(ear=0.18)
    >>> if state.alert_level != AlertLevel.NONE:
    ...     print("Drowsiness detected!")
    """

    def __init__(self,
                 ear_threshold:    float = EAR_THRESHOLD,
                 level1_frames:    int   = ALERT_LEVEL_1_FRAMES,
                 level2_frames:    int   = ALERT_LEVEL_2_FRAMES):

        self.ear_threshold  = ear_threshold
        self.level1_frames  = level1_frames
        self.level2_frames  = level2_frames

        self._counter       = 0
        self._total_alerts  = 0
        self._prev_level    = AlertLevel.NONE

    # ── Public API ────────────────────────────────────────────

    def update(self, ear: float) -> DrowsinessState:
        """
        Process one frame's EAR value.

        Parameters
        ----------
        ear : float
            Current Eye Aspect Ratio (averaged across both eyes).

        Returns
        -------
        DrowsinessState
            Current state including alert level and counters.
        """
        if ear < self.ear_threshold:
            self._counter += 1
        else:
            # Eyes are open — reset counter
            self._counter = 0
            self._prev_level = AlertLevel.NONE

        # Determine current alert level
        if self._counter >= self.level2_frames:
            level = AlertLevel.DANGER
        elif self._counter >= self.level1_frames:
            level = AlertLevel.WARN
        else:
            level = AlertLevel.NONE

        # Count unique alert events (transition from NONE → something)
        if level != AlertLevel.NONE and self._prev_level == AlertLevel.NONE:
            self._total_alerts += 1

        self._prev_level = level

        return DrowsinessState(
            alert_level   = level,
            frame_counter = self._counter,
            total_alerts  = self._total_alerts,
            last_ear      = ear,
        )

    def reset(self):
        """Manually reset the counter (e.g. after a confirmed alert)."""
        self._counter    = 0
        self._prev_level = AlertLevel.NONE

    @property
    def frame_counter(self) -> int:
        return self._counter

    @property
    def total_alerts(self) -> int:
        return self._total_alerts
