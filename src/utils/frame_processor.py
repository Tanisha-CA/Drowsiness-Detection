# src/utils/frame_processor.py
# ─────────────────────────────────────────────────────────────
# All OpenCV drawing and frame annotation helpers.
# Keeps visual rendering completely separate from detection logic.
# ─────────────────────────────────────────────────────────────

import cv2
import numpy as np
from typing import List, Tuple, Optional

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import SHOW_LANDMARKS, SHOW_EAR_VALUE, SHOW_FACE_BOX
from src.core.drowsiness_logic import AlertLevel


# ── Colours (BGR) ─────────────────────────────────────────────
GREEN  = (0, 220, 80)
YELLOW = (0, 200, 255)
RED    = (0, 50,  255)
WHITE  = (255, 255, 255)
BLACK  = (0,   0,   0)
ORANGE = (0, 140, 255)


class FrameProcessor:
    """
    Annotates video frames with detection results.

    Usage
    -----
    >>> fp = FrameProcessor()
    >>> annotated = fp.annotate(frame, ear=0.31, alert_level=AlertLevel.NONE,
    ...                         left_eye=left, right_eye=right,
    ...                         face_box=(x,y,w,h))
    """

    def __init__(self,
                 show_landmarks: bool = SHOW_LANDMARKS,
                 show_ear:       bool = SHOW_EAR_VALUE,
                 show_face_box:  bool = SHOW_FACE_BOX):
        self.show_landmarks = show_landmarks
        self.show_ear       = show_ear
        self.show_face_box  = show_face_box

    # ── Main Annotation Entry Point ───────────────────────────

    def annotate(
        self,
        frame,
        ear:         float,
        alert_level: AlertLevel,
        left_eye:    Optional[List[Tuple[int, int]]] = None,
        right_eye:   Optional[List[Tuple[int, int]]] = None,
        face_box:    Optional[Tuple[int, int, int, int]] = None,
        frame_count: int = 0,
        total_alerts: int = 0,
    ):
        """
        Overlay all annotations on the frame.

        Parameters
        ----------
        frame       : np.ndarray — BGR image (modified in-place)
        ear         : float — current EAR value
        alert_level : AlertLevel
        left_eye    : list of 6 (x,y) tuples
        right_eye   : list of 6 (x,y) tuples
        face_box    : (x, y, w, h) bounding box
        frame_count : consecutive frames below threshold
        total_alerts: total alert events this session

        Returns
        -------
        np.ndarray — annotated frame
        """
        # 1. Face bounding box
        if self.show_face_box and face_box:
            color = self._level_color(alert_level)
            x, y, w, h = face_box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # 2. Eye landmarks
        if self.show_landmarks:
            if left_eye:
                self._draw_eye_hull(frame, left_eye, self._level_color(alert_level))
            if right_eye:
                self._draw_eye_hull(frame, right_eye, self._level_color(alert_level))

        # 3. HUD — EAR value + status
        if self.show_ear:
            self._draw_hud(frame, ear, alert_level, frame_count, total_alerts)

        # 4. Full-screen alert overlay
        if alert_level == AlertLevel.WARN:
            self._draw_alert_banner(frame, "DROWSINESS DETECTED", YELLOW)
        elif alert_level == AlertLevel.DANGER:
            self._draw_danger_overlay(frame, "DANGER — WAKE UP!")

        return frame

    # ── Drawing Helpers ───────────────────────────────────────

    def _draw_eye_hull(self, frame, eye_points, color):
        """Draw convex hull around eye landmarks."""
        pts = np.array(eye_points, dtype=np.int32)
        hull = cv2.convexHull(pts)
        cv2.drawContours(frame, [hull], -1, color, 1)
        # Draw individual landmark dots
        for (x, y) in eye_points:
            cv2.circle(frame, (x, y), 2, color, -1)

    def _draw_hud(self, frame, ear, level, frame_count, total_alerts):
        """Draw heads-up display in the top-left corner."""
        h_img, w_img = frame.shape[:2]

        # Semi-transparent HUD background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (220, 110), BLACK, -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        ear_color = self._level_color(level)
        cv2.putText(frame, f"EAR  : {ear:.3f}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, ear_color, 2)
        cv2.putText(frame, f"Frames: {frame_count}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        cv2.putText(frame, f"Alerts: {total_alerts}",
                    (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        status = level.name if level != AlertLevel.NONE else "ALERT"
        cv2.putText(frame, f"Status: {status}",
                    (10, 101), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ear_color, 1)

    def _draw_alert_banner(self, frame, text, color):
        """Draw a warning banner at the bottom of the frame."""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 60), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)[0]
        tx = (w - text_size[0]) // 2
        cv2.putText(frame, text, (tx, h - 18),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2)
        # Flashing border
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 3)

    def _draw_danger_overlay(self, frame, text):
        """Full red-tinted overlay for DANGER level."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), RED, -1)
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
        self._draw_alert_banner(frame, text, RED)
        # Red border
        cv2.rectangle(frame, (0, 0),
                      (frame.shape[1] - 1, frame.shape[0] - 1), RED, 5)

    @staticmethod
    def _level_color(level: AlertLevel) -> Tuple[int, int, int]:
        if level == AlertLevel.DANGER:
            return RED
        if level == AlertLevel.WARN:
            return YELLOW
        return GREEN

    # ── Static Utilities ──────────────────────────────────────

    @staticmethod
    def draw_no_face(frame):
        """Overlay 'No Face Detected' message."""
        cv2.putText(frame, "No face detected",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (100, 100, 255), 2)
        return frame

    @staticmethod
    def resize(frame, width: int = 640):
        """Resize frame to given width, preserving aspect ratio."""
        h, w = frame.shape[:2]
        ratio = width / w
        return cv2.resize(frame, (width, int(h * ratio)),
                          interpolation=cv2.INTER_AREA)
