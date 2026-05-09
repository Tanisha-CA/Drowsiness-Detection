# src/main.py
# ─────────────────────────────────────────────────────────────
# Drowsiness Detection System — Main Entry Point (CLI Mode)
#
# Runs the full detection pipeline:
#   Camera → Face Detection → Landmark Extraction →
#   EAR Calculation → Drowsiness Logic → Alert System
#
# Press 'q' to quit, 'r' to reset the alert counter.
# ─────────────────────────────────────────────────────────────

import os
import sys
import logging
import time

import cv2

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import setup_logging
from src.detection.face_detector import FaceDetector
from src.detection.landmark_extractor import LandmarkExtractor
from src.core.ear_calculator import average_ear
from src.core.drowsiness_logic import DrowsinessDetector, AlertLevel
from src.core.alert_system import AlertSystem
from src.utils.frame_processor import FrameProcessor
from config.settings import (
    WEBCAM_INDEX,
    FRAME_WIDTH,
    SHOW_LANDMARKS,
)


def run_detection():
    """
    Main detection loop.
    Opens the webcam, processes each frame, and triggers
    alerts when drowsiness is detected.
    """
    log = setup_logging()
    log.info("=" * 55)
    log.info("  Drowsiness Detection System — Starting Up")
    log.info("=" * 55)

    # ── Initialise Components ─────────────────────────────────
    log.info("Loading face detector…")
    face_detector = FaceDetector()

    log.info("Loading landmark predictor…")
    try:
        landmark_extractor = LandmarkExtractor()
    except FileNotFoundError as e:
        log.error(str(e))
        sys.exit(1)

    drowsiness_detector = DrowsinessDetector()
    alert_system        = AlertSystem()
    frame_processor     = FrameProcessor()

    # ── Open Camera ───────────────────────────────────────────
    log.info(f"Opening webcam (index={WEBCAM_INDEX})…")
    cap = cv2.VideoCapture(WEBCAM_INDEX)

    if not cap.isOpened():
        log.error(f"Cannot open webcam at index {WEBCAM_INDEX}. "
                  "Check camera connection or change WEBCAM_INDEX in settings.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(FRAME_WIDTH * 0.5625))  # 16:9

    log.info("Camera ready. Press 'q' to quit, 'r' to reset counter.")

    fps_start   = time.time()
    fps_counter = 0
    fps_display = 0.0

    # ── Main Loop ─────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            log.warning("Failed to read frame — retrying…")
            continue

        # Resize for consistent speed
        frame = frame_processor.resize(frame, FRAME_WIDTH)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── Face Detection ────────────────────────────────────
        try:
            dlib_rects = face_detector.detect_dlib_rects(gray)
        except RuntimeError:
            dlib_rects = []

        face_boxes = face_detector.detect(gray)

        if len(dlib_rects) == 0:
            frame = frame_processor.draw_no_face(frame)
            drowsiness_detector.reset()
        else:
            # Process the first (largest) face
            rect      = dlib_rects[0]
            face_box  = face_boxes[0] if face_boxes else None

            # ── Landmark Extraction ───────────────────────────
            left_eye, right_eye = landmark_extractor.get_eye_landmarks(gray, rect)

            # ── EAR Calculation ───────────────────────────────
            ear = average_ear(left_eye, right_eye)

            # ── Drowsiness Logic ──────────────────────────────
            state = drowsiness_detector.update(ear)

            # ── Alert ─────────────────────────────────────────
            if state.alert_level != AlertLevel.NONE:
                alert_system.trigger(state.alert_level, ear)

            # ── Annotate Frame ────────────────────────────────
            frame = frame_processor.annotate(
                frame,
                ear          = ear,
                alert_level  = state.alert_level,
                left_eye     = left_eye,
                right_eye    = right_eye,
                face_box     = face_box,
                frame_count  = state.frame_counter,
                total_alerts = state.total_alerts,
            )

        # ── FPS Counter ───────────────────────────────────────
        fps_counter += 1
        if time.time() - fps_start >= 1.0:
            fps_display = fps_counter
            fps_counter = 0
            fps_start   = time.time()

        cv2.putText(frame, f"FPS: {fps_display}",
                    (frame.shape[1] - 90, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        # ── Display ───────────────────────────────────────────
        cv2.imshow("Drowsiness Detector — press Q to quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            log.info("Quit key pressed.")
            break
        elif key == ord("r"):
            drowsiness_detector.reset()
            alert_system.stop_alarm()
            log.info("Alert counter reset.")

    # ── Cleanup ───────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    log.info(f"Session ended. Total alerts: {drowsiness_detector.total_alerts}")


if __name__ == "__main__":
    run_detection()
