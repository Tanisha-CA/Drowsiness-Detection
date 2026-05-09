# backend/app.py
# ─────────────────────────────────────────────────────────────
# Flask Web Dashboard for the Drowsiness Detection System.
#
# Endpoints:
#   GET  /               → Dashboard HTML page
#   GET  /video_feed     → MJPEG video stream
#   GET  /api/status     → JSON: current EAR + alert level
#   GET  /api/logs       → JSON: last 50 events from CSV
#   POST /api/reset      → Reset drowsiness counter
#   GET  /api/stats      → JSON: session statistics
# ─────────────────────────────────────────────────────────────

import os
import sys
import csv
import json
import threading
import time
import logging
from datetime import datetime

import cv2
from flask import Flask, Response, render_template, jsonify, request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import setup_logging
from src.detection.face_detector import FaceDetector
from src.detection.landmark_extractor import LandmarkExtractor
from src.core.ear_calculator import average_ear
from src.core.drowsiness_logic import DrowsinessDetector, AlertLevel
from src.core.alert_system import AlertSystem
from src.utils.frame_processor import FrameProcessor
from config.settings import (
    WEBCAM_INDEX, FRAME_WIDTH, FLASK_HOST, FLASK_PORT,
    FLASK_DEBUG, LOG_FILE_PATH,
)

# ── Setup ─────────────────────────────────────────────────────
setup_logging()
log = logging.getLogger("FlaskApp")

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), '..', 'frontend', 'templates'),
    static_folder=os.path.join(os.path.dirname(__file__), '..', 'frontend', 'static'),
)

# ── Shared State (thread-safe via lock) ───────────────────────
class AppState:
    def __init__(self):
        self.lock          = threading.Lock()
        self.ear           = 0.0
        self.alert_level   = AlertLevel.NONE
        self.frame_counter = 0
        self.total_alerts  = 0
        self.face_detected = False
        self.session_start = datetime.now().isoformat()

state = AppState()

# ── Detection Pipeline ────────────────────────────────────────
face_detector   = FaceDetector()
try:
    landmark_extractor = LandmarkExtractor()
except FileNotFoundError as e:
    log.error(str(e))
    landmark_extractor = None

drowsiness_detector = DrowsinessDetector()
alert_system        = AlertSystem()
frame_processor     = FrameProcessor()

cap = cv2.VideoCapture(WEBCAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)

_latest_frame = None
_frame_lock   = threading.Lock()


def detection_thread():
    """Background thread: captures frames, runs detection, updates state."""
    global _latest_frame
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.03)
            continue

        frame = frame_processor.resize(frame, FRAME_WIDTH)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        try:
            dlib_rects = face_detector.detect_dlib_rects(gray)
        except Exception:
            dlib_rects = []

        face_boxes = face_detector.detect(gray)

        if len(dlib_rects) == 0:
            frame = frame_processor.draw_no_face(frame)
            drowsiness_detector.reset()
            with state.lock:
                state.face_detected = False
        elif landmark_extractor:
            rect     = dlib_rects[0]
            face_box = face_boxes[0] if face_boxes else None
            left_eye, right_eye = landmark_extractor.get_eye_landmarks(gray, rect)
            ear   = average_ear(left_eye, right_eye)
            st    = drowsiness_detector.update(ear)

            if st.alert_level != AlertLevel.NONE:
                alert_system.trigger(st.alert_level, ear)

            frame = frame_processor.annotate(
                frame,
                ear          = ear,
                alert_level  = st.alert_level,
                left_eye     = left_eye,
                right_eye    = right_eye,
                face_box     = face_box,
                frame_count  = st.frame_counter,
                total_alerts = st.total_alerts,
            )

            with state.lock:
                state.ear           = ear
                state.alert_level   = st.alert_level
                state.frame_counter = st.frame_counter
                state.total_alerts  = st.total_alerts
                state.face_detected = True

        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with _frame_lock:
            _latest_frame = jpeg.tobytes()


# Start detection thread as daemon
t = threading.Thread(target=detection_thread, daemon=True)
t.start()


def generate_frames():
    """MJPEG frame generator for /video_feed."""
    while True:
        with _frame_lock:
            frame = _latest_frame
        if frame:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame +
                b"\r\n"
            )
        time.sleep(0.03)  # ~30 FPS


# ── Routes ────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/status")
def api_status():
    with state.lock:
        return jsonify({
            "ear":           round(state.ear, 4),
            "alert_level":   state.alert_level.name,
            "frame_counter": state.frame_counter,
            "total_alerts":  state.total_alerts,
            "face_detected": state.face_detected,
            "timestamp":     datetime.now().isoformat(),
        })


@app.route("/api/logs")
def api_logs():
    events = []
    if os.path.exists(LOG_FILE_PATH):
        with open(LOG_FILE_PATH, newline="") as f:
            reader = csv.DictReader(f)
            events = list(reader)[-50:]  # last 50 events
    return jsonify({"events": events})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    drowsiness_detector.reset()
    alert_system.stop_alarm()
    return jsonify({"status": "reset", "timestamp": datetime.now().isoformat()})


@app.route("/api/stats")
def api_stats():
    with state.lock:
        return jsonify({
            "session_start": state.session_start,
            "total_alerts":  state.total_alerts,
            "current_ear":   round(state.ear, 4),
        })


if __name__ == "__main__":
    log.info(f"Dashboard → http://localhost:{FLASK_PORT}")
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG, threaded=True)
