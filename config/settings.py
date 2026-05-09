# config/settings.py
# ─────────────────────────────────────────────────────────────
# Central configuration for the Drowsiness Detection System.
# Edit these values to tune detection sensitivity and behavior.
# ─────────────────────────────────────────────────────────────

import os

# ── Base Paths ────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
ASSET_DIR  = os.path.join(BASE_DIR, "assets")
LOG_DIR    = os.path.join(BASE_DIR, "logs")

# ── Model Paths ───────────────────────────────────────────────
# Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
LANDMARK_MODEL_PATH = os.path.join(MODEL_DIR, "shape_predictor_68_face_landmarks.dat")
HAAR_CASCADE_PATH   = os.path.join(MODEL_DIR, "haarcascade_frontalface_default.xml")

# ── Alert Sound ───────────────────────────────────────────────
ALARM_SOUND_PATH = os.path.join(ASSET_DIR, "alarm.wav")

# ── Detection Thresholds ──────────────────────────────────────
EAR_THRESHOLD   = 0.25   # Eye Aspect Ratio below this = eyes closed
CONSEC_FRAMES   = 20     # Consecutive frames below EAR_THRESHOLD before alert fires
                         # At 30 FPS → ~0.67 seconds of closed eyes

# ── Camera ────────────────────────────────────────────────────
WEBCAM_INDEX  = 0        # 0 = built-in webcam, 1 = first USB webcam
FRAME_WIDTH   = 640      # Resize frames to this width for speed
FRAME_RATE    = 30       # Expected FPS (used for time-based calculations)

# ── Display Options ───────────────────────────────────────────
SHOW_LANDMARKS     = True   # Draw 68-point facial landmarks on frame
SHOW_EAR_VALUE     = True   # Overlay EAR value on frame
SHOW_FACE_BOX      = True   # Draw bounding box around detected face

# ── Logging ───────────────────────────────────────────────────
LOG_EVENTS         = True
LOG_FILE_PATH      = os.path.join(LOG_DIR, "drowsiness_events.csv")

# ── Flask Web Dashboard ───────────────────────────────────────
FLASK_HOST         = "0.0.0.0"
FLASK_PORT         = 5000
FLASK_DEBUG        = False

# ── Alert Levels ──────────────────────────────────────────────
# Level 1: WARN  — EAR low for CONSEC_FRAMES frames
# Level 2: DANGER — EAR low for 2× CONSEC_FRAMES frames
ALERT_LEVEL_1_FRAMES = CONSEC_FRAMES
ALERT_LEVEL_2_FRAMES = CONSEC_FRAMES * 2

# ── dlib eye landmark indices (from 68-point model) ───────────
LEFT_EYE_START,  LEFT_EYE_END  = 36, 42
RIGHT_EYE_START, RIGHT_EYE_END = 42, 48
