# src/detection/face_detector.py
# ─────────────────────────────────────────────────────────────
# Face detection using dlib's HOG+SVM detector.
# Falls back to OpenCV Haar Cascade if dlib is unavailable.
# ─────────────────────────────────────────────────────────────

import logging
import os
import sys
from typing import List, Tuple

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import LANDMARK_MODEL_PATH, HAAR_CASCADE_PATH

logger = logging.getLogger("FaceDetector")


class FaceDetector:
    """
    Detects human faces in a grayscale image frame.

    Tries dlib's HOG+SVM detector first (more accurate).
    Falls back to OpenCV Haar Cascade if dlib is not installed.

    Usage
    -----
    >>> fd = FaceDetector()
    >>> faces = fd.detect(gray_frame)
    >>> for (x, y, w, h) in faces:
    ...     cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
    """

    def __init__(self):
        self._use_dlib = False
        self._detector = None
        self._init_detector()

    # ── Initialisation ────────────────────────────────────────

    def _init_detector(self):
        """Try dlib first, then fall back to OpenCV."""
        try:
            import dlib
            self._detector  = dlib.get_frontal_face_detector()
            self._use_dlib  = True
            logger.info("Using dlib HOG+SVM face detector.")
        except ImportError:
            logger.warning("dlib not found — falling back to Haar Cascade.")
            self._init_haar()

    def _init_haar(self):
        """Load OpenCV Haar Cascade for face detection."""
        cascade_path = (
            HAAR_CASCADE_PATH
            if os.path.exists(HAAR_CASCADE_PATH)
            else cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._detector = cv2.CascadeClassifier(cascade_path)
        if self._detector.empty():
            raise RuntimeError(
                "Haar Cascade failed to load. "
                "Install dlib or provide a valid cascade file."
            )
        logger.info(f"Using Haar Cascade: {cascade_path}")

    # ── Public API ────────────────────────────────────────────

    def detect(self, gray_frame) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in a grayscale frame.

        Parameters
        ----------
        gray_frame : np.ndarray
            Grayscale image (single channel).

        Returns
        -------
        list of (x, y, w, h) tuples
            Bounding boxes for each detected face.
        """
        if self._use_dlib:
            return self._detect_dlib(gray_frame)
        return self._detect_haar(gray_frame)

    def detect_dlib_rects(self, gray_frame):
        """
        Return raw dlib rectangle objects (needed by landmark predictor).
        Only available when using dlib backend.
        """
        if not self._use_dlib:
            raise RuntimeError("dlib is not available.")
        return self._detector(gray_frame, 0)

    # ── Internal Detection Methods ────────────────────────────

    def _detect_dlib(self, gray_frame) -> List[Tuple[int, int, int, int]]:
        rects = self._detector(gray_frame, 0)
        results = []
        for r in rects:
            x = r.left();  y = r.top()
            w = r.right() - x
            h = r.bottom() - y
            results.append((x, y, w, h))
        return results

    def _detect_haar(self, gray_frame) -> List[Tuple[int, int, int, int]]:
        faces = self._detector.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return []
        return [tuple(f) for f in faces]

    @property
    def backend(self) -> str:
        return "dlib" if self._use_dlib else "haar"
