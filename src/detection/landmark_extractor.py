# src/detection/landmark_extractor.py
# ─────────────────────────────────────────────────────────────
# Extracts 68 facial landmark points using dlib's
# pre-trained shape predictor model.
#
# Eye landmark indices (0-based):
#   Left eye  : 36–41
#   Right eye : 42–47
# ─────────────────────────────────────────────────────────────

import logging
import os
import sys
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import (
    LANDMARK_MODEL_PATH,
    LEFT_EYE_START,  LEFT_EYE_END,
    RIGHT_EYE_START, RIGHT_EYE_END,
)

logger = logging.getLogger("LandmarkExtractor")


class LandmarkExtractor:
    """
    Predicts 68 facial landmarks for a detected face region.

    Requires the dlib model file:
      models/shape_predictor_68_face_landmarks.dat

    Download from:
      http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2

    Usage
    -----
    >>> le = LandmarkExtractor()
    >>> left_eye, right_eye = le.get_eye_landmarks(gray, dlib_rect)
    """

    def __init__(self, model_path: str = LANDMARK_MODEL_PATH):
        self._predictor = None
        self._model_path = model_path
        self._load_model()

    def _load_model(self):
        if not os.path.exists(self._model_path):
            raise FileNotFoundError(
                f"Landmark model not found: {self._model_path}\n"
                "Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2\n"
                "Then extract to the models/ directory."
            )
        try:
            import dlib
            self._predictor = dlib.shape_predictor(self._model_path)
            logger.info(f"Landmark model loaded: {self._model_path}")
        except ImportError:
            raise ImportError("dlib is required for landmark extraction. pip install dlib")

    # ── Public API ────────────────────────────────────────────

    def get_landmarks(self, gray_frame, dlib_rect) -> np.ndarray:
        """
        Extract all 68 landmark (x, y) coordinates.

        Parameters
        ----------
        gray_frame : np.ndarray  — grayscale image
        dlib_rect  : dlib.rectangle — face bounding box

        Returns
        -------
        np.ndarray of shape (68, 2)
        """
        shape = self._predictor(gray_frame, dlib_rect)
        coords = np.array(
            [(shape.part(i).x, shape.part(i).y) for i in range(68)],
            dtype=np.int32,
        )
        return coords

    def get_eye_landmarks(
        self,
        gray_frame,
        dlib_rect,
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """
        Extract left and right eye landmark points only.

        Returns
        -------
        (left_eye, right_eye) : tuple of two lists of 6 (x, y) tuples
        """
        coords = self.get_landmarks(gray_frame, dlib_rect)
        left_eye  = [tuple(coords[i]) for i in range(LEFT_EYE_START,  LEFT_EYE_END)]
        right_eye = [tuple(coords[i]) for i in range(RIGHT_EYE_START, RIGHT_EYE_END)]
        return left_eye, right_eye

    def get_all_regions(self, gray_frame, dlib_rect) -> dict:
        """
        Return landmark slices for all major facial regions.

        Returns
        -------
        dict with keys: jaw, right_brow, left_brow, nose,
                        right_eye, left_eye, mouth
        """
        c = self.get_landmarks(gray_frame, dlib_rect)
        return {
            "jaw":        c[0:17],
            "right_brow": c[17:22],
            "left_brow":  c[22:27],
            "nose":       c[27:36],
            "right_eye":  c[36:42],
            "left_eye":   c[42:48],
            "mouth":      c[48:68],
        }

    @property
    def is_ready(self) -> bool:
        return self._predictor is not None
