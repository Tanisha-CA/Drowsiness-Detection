# src/core/alert_system.py
# ─────────────────────────────────────────────────────────────
# Multi-level alert system.
# Plays a sound alarm in a background thread (non-blocking),
# logs each event to CSV, and optionally speaks a TTS warning.
# ─────────────────────────────────────────────────────────────

import os
import csv
import logging
import threading
import time
from datetime import datetime
from typing import Optional

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import ALARM_SOUND_PATH, LOG_FILE_PATH, LOG_EVENTS
from src.core.drowsiness_logic import AlertLevel


# ── Module-level logger ───────────────────────────────────────
logger = logging.getLogger("AlertSystem")


class AlertSystem:
    """
    Handles alarms and event logging for the drowsiness detector.

    Sound playback uses pygame.mixer and runs in a daemon thread
    so it never blocks the main video loop.

    Parameters
    ----------
    alarm_path : str, optional
        Path to the .wav alarm file. Falls back to a generated
        beep if the file is missing.
    log_path : str, optional
        Path for the CSV event log.
    enable_tts : bool
        If True, uses pyttsx3 for spoken warnings (requires install).
    """

    def __init__(self,
                 alarm_path: str  = ALARM_SOUND_PATH,
                 log_path:   str  = LOG_FILE_PATH,
                 enable_tts: bool = False):

        self.alarm_path  = alarm_path
        self.log_path    = log_path
        self.enable_tts  = enable_tts
        self._alarm_lock = threading.Lock()
        self._alarm_active = False

        # ── Initialise pygame mixer ───────────────────────────
        self._sound = None
        self._init_sound()

        # ── Initialise CSV log ────────────────────────────────
        if LOG_EVENTS:
            self._init_log()

        # ── Initialise TTS (optional) ─────────────────────────
        self._tts_engine = None
        if enable_tts:
            self._init_tts()

    # ── Public API ────────────────────────────────────────────

    def trigger(self, level: AlertLevel, ear: float):
        """
        Fire the appropriate alert for the given severity level.

        Parameters
        ----------
        level : AlertLevel
            WARN or DANGER.
        ear : float
            Current EAR value (logged).
        """
        if level == AlertLevel.NONE:
            return

        message = (
            "WARNING: Drowsiness detected!"
            if level == AlertLevel.WARN
            else "DANGER: Severe drowsiness! Wake up!"
        )

        logger.warning(f"[{level.name}] {message} | EAR={ear:.3f}")

        # Play alarm in background
        self._play_alarm_async()

        # TTS announcement
        if self.enable_tts and self._tts_engine:
            self._speak_async(message)

        # Log to CSV
        if LOG_EVENTS:
            self._log_event(level.name, ear)

    def stop_alarm(self):
        """Immediately stop any playing alarm."""
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.stop()
        except Exception:
            pass
        self._alarm_active = False

    # ── Sound ─────────────────────────────────────────────────

    def _init_sound(self):
        try:
            import pygame
            pygame.mixer.pre_init(44100, -16, 1, 512)
            pygame.mixer.init()
            if os.path.exists(self.alarm_path):
                self._sound = pygame.mixer.Sound(self.alarm_path)
                logger.info(f"Alarm loaded: {self.alarm_path}")
            else:
                logger.warning(
                    f"Alarm file not found: {self.alarm_path}. "
                    "Using console beep fallback."
                )
        except ImportError:
            logger.warning("pygame not installed — audio alerts disabled.")
        except Exception as e:
            logger.error(f"Sound init failed: {e}")

    def _play_alarm_async(self):
        """Play the alarm in a non-blocking daemon thread."""
        def _play():
            with self._alarm_lock:
                try:
                    import pygame
                    if self._sound and not pygame.mixer.get_busy():
                        self._sound.play()
                        self._alarm_active = True
                except Exception:
                    # Fallback: system bell
                    print("\a", end="", flush=True)

        t = threading.Thread(target=_play, daemon=True)
        t.start()

    # ── TTS ───────────────────────────────────────────────────

    def _init_tts(self):
        try:
            import pyttsx3
            self._tts_engine = pyttsx3.init()
            self._tts_engine.setProperty("rate", 160)
        except ImportError:
            logger.warning("pyttsx3 not installed — TTS disabled.")

    def _speak_async(self, text: str):
        def _speak():
            try:
                self._tts_engine.say(text)
                self._tts_engine.runAndWait()
            except Exception:
                pass
        threading.Thread(target=_speak, daemon=True).start()

    # ── CSV Logging ───────────────────────────────────────────

    def _init_log(self):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "level", "ear"])

    def _log_event(self, level: str, ear: float):
        try:
            with open(self.log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.now().isoformat(timespec="seconds"),
                    level,
                    f"{ear:.4f}",
                ])
        except Exception as e:
            logger.error(f"Log write failed: {e}")
