# src/utils/logger.py
# ─────────────────────────────────────────────────────────────
# Centralised logging configuration for the entire project.
# Call setup_logging() once at application startup.
# ─────────────────────────────────────────────────────────────

import logging
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import LOG_DIR


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """
    Configure root logger with both console and file handlers.

    Parameters
    ----------
    level : int
        Logging level (logging.DEBUG / INFO / WARNING / ERROR).

    Returns
    -------
    logging.Logger
        The configured root logger.
    """
    os.makedirs(LOG_DIR, exist_ok=True)

    log_filename = os.path.join(
        LOG_DIR,
        f"app_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)

    # File handler
    fh = logging.FileHandler(log_filename, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    root.addHandler(ch)
    root.addHandler(fh)

    root.info(f"Logging initialised. Log file: {log_filename}")
    return root
