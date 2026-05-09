# scripts/download_model.py
# ─────────────────────────────────────────────────────────────
# Downloads and extracts the dlib 68-point facial landmark
# model into the models/ directory.
#
# Run once before starting the app:
#   python scripts/download_model.py
# ─────────────────────────────────────────────────────────────

import os
import sys
import bz2
import urllib.request
from pathlib import Path

MODEL_URL  = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
MODEL_DIR  = Path(__file__).parent.parent / "models"
BZ2_PATH   = MODEL_DIR / "shape_predictor_68_face_landmarks.dat.bz2"
DAT_PATH   = MODEL_DIR / "shape_predictor_68_face_landmarks.dat"


def download_with_progress(url: str, dest: Path):
    """Download a file with a simple progress bar."""
    print(f"Downloading: {url}")
    print(f"Destination: {dest}")

    def progress(count, block_size, total_size):
        pct = int(count * block_size * 100 / total_size)
        bar = "#" * (pct // 2)
        sys.stdout.write(f"\r[{bar:<50}] {min(pct,100)}%")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, dest, reporthook=progress)
    print()  # newline after progress bar


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if DAT_PATH.exists():
        print(f"Model already exists: {DAT_PATH}")
        print("Delete it and re-run this script to force re-download.")
        return

    # Download .bz2
    if not BZ2_PATH.exists():
        download_with_progress(MODEL_URL, BZ2_PATH)
    else:
        print(f"Archive already downloaded: {BZ2_PATH}")

    # Extract
    print("Extracting .bz2 archive…")
    with bz2.BZ2File(BZ2_PATH) as f_in, open(DAT_PATH, "wb") as f_out:
        chunk_size = 1024 * 1024  # 1 MB chunks
        while True:
            chunk = f_in.read(chunk_size)
            if not chunk:
                break
            f_out.write(chunk)

    print(f"\nModel ready: {DAT_PATH}")
    print("You can now delete the .bz2 file to save disk space.")

    # Also copy OpenCV's Haar cascade to models/
    try:
        import cv2
        haar_src  = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        haar_dest = MODEL_DIR / "haarcascade_frontalface_default.xml"
        if not haar_dest.exists():
            import shutil
            shutil.copy(haar_src, haar_dest)
            print(f"Haar cascade copied: {haar_dest}")
    except Exception as e:
        print(f"Note: Haar cascade copy skipped ({e})")


if __name__ == "__main__":
    main()
