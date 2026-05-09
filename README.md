# 😴 Drowsiness Detection System

A real-time, production-grade drowsiness detection system using **OpenCV**, **dlib**, and **Flask**.  
Detects eye closure via the Eye Aspect Ratio (EAR) algorithm and triggers audio + visual alerts.

---

## 🚀 Quick Start

### 1. Prerequisites (Windows)
- [Python 3.9+](https://python.org)
- [CMake](https://cmake.org/download/) — required for dlib
- [Visual C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
- [VS Code](https://code.visualstudio.com) (recommended editor)

### 2. Setup Virtual Environment
```bash
python -m venv drowsy_env
drowsy_env\Scripts\activate        # Windows
# source drowsy_env/bin/activate   # macOS / Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dlib Model (~100 MB)
```bash
python scripts/download_model.py
```

### 5. Run

**Option A — CLI mode (OpenCV window)**
```bash
python src/main.py
```
Press `Q` to quit · Press `R` to reset the alert counter

**Option B — Flask Web Dashboard**
```bash
python backend/app.py
```
Open [http://localhost:5000](http://localhost:5000) in your browser.

---

## 📁 Folder Structure

```
drowsiness-detection/
├── src/
│   ├── main.py                    # CLI entry point
│   ├── detection/
│   │   ├── face_detector.py       # HOG+SVM / Haar Cascade face detection
│   │   └── landmark_extractor.py  # dlib 68-point landmark extraction
│   ├── core/
│   │   ├── ear_calculator.py      # EAR formula
│   │   ├── drowsiness_logic.py    # Stateful WARN/DANGER detector
│   │   └── alert_system.py        # Sound alarm + CSV logger
│   └── utils/
│       ├── frame_processor.py     # OpenCV drawing / annotation
│       └── logger.py              # Logging setup
├── backend/
│   └── app.py                     # Flask API + MJPEG stream
├── frontend/
│   └── templates/index.html       # Web dashboard
├── config/
│   └── settings.py                # All configuration constants
├── models/                        # Place .dat model file here
├── assets/                        # Place alarm.wav here
├── logs/                          # Auto-generated event logs
├── tests/
│   ├── test_ear.py
│   └── test_drowsiness_logic.py
├── scripts/
│   └── download_model.py          # Model downloader
└── requirements.txt
```

---

## ⚙️ Configuration

Edit `config/settings.py` to tune the system:

| Setting | Default | Description |
|---|---|---|
| `EAR_THRESHOLD` | `0.25` | EAR below this = eyes closed |
| `CONSEC_FRAMES` | `20` | Frames before alert fires (~0.67s at 30fps) |
| `WEBCAM_INDEX` | `0` | Camera index (0=built-in, 1=USB) |
| `SHOW_LANDMARKS` | `True` | Draw eye landmark dots |
| `LOG_EVENTS` | `True` | Write events to CSV |
| `FLASK_PORT` | `5000` | Dashboard port |

---

## 🧠 How It Works

```
Webcam Frame
    │
    ▼
Grayscale Conversion
    │
    ▼
Face Detection (dlib HOG+SVM)
    │
    ▼
68-Point Landmark Extraction
    │
    ├── Left eye points  [36–41]
    └── Right eye points [42–47]
            │
            ▼
    EAR = (A + B) / (2 × C)
    (averaged across both eyes)
            │
            ▼
    EAR < 0.25 for 20+ frames?
            │
      YES ──┴── NO
       │              │
    ALERT!         Continue
    Sound + Log    monitoring
```

### EAR Formula
```
EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2 × ‖p1−p4‖)

Open eye  → EAR ≈ 0.25–0.40
Closed eye → EAR ≈ 0.0–0.15
```

---

## 🌐 Flask API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Dashboard UI |
| GET | `/video_feed` | MJPEG live stream |
| GET | `/api/status` | Current EAR + alert level (JSON) |
| GET | `/api/logs` | Last 50 events from CSV |
| POST | `/api/reset` | Reset drowsiness counter |
| GET | `/api/stats` | Session statistics |

---

## 🧪 Running Tests

```bash
python -m pytest tests/ -v
```

---

## 📦 Build Windows .exe

```bash
pip install pyinstaller
pyinstaller --onefile --windowed \
  --add-data "models;models" \
  --add-data "assets;assets" \
  --icon assets/icon.ico \
  src/main.py
# Output: dist/main.exe
```

---

## 🚨 Alert Levels

| Level | Condition | Action |
|---|---|---|
| ✅ NONE | EAR ≥ 0.25 | Normal monitoring |
| ⚠️ WARN | EAR < 0.25 for ~0.67s | Yellow overlay + alarm |
| 🔴 DANGER | EAR < 0.25 for ~1.33s | Red overlay + loud alarm |

---

## 📋 Resume Description

> Designed and built a production-grade real-time drowsiness detection system using Python, OpenCV, and dlib. Implemented the Eye Aspect Ratio (EAR) algorithm with 68-point facial landmark extraction to detect eye closure at 30+ FPS. Built a modular codebase with a Flask web dashboard streaming live MJPEG video, real-time EAR charting, and CSV event logging. Packaged as a Windows executable via PyInstaller.

**Tech:** Python · OpenCV · dlib · Flask · NumPy · SciPy · pygame · PyInstaller

---

## 📄 License
MIT License — free for personal and commercial use.
