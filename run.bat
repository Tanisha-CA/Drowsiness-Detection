@echo off
:: run.bat — Windows quick launcher for Drowsiness Detection System
:: Double-click this file OR run from Command Prompt

title Drowsiness Detection System

echo ============================================
echo   Drowsiness Detection System
echo ============================================
echo.

:: Check if virtual environment exists
IF NOT EXIST "drowsy_env\Scripts\activate.bat" (
    echo [SETUP] Creating virtual environment...
    python -m venv drowsy_env
)

:: Activate virtual environment
call drowsy_env\Scripts\activate.bat
echo [OK] Virtual environment activated.

:: Install dependencies if needed
echo [SETUP] Checking dependencies...
pip install -r requirements.txt -q

:: Generate alarm sound if missing
IF NOT EXIST "assets\alarm.wav" (
    echo [SETUP] Generating alarm sound...
    python scripts\generate_alarm.py
)

:: Download model if missing
IF NOT EXIST "models\shape_predictor_68_face_landmarks.dat" (
    echo [SETUP] Downloading dlib landmark model (this may take a few minutes)...
    python scripts\download_model.py
)

echo.
echo Choose run mode:
echo   1 = CLI mode  (OpenCV window)
echo   2 = Dashboard (Flask web UI at http://localhost:5000)
echo.
set /p MODE="Enter 1 or 2: "

IF "%MODE%"=="1" (
    echo [START] Launching CLI mode...
    python src\main.py
) ELSE IF "%MODE%"=="2" (
    echo [START] Launching Flask dashboard...
    echo Open http://localhost:5000 in your browser.
    python backend\app.py
) ELSE (
    echo Invalid choice. Running CLI mode by default.
    python src\main.py
)

pause
