# drowsiness_detector.spec
# ─────────────────────────────────────────────────────────────
# PyInstaller spec file for building a standalone Windows .exe
#
# Run with:
#   pyinstaller drowsiness_detector.spec
#
# Output: dist/DrowsinessDetector.exe
# ─────────────────────────────────────────────────────────────

import sys
import os

block_cipher = None

a = Analysis(
    ['src/main.py'],
    pathex=[os.path.abspath('.')],
    binaries=[],
    datas=[
        ('models/shape_predictor_68_face_landmarks.dat', 'models'),
        ('models/haarcascade_frontalface_default.xml',   'models'),
        ('assets/alarm.wav',                             'assets'),
        ('config/settings.py',                           'config'),
    ],
    hiddenimports=[
        'cv2', 'dlib', 'numpy', 'scipy', 'pygame',
        'imutils', 'imutils.face_utils',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'matplotlib', 'pandas'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='DrowsinessDetector',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,          # Set True to show console for debugging
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    # icon='assets/icon.ico',   # Uncomment if you have an icon
)
