@echo off
echo ============================================================
echo  NPR System - Number Plate Recognition
echo  Installing dependencies and launching dashboard...
echo ============================================================

echo.
echo [1/2] Installing Python packages...
pip install flask flask-cors opencv-python numpy Pillow python-Levenshtein torch torchvision werkzeug gunicorn

echo.
echo [2/2] Starting Flask dashboard...
echo  Open your browser at: http://localhost:5000
echo.
python run.py
pause
