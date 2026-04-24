@echo off
echo ============================================================
echo  NPR System - Installing Upgraded Dependencies
echo ============================================================
pip install albumentations
pip install torch torchvision flask flask-cors opencv-python numpy Pillow python-Levenshtein werkzeug gunicorn
echo.
echo ============================================================
echo  All packages installed! Now starting training...
echo  This will take 30-60 minutes on CPU.
echo  Watch the Char Acc go up each epoch!
echo ============================================================
echo.
python -m model.train --epochs 50 --batch_size 16 --lr 0.0003
pause
