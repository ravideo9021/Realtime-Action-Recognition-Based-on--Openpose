@echo off
REM Windows Training Script
REM This script trains the action recognition model

echo =====================================================
echo    Training Action Recognition Model
echo =====================================================

REM Activate virtual environment
if not exist ".venv\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found!
    echo Please run setup_windows.bat first
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

REM Train the model
echo Training model with synthetic data and augmentation...
python train_model.py --synthetic --augment

echo.
echo Training completed!
echo Use start_server.bat to test the trained model
pause