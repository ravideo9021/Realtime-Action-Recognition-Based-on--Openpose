@echo off
REM Windows Setup Script for Action Recognition System
REM This script sets up the virtual environment and installs dependencies

echo =====================================================
echo    Action Recognition Windows Setup
echo =====================================================

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

REM Create virtual environment
echo Creating virtual environment...
python -m venv .venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    pause
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install requirements
echo Installing Python packages...
if exist requirements.txt (
    pip install -r requirements.txt
) else (
    echo Installing essential packages manually...
    pip install opencv-python==4.8.1.78
    pip install flask==2.3.3
    pip install flask-socketio==5.3.6
    pip install flask-cors==4.0.0
    pip install numpy==1.24.3
    pip install pillow==10.0.1
    pip install scikit-learn==1.3.0
    pip install mediapipe==0.10.7
)

REM Create directories if they don't exist
if not exist "models" mkdir models
if not exist "static" mkdir static

echo =====================================================
echo    Setup completed successfully!
echo    Use start_server.bat to run the application
echo =====================================================
pause