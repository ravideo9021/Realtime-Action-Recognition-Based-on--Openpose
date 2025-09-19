@echo off
REM Windows Server Startup Script
REM This script activates the virtual environment and starts the server

echo =====================================================
echo    Starting Action Recognition Server
echo =====================================================

REM Check if virtual environment exists
if not exist ".venv\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found!
    echo Please run setup_windows.bat first
    pause
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat

REM Check if enhanced_webcam_server.py exists
if not exist "enhanced_webcam_server.py" (
    echo ERROR: enhanced_webcam_server.py not found!
    echo Please ensure you're in the correct directory
    pause
    exit /b 1
)

REM Start the server
echo Starting server...
echo.
echo Server will be available at:
echo   http://localhost:8081
echo   http://127.0.0.1:8081
echo.
echo Press Ctrl+C to stop the server
echo =====================================================

python enhanced_webcam_server.py

echo.
echo Server stopped.
pause