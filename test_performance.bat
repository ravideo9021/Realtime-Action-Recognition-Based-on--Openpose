@echo off
REM Windows Performance Test Script
REM Tests camera, ML model, and web server performance

echo =====================================================
echo    Action Recognition - Windows Performance Test
echo =====================================================

REM Activate environment
if not exist ".venv\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found!
    echo Please run setup_windows.bat first
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

REM Test 1: System Information
echo.
echo [Test 1] System Information:
python -c "
import platform, cv2, sys
print('OS:', platform.system(), platform.release())
print('Python:', sys.version.split()[0])
print('OpenCV:', cv2.__version__)
print('CPU Cores:', cv2.getNumberOfCPUs())
print('OpenCV Optimizations:', cv2.useOptimized())
"

REM Test 2: Camera Performance
echo.
echo [Test 2] Camera Performance Test:
python -c "
import cv2, time, platform
print('Testing camera initialization...')
start_time = time.time()

if platform.system() == 'Windows':
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(0)

if cap.isOpened():
    init_time = time.time() - start_time
    print(f'Camera init time: {init_time:.2f}s')
    
    # Test frame capture
    frame_times = []
    for i in range(10):
        start = time.time()
        ret, frame = cap.read()
        if ret:
            frame_times.append(time.time() - start)
    
    if frame_times:
        avg_time = sum(frame_times) / len(frame_times)
        fps = 1.0 / avg_time if avg_time > 0 else 0
        print(f'Average frame time: {avg_time:.3f}s')
        print(f'Estimated FPS: {fps:.1f}')
    
    cap.release()
    print('Camera test: PASSED')
else:
    print('Camera test: FAILED - Could not open camera')
"

REM Test 3: ML Model Performance
echo.
echo [Test 3] ML Model Performance:
python -c "
import time, numpy as np
from robust_action_model import RobustActionRecognizer

print('Loading action recognition model...')
start_time = time.time()
recognizer = RobustActionRecognizer()
load_time = time.time() - start_time
print(f'Model load time: {load_time:.2f}s')

# Test prediction performance
print('Testing prediction performance...')
dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

pred_times = []
for i in range(5):
    start = time.time()
    result = recognizer.predict_action(dummy_frame)
    pred_times.append(time.time() - start)

avg_pred_time = sum(pred_times) / len(pred_times)
print(f'Average prediction time: {avg_pred_time:.3f}s')
print(f'Predictions per second: {1.0/avg_pred_time:.1f}')
print('ML Model test: PASSED')
"

REM Test 4: Memory Usage
echo.
echo [Test 4] Memory Usage:
python -c "
import psutil, os
process = psutil.Process(os.getpid())
memory_mb = process.memory_info().rss / 1024 / 1024
print(f'Current memory usage: {memory_mb:.1f} MB')

# Check available memory
memory = psutil.virtual_memory()
print(f'Total system memory: {memory.total / 1024 / 1024 / 1024:.1f} GB')
print(f'Available memory: {memory.available / 1024 / 1024 / 1024:.1f} GB')
print(f'Memory usage: {memory.percent:.1f}%')
"

echo.
echo =====================================================
echo    Performance test completed!
echo =====================================================
echo.
echo If all tests passed, your system is ready for
echo real-time action recognition.
echo.
echo To start the server, run: start_server.bat
echo.
pause