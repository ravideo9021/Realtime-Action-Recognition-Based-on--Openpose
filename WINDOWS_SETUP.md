# Windows Installation and Setup Guide

## Quick Start for Windows Users

### Prerequisites
- Windows 10/11
- Python 3.8 or higher ([Download Python](https://python.org/downloads/))
- Webcam (for real-time recognition)

### Easy Installation (Recommended)

1. **Download the project**
   ```cmd
   git clone https://github.com/Ricardocp96/Realtime-Action-Recognition-Based-on--Openpose.git
   cd Realtime-Action-Recognition-Based-on--Openpose
   ```

2. **Run the setup script**
   ```cmd
   setup_windows.bat
   ```
   This will:
   - Create a virtual environment
   - Install all required packages
   - Set up Windows-specific optimizations

3. **Start the server**
   ```cmd
   start_server.bat
   ```

4. **Open your browser**
   Visit: http://localhost:8081

## Windows-Specific Features

### Optimizations
- **DirectShow camera backend** for better webcam compatibility
- **Multi-threading optimizations** for Windows
- **Memory management** tuned for Windows systems
- **Path handling** using Windows-compatible separators

### Performance Improvements
- OpenCV optimizations enabled by default
- Reduced thread count for stability
- Windows-specific camera drivers prioritized
- Memory efficient image processing

## Troubleshooting

### Common Issues on Windows

**1. Camera not detected**
- Make sure your webcam is not being used by another application
- Try running the application as Administrator
- Check Windows Privacy Settings for camera access

**2. Python not found**
- Install Python from https://python.org
- Make sure "Add Python to PATH" is checked during installation
- Restart Command Prompt after installation

**3. Module not found errors**
- Run `setup_windows.bat` again
- Make sure virtual environment is activated
- Try: `pip install -r requirements.txt`

**4. OpenCV camera issues**
- Update your webcam drivers
- Try different camera indices (0, 1, 2...)
- Restart your computer if camera was recently plugged in

### Performance Tips

**For better performance on Windows:**
- Close unnecessary applications
- Use a dedicated GPU if available
- Ensure good lighting for webcam
- Use USB 3.0 ports for external cameras

## Manual Installation

If the batch files don't work, follow these steps:

1. **Create virtual environment**
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```

2. **Install packages**
   ```cmd
   pip install -r requirements.txt
   ```

3. **Train model (optional)**
   ```cmd
   python train_model.py --synthetic --augment
   ```

4. **Start server**
   ```cmd
   python enhanced_webcam_server.py
   ```

## System Requirements

### Minimum Requirements
- Windows 10/11
- Python 3.8+
- 4GB RAM
- Webcam
- 2GB free disk space

### Recommended Requirements
- Windows 11
- Python 3.9+
- 8GB RAM
- USB 3.0 webcam
- 4GB free disk space
- Dedicated graphics card

## Features

- **Real-time action recognition** via webcam
- **Multiple action types** (punch, kick, walk, etc.)
- **Web-based interface** - no additional software needed
- **Windows-optimized** performance
- **Easy setup** with batch files
- **Analytics dashboard** with prediction history

## Support

For Windows-specific issues:
1. Check this guide first
2. Ensure Python and pip are properly installed
3. Try running as Administrator
4. Check Windows Defender/Antivirus settings

## File Structure

```
├── setup_windows.bat          # Easy setup script
├── start_server.bat           # Server startup script  
├── train_model.bat            # Model training script
├── enhanced_webcam_server.py  # Main server (Windows optimized)
├── robust_action_model.py     # ML model (Windows optimized)
├── requirements.txt           # Windows-compatible packages
└── static/                    # Web interface files
```

## Advanced Configuration

### Custom Camera Settings
Edit `enhanced_webcam_server.py` to change camera settings:
```python
# Line ~250 - Camera initialization
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # DirectShow backend
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
```

### Performance Tuning
Edit `robust_action_model.py`:
```python
# Adjust thread count for your system
cv2.setNumThreads(4)  # Increase for better performance
```

Enjoy your Windows-optimized action recognition system! 🎯