# Quick Start Guide

## After Cloning from GitHub

This project requires a few setup steps since some files are not included in the repository:

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Model Files
```bash
python setup_models.py
```
This will create the required machine learning models in the `models/` directory.

### 3. Start the Server
```bash
python enhanced_webcam_server.py
```

### 4. Open in Browser
Navigate to: http://localhost:8081

## For Windows Users
Simply run:
```batch
setup_windows.bat
start_server.bat
```

## What's Not in Git
- Model files (*.pkl) - Generated during setup
- Python cache files (__pycache__/) - Auto-generated
- Virtual environment (.venv/) - Created by user
- Development databases (*.db) - Runtime files
- System files (.DS_Store) - OS-specific

## Project Ready!
Your action recognition system is now ready to use!