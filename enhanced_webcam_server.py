"""
Enhanced Action Recognition Server with Real-time Webcam Support
Supports live webcam streaming, improved model accuracy, and advanced features
"""

import os
import sys
import cv2
import numpy as np
import base64
import io
from PIL import Image
import time
import json
import pickle
import sqlite3
import platform
from collections import deque
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import threading
import logging

# Windows-specific optimizations
if platform.system() == 'Windows':
    # Set Windows-specific OpenCV optimizations
    cv2.setUseOptimized(True)
    cv2.setNumThreads(4)
    # Use DirectShow backend for better Windows camera support
    os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'
    os.environ['OPENCV_VIDEOIO_PRIORITY_DSHOW'] = '1'

# Windows camera initialization helper
def init_camera_windows(camera_index=0):
    """Initialize camera with Windows-specific optimizations"""
    if platform.system() == 'Windows':
        # Try DirectShow backend first (most compatible on Windows)
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            # Fallback to default backend
            cap = cv2.VideoCapture(camera_index)
        
        if cap.isOpened():
            # Set Windows-optimized camera properties
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for lower latency
        
        return cap
    else:
        # Non-Windows systems
        return cv2.VideoCapture(camera_index)
from collections import deque, Counter
import tempfile
import sqlite3
from datetime import datetime

# Custom JSON encoder to handle numpy types
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super(NumpyEncoder, self).default(obj)

# Add mylib to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'mylib'))

# Import our robust action recognition
from robust_action_model import RobustActionRecognizer

# Enhanced Action Recognition with Temporal Smoothing
class EnhancedActionRecognizer:
    def __init__(self):
        self.base_recognizer = RobustActionRecognizer()
        self.frame_history = deque(maxlen=10)  # Store last 10 predictions
        self.confidence_threshold = 0.3
        self.temporal_weights = [0.05, 0.1, 0.15, 0.2, 0.25, 0.25]  # Recent frames have more weight
        
        # Enhanced feature detection
        self.feature_extractor = cv2.HOGDescriptor()
        self.feature_extractor.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        
        # No longer using complex background subtraction
        
        # Initialize database for storing predictions
        self.init_database()
        
    def init_database(self):
        """Initialize SQLite database for storing predictions and analytics"""
        try:
            self.db_path = 'action_recognition.db'
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    action TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    frame_source TEXT DEFAULT 'unknown',
                    processing_time REAL,
                    features TEXT
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                    end_time DATETIME,
                    total_frames INTEGER DEFAULT 0,
                    dominant_action TEXT,
                    avg_confidence REAL
                )
            ''')
            
            conn.commit()
            conn.close()
            print("Database initialized successfully")
            
        except Exception as e:
            print(f"Database initialization error: {e}")
    
    def store_prediction(self, action, confidence, source='webcam', processing_time=0, features=None):
        """Store prediction results in database"""
        try:
            conn = sqlite3.connect('action_recognition.db')
            cursor = conn.cursor()
            
            # Simple JSON storage without complex features
            features_json = json.dumps({
                'action': str(action),
                'confidence': float(confidence),
                'processing_time': float(processing_time)
            }) if features else None
            
            cursor.execute('''
                INSERT INTO predictions (action, confidence, frame_source, processing_time, features)
                VALUES (?, ?, ?, ?, ?)
            ''', (str(action), float(confidence), str(source), float(processing_time), features_json))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            print(f"Database storage error: {e}")
    
    def analyze_frame_enhanced(self, frame):
        """Enhanced frame analysis with multiple feature extraction methods"""
        start_time = time.time()
        
        # Use the robust recognizer directly
        result = self.base_recognizer.predict_action(frame)
        
        processing_time = time.time() - start_time
        
        # Store prediction (simplified - no complex features)
        self.store_prediction(
            result['action'], 
            result['confidence'],
            'webcam',
            processing_time,
            None  # No complex features to avoid serialization issues
        )
        
        return {
            'action': result['action'],
            'confidence': result['confidence'],
            'processing_time': processing_time,
            'model': result.get('model', 'robust'),
            'frame_history_size': len(self.base_recognizer.prediction_history)
        }
    
    # Removed complex feature extraction - using robust model instead
    
    # Temporal smoothing is now handled in the robust model
    
    def get_analytics(self):
        """Get analytics from stored predictions"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Get recent predictions (last 100)
            cursor.execute('''
                SELECT action, confidence, timestamp, processing_time
                FROM predictions
                ORDER BY timestamp DESC
                LIMIT 100
            ''')
            
            recent_predictions = cursor.fetchall()
            
            if not recent_predictions:
                return {'total_predictions': 0, 'message': 'No predictions yet'}
            
            # Calculate analytics
            actions = [pred[0] for pred in recent_predictions]
            confidences = [pred[1] for pred in recent_predictions]
            processing_times = [pred[3] for pred in recent_predictions]
            
            analytics = {
                'total_predictions': len(recent_predictions),
                'action_distribution': dict(Counter(actions)),
                'avg_confidence': np.mean(confidences),
                'avg_processing_time': np.mean(processing_times),
                'dominant_action': Counter(actions).most_common(1)[0][0] if actions else 'unknown',
                'confidence_range': {
                    'min': np.min(confidences),
                    'max': np.max(confidences),
                    'std': np.std(confidences)
                }
            }
            
            conn.close()
            return analytics
            
        except Exception as e:
            print(f"Analytics error: {e}")
            return {'error': str(e)}

# Initialize Flask app and SocketIO
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Enable CORS and SocketIO
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Initialize enhanced recognizer
recognizer = EnhancedActionRecognizer()

# Configure logging with Windows-specific setup
log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
if platform.system() == 'Windows':
    # Windows-specific logging with file output
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('action_recognition.log', encoding='utf-8')
        ]
    )
else:
    logging.basicConfig(level=logging.INFO, format=log_format)
    
logger = logging.getLogger(__name__)

def decode_base64_image(image_data):
    """Decode base64 image data to OpenCV format"""
    try:
        # Remove data URL prefix if present
        if 'data:image' in image_data:
            image_data = image_data.split(',')[1]
        
        # Decode base64
        image_bytes = base64.b64decode(image_data)
        
        # Convert to PIL Image
        pil_image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to OpenCV format
        opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        return opencv_image
        
    except Exception as e:
        logger.error(f"Image decoding error: {e}")
        return None

def create_result_image(frame, result):
    """Create annotated result image"""
    try:
        result_frame = frame.copy()
        height, width = result_frame.shape[:2]
        
        # Add action label
        action_text = f"Action: {result['action'].upper()}"
        confidence_text = f"Confidence: {result['confidence']:.1%}"
        
        # Create overlay
        overlay = result_frame.copy()
        cv2.rectangle(overlay, (10, 10), (width-10, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, result_frame, 0.3, 0, result_frame)
        
        # Add text
        cv2.putText(result_frame, action_text, (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(result_frame, confidence_text, (20, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(result_frame, timestamp, (20, height-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Encode to base64
        _, buffer = cv2.imencode('.jpg', result_frame)
        result_image_b64 = base64.b64encode(buffer).decode('utf-8')
        
        return f"data:image/jpeg;base64,{result_image_b64}"
        
    except Exception as e:
        logger.error(f"Result image creation error: {e}")
        return None

# Routes
@app.route('/')
def index():
    """Serve the advanced interface"""
    return send_from_directory('static', 'advanced_interface.html')

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'version': '2.0.0',
        'features': ['webcam', 'upload', 'temporal_smoothing', 'analytics'],
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/predict', methods=['POST'])
def predict_action():
    """Predict action from base64 image data (for webcam)"""
    try:
        data = request.json
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Decode image
        frame = decode_base64_image(data['image'])
        if frame is None:
            return jsonify({'error': 'Invalid image data'}), 400
        
        # Analyze with enhanced recognizer
        result = recognizer.analyze_frame_enhanced(frame)
        
        # Create result image if requested
        if data.get('include_result_image', False):
            result['result_image'] = create_result_image(frame, result)
        
        # Ensure all values are JSON serializable
        safe_result = {}
        for key, value in result.items():
            if isinstance(value, (np.integer, np.int64, np.int32)):
                safe_result[key] = int(value)
            elif isinstance(value, (np.floating, np.float64, np.float32)):
                safe_result[key] = float(value)
            else:
                safe_result[key] = value
        
        return jsonify(safe_result)
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Handle file upload and analysis"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
            file.save(tmp.name)
            
            # Read image
            frame = cv2.imread(tmp.name)
            if frame is None:
                os.unlink(tmp.name)
                return jsonify({'error': 'Invalid image file'}), 400
            
            # Analyze
            result = recognizer.analyze_frame_enhanced(frame)
            
            # Create result image
            result_image = create_result_image(frame, result)
            if result_image:
                result['result_image'] = result_image
            
            # Clean up
            os.unlink(tmp.name)
            
            return jsonify({'success': True, 'result': result})
        
    except Exception as e:
        logger.error(f"Upload error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/analytics')
def get_analytics():
    """Get prediction analytics"""
    try:
        analytics = recognizer.get_analytics()
        return jsonify(analytics)
        
    except Exception as e:
        logger.error(f"Analytics error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/actions')
def get_supported_actions():
    """Get list of supported actions"""
    return jsonify({
        'actions': ['stand', 'wave', 'kick', 'punch', 'squat', 'unknown'],
        'total_count': 6,
        'description': 'Currently supported action categories'
    })

@app.route('/api/model/info')
def get_model_info():
    """Get model information"""
    return jsonify({
        'model_type': 'Enhanced Rule-based Classifier',
        'version': '2.0.0',
        'features': [
            'Temporal smoothing',
            'Motion detection',
            'Contour analysis',
            'Optical flow',
            'HOG features'
        ],
        'accuracy': 'Variable based on lighting and pose clarity',
        'processing_speed': 'Real-time (5-10 FPS)',
        'input_resolution': 'Flexible (recommended: 640x480)'
    })

# Socket.IO events
@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    logger.info('Client connected')
    emit('status', {'message': 'Connected to Action Recognition Server'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    logger.info('Client disconnected')

@socketio.on('start_webcam')
def handle_start_webcam():
    """Handle webcam start request"""
    emit('webcam_status', {'status': 'ready', 'message': 'Webcam ready for processing'})

# Serve static files
@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files"""
    return send_from_directory('static', filename)

if __name__ == '__main__':
    print("🚀 Starting Enhanced Action Recognition Server...")
    print("🎯 Features: Real-time webcam, Temporal smoothing, Analytics")
    print("🌐 Server URL: http://localhost:8081")
    print("📱 Advanced Interface: http://localhost:8081")
    print("⚡ API Endpoints available at /api/")
    print("=" * 60)
    
    # Run with SocketIO support
    socketio.run(
        app, 
        host='0.0.0.0', 
        port=8081, 
        debug=False,
        allow_unsafe_werkzeug=True
    )