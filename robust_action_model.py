"""
Robust Action Recognition System - Fixed Version
Simple, reliable action recognition without complex dependencies
"""

import cv2
import numpy as np
import os
import json
import pickle
import platform
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
from collections import defaultdict, deque
import time
import logging

# Windows-specific optimizations
if platform.system() == 'Windows':
    # Optimize OpenCV for Windows
    cv2.setUseOptimized(True)
    cv2.setNumThreads(2)  # Conservative threading for stability

class RobustActionRecognizer:
    """Simplified, robust action recognition system"""
    
    def __init__(self, model_path="models"):
        self.model_path = model_path
        os.makedirs(self.model_path, exist_ok=True)
        
        # Initialize logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Model components
        self.model = None
        self.scaler = None
        self.label_encoder = None
        
        # For temporal smoothing
        self.prediction_history = deque(maxlen=5)
        
        # Background subtractor for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
        
        # Load model if available
        self.load_model()
        
        # If no model, create a simple rule-based one
        if not self.model:
            self.create_simple_model()
    
    def extract_simple_features(self, frame):
        """Extract simple, robust features from frame"""
        try:
            features = []
            
            # Basic frame properties
            height, width = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # 1. Image statistics (4 features)
            features.extend([
                float(np.mean(gray) / 255.0),       # Mean intensity
                float(np.std(gray) / 255.0),        # Std intensity
                float(width / height),              # Aspect ratio
                float(np.sum(gray > 128) / (width * height))  # Bright pixel ratio
            ])
            
            # 2. Motion detection (3 features)
            fg_mask = self.bg_subtractor.apply(frame)
            motion_pixels = np.sum(fg_mask > 0)
            total_pixels = width * height
            
            features.extend([
                float(motion_pixels / total_pixels),  # Motion density
                float(np.mean(fg_mask) / 255.0),      # Motion intensity
                float(np.std(fg_mask) / 255.0)        # Motion variation
            ])
            
            # 3. Edge detection (3 features)
            edges = cv2.Canny(gray, 50, 150)
            edge_pixels = np.sum(edges > 0)
            features.extend([
                float(edge_pixels / total_pixels),    # Edge density
                float(np.mean(edges) / 255.0),        # Edge intensity
                float(np.std(edges) / 255.0)          # Edge variation
            ])
            
            # 4. Contour analysis (5 features)
            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Find largest contour
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                
                # Bounding rectangle
                x, y, w, h = cv2.boundingRect(largest_contour)
                
                features.extend([
                    float(area / total_pixels),       # Contour area ratio
                    float(w / width),                 # Contour width ratio
                    float(h / height),                # Contour height ratio
                    float(x / width),                 # Contour x position
                    float(y / height)                 # Contour y position
                ])
            else:
                features.extend([0.0, 0.0, 0.0, 0.5, 0.5])  # Default values
            
            # 5. Color analysis (9 features - 3 channels x 3 stats)
            for channel in range(3):
                channel_data = frame[:, :, channel].flatten()
                features.extend([
                    float(np.mean(channel_data) / 255.0),
                    float(np.std(channel_data) / 255.0),
                    float(np.median(channel_data) / 255.0)
                ])
            
            # 6. Regional analysis (4 features)
            # Divide frame into quadrants and analyze motion
            h_mid, w_mid = height // 2, width // 2
            quadrants = [
                fg_mask[:h_mid, :w_mid],      # Top-left
                fg_mask[:h_mid, w_mid:],      # Top-right
                fg_mask[h_mid:, :w_mid],      # Bottom-left
                fg_mask[h_mid:, w_mid:]       # Bottom-right
            ]
            
            for quad in quadrants:
                if quad.size > 0:
                    features.append(float(np.mean(quad) / 255.0))
                else:
                    features.append(0.0)
            
            # Ensure we always return exactly 28 features
            while len(features) < 28:
                features.append(0.0)
            
            return np.array(features[:28], dtype=np.float32)
            
        except Exception as e:
            self.logger.error(f"Feature extraction error: {e}")
            # Return default feature vector
            return np.zeros(28, dtype=np.float32)
    
    def create_simple_model(self):
        """Create a simple rule-based model for initial functionality"""
        self.logger.info("Creating simple rule-based model")
        
        # Simple rule-based classification
        self.rules = {
            'kick': {
                'motion_density_min': 0.1,
                'motion_density_max': 0.8,
                'contour_height_min': 0.3,
                'edge_density_min': 0.05
            },
            'punch': {
                'motion_density_min': 0.05,
                'motion_density_max': 0.6,
                'contour_width_min': 0.2,
                'edge_density_min': 0.03
            },
            'wave': {
                'motion_density_min': 0.02,
                'motion_density_max': 0.4,
                'contour_area_max': 0.5,
                'quadrant_top_min': 0.1
            },
            'squat': {
                'contour_height_max': 0.6,
                'motion_density_min': 0.02,
                'contour_y_min': 0.3
            }
        }
        
        self.simple_model = True
    
    def predict_with_rules(self, features):
        """Simple rule-based prediction"""
        try:
            # Extract key features for rules
            motion_density = features[4]
            edge_density = features[7]
            contour_area = features[10]
            contour_width = features[11]
            contour_height = features[12]
            contour_y = features[14]
            quadrant_top_left = features[24]
            quadrant_top_right = features[25]
            
            scores = defaultdict(float)
            
            # Check kick rules
            if (0.1 <= motion_density <= 0.8 and 
                contour_height >= 0.3 and 
                edge_density >= 0.05):
                scores['kick'] = 0.7
            
            # Check punch rules
            if (0.05 <= motion_density <= 0.6 and 
                contour_width >= 0.2 and 
                edge_density >= 0.03):
                scores['punch'] = 0.6
            
            # Check wave rules
            if (0.02 <= motion_density <= 0.4 and 
                contour_area <= 0.5 and 
                (quadrant_top_left + quadrant_top_right) >= 0.1):
                scores['wave'] = 0.8
            
            # Check squat rules
            if (contour_height <= 0.6 and 
                motion_density >= 0.02 and 
                contour_y >= 0.3):
                scores['squat'] = 0.7
            
            # Default to stand if no clear action
            if not scores or max(scores.values()) < 0.3:
                scores['stand'] = 0.6
            
            # Return best action
            best_action = max(scores.keys(), key=lambda k: scores[k])
            confidence = scores[best_action]
            
            return best_action, confidence
            
        except Exception as e:
            self.logger.error(f"Rule-based prediction error: {e}")
            return 'stand', 0.5
    
    def predict_action(self, frame):
        """Predict action from frame"""
        try:
            # Extract features
            features = self.extract_simple_features(frame)
            
            if self.model and self.scaler and self.label_encoder:
                # Use trained ML model
                features_scaled = self.scaler.transform([features])
                prediction = self.model.predict(features_scaled)[0]
                probabilities = self.model.predict_proba(features_scaled)[0]
                
                action = self.label_encoder.inverse_transform([prediction])[0]
                confidence = float(max(probabilities))
            else:
                # Use rule-based model
                action, confidence = self.predict_with_rules(features)
            
            # Apply temporal smoothing
            self.prediction_history.append((action, confidence))
            
            if len(self.prediction_history) >= 3:
                # Get most common action from recent history
                recent_actions = [pred[0] for pred in list(self.prediction_history)[-3:]]
                action_counts = defaultdict(int)
                confidence_sum = defaultdict(float)
                
                for i, (pred_action, pred_conf) in enumerate(list(self.prediction_history)[-3:]):
                    weight = 0.5 + (i * 0.25)  # More recent predictions weighted higher
                    action_counts[pred_action] += weight
                    confidence_sum[pred_action] += pred_conf * weight
                
                # Get best smoothed action
                best_action = max(action_counts.keys(), key=lambda k: action_counts[k])
                avg_confidence = confidence_sum[best_action] / action_counts[best_action]
                
                action = best_action
                confidence = min(avg_confidence, 1.0)
            
            return {
                'action': str(action),
                'confidence': float(confidence),
                'model': 'simple_rules' if not self.model else 'trained_ml'
            }
            
        except Exception as e:
            self.logger.error(f"Prediction error: {e}")
            return {
                'action': 'unknown',
                'confidence': 0.0,
                'model': 'error'
            }
    
    def train_model(self, training_data, labels):
        """Train a simple ML model"""
        try:
            self.logger.info("Training ML model...")
            
            X = np.array(training_data)
            y = np.array(labels)
            
            # Encode labels
            self.label_encoder = LabelEncoder()
            y_encoded = self.label_encoder.fit_transform(y)
            
            # Scale features
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y_encoded, test_size=0.2, random_state=42
            )
            
            # Train simple random forest
            self.model = RandomForestClassifier(
                n_estimators=50, 
                max_depth=10, 
                random_state=42
            )
            self.model.fit(X_train, y_train)
            
            # Evaluate
            y_pred = self.model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            self.logger.info(f"Model trained with accuracy: {accuracy:.3f}")
            
            # Save model
            self.save_model()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Training error: {e}")
            return False
    
    def save_model(self):
        """Save trained model"""
        try:
            if self.model:
                joblib.dump(self.model, os.path.join(self.model_path, 'model.pkl'))
            if self.scaler:
                joblib.dump(self.scaler, os.path.join(self.model_path, 'scaler.pkl'))
            if self.label_encoder:
                joblib.dump(self.label_encoder, os.path.join(self.model_path, 'encoder.pkl'))
                
            self.logger.info("Model saved successfully")
        except Exception as e:
            self.logger.error(f"Model save error: {e}")
    
    def load_model(self):
        """Load trained model"""
        try:
            model_file = os.path.join(self.model_path, 'model.pkl')
            scaler_file = os.path.join(self.model_path, 'scaler.pkl')
            encoder_file = os.path.join(self.model_path, 'encoder.pkl')
            
            if all(os.path.exists(f) for f in [model_file, scaler_file, encoder_file]):
                self.model = joblib.load(model_file)
                self.scaler = joblib.load(scaler_file)
                self.label_encoder = joblib.load(encoder_file)
                
                self.logger.info("Trained model loaded successfully")
                return True
                
        except Exception as e:
            self.logger.error(f"Model load error: {e}")
        
        return False

# Legacy compatibility
class ActionRecognitionSystem:
    """Wrapper for backward compatibility"""
    
    def __init__(self):
        self.recognizer = RobustActionRecognizer()
    
    def classify_action(self, frame):
        """Classify action using robust recognizer"""
        result = self.recognizer.predict_action(frame)
        return {
            'action': result.get('action', 'unknown'),
            'confidence': result.get('confidence', 0.0)
        }

if __name__ == "__main__":
    # Test the robust recognizer
    recognizer = RobustActionRecognizer()
    
    # Test with a sample image if available
    test_image_path = "skeleton_data/images_info/actionimage.jpeg"
    if os.path.exists(test_image_path):
        frame = cv2.imread(test_image_path)
        if frame is not None:
            result = recognizer.predict_action(frame)
            print(f"Test result: {result}")
        else:
            print("Could not load test image")
    else:
        print("Test image not found - system ready for use")
    
    print("Robust Action Recognition System initialized successfully!")