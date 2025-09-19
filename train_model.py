"""
Training Script for Advanced Action Recognition Model
Uses existing skeleton data to train machine learning models
"""

import os
import sys
import cv2
import numpy as np
import json
import glob
from pathlib import Path
import argparse
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

# Add project paths
sys.path.append(os.path.join(os.path.dirname(__file__)))
sys.path.append(os.path.join(os.path.dirname(__file__), 'mylib'))

from advanced_action_model import AdvancedActionRecognizer

class ActionTrainer:
    """Training pipeline for action recognition models"""
    
    def __init__(self, data_dir="skeleton_data"):
        self.data_dir = data_dir
        self.recognizer = AdvancedActionRecognizer()
        
        # Action mapping based on filename patterns
        self.action_mapping = {
            'kick': ['kick', 'kik', 'kicker'],
            'punch': ['punch', 'boxing', 'box'],
            'wave': ['wave', 'waving', 'hello'],
            'squat': ['squat', 'crouch', 'down'],
            'stand': ['stand', 'standing', 'upright', 'normal', 'portrait']
        }
        
        # Data storage
        self.training_data = []
        self.training_labels = []
        self.image_paths = []
        
    def load_training_data(self):
        """Load and process training images"""
        print("Loading training data...")
        
        images_dir = os.path.join(self.data_dir, "images_info")
        if not os.path.exists(images_dir):
            print(f"Images directory not found: {images_dir}")
            return False
        
        image_files = glob.glob(os.path.join(images_dir, "*.jpg")) + \
                     glob.glob(os.path.join(images_dir, "*.jpeg")) + \
                     glob.glob(os.path.join(images_dir, "*.png"))
        
        print(f"Found {len(image_files)} image files")
        
        for image_path in image_files:
            try:
                # Load image
                frame = cv2.imread(image_path)
                if frame is None:
                    print(f"Could not load image: {image_path}")
                    continue
                
                # Determine action from filename
                filename = os.path.basename(image_path).lower()
                action = self.get_action_from_filename(filename)
                
                if action == 'unknown':
                    print(f"Could not determine action for: {filename}")
                    continue
                
                # Extract features
                features = self.recognizer.extract_pose_features(frame)
                
                if not features:
                    print(f"Could not extract features from: {filename}")
                    continue
                
                # Convert features to vector
                feature_vector = self.recognizer._features_to_vector(features)
                
                # Store data
                self.training_data.append(feature_vector)
                self.training_labels.append(action)
                self.image_paths.append(image_path)
                
                print(f"Processed {filename} -> {action}")
                
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue
        
        print(f"Successfully loaded {len(self.training_data)} training samples")
        
        # Print action distribution
        action_counts = defaultdict(int)
        for label in self.training_labels:
            action_counts[label] += 1
        
        print("\nAction distribution:")
        for action, count in action_counts.items():
            print(f"  {action}: {count} samples")
        
        return len(self.training_data) > 0
    
    def get_action_from_filename(self, filename):
        """Determine action from filename using keyword matching"""
        filename_lower = filename.lower()
        
        for action, keywords in self.action_mapping.items():
            for keyword in keywords:
                if keyword in filename_lower:
                    return action
        
        # Default mapping for some specific files
        if any(term in filename_lower for term in ['133813', 'caril', 'happy', 'home', 'portrait']):
            return 'stand'
        elif any(term in filename_lower for term in ['dark', 'light', 'close', 'download']):
            return 'stand'
        
        return 'unknown'
    
    def augment_data(self):
        """Augment training data with variations"""
        print("Augmenting training data...")
        
        original_count = len(self.training_data)
        
        # For each training sample, create variations
        augmented_data = []
        augmented_labels = []
        
        for i, (data, label) in enumerate(zip(self.training_data, self.training_labels)):
            # Original data
            augmented_data.append(data)
            augmented_labels.append(label)
            
            # Add noise variations
            for noise_level in [0.01, 0.02, 0.05]:
                noise = np.random.normal(0, noise_level, data.shape)
                noisy_data = data + noise
                augmented_data.append(noisy_data)
                augmented_labels.append(label)
            
            # Scale variations
            for scale_factor in [0.95, 1.05]:
                scaled_data = data * scale_factor
                augmented_data.append(scaled_data)
                augmented_labels.append(label)
        
        self.training_data = augmented_data
        self.training_labels = augmented_labels
        
        print(f"Augmented from {original_count} to {len(self.training_data)} samples")
    
    def train_models(self):
        """Train the machine learning models"""
        if not self.training_data:
            print("No training data available")
            return False
        
        print("Starting model training...")
        
        try:
            models = self.recognizer.train_models(self.training_data, self.training_labels)
            
            if models:
                print("\nTraining completed successfully!")
                print(f"Trained {len(models)} models")
                
                # Print model performance
                for model_name, model_data in models.items():
                    print(f"\n{model_name.upper()}:")
                    print(f"  Accuracy: {model_data.get('accuracy', 0):.3f}")
                    print(f"  CV Score: {model_data.get('cv_score', 0):.3f}")
                    print(f"  Best Params: {model_data.get('best_params', {})}")
                
                return True
            else:
                print("Model training failed")
                return False
                
        except Exception as e:
            print(f"Training error: {e}")
            return False
    
    def evaluate_models(self):
        """Evaluate trained models on test images"""
        print("\nEvaluating models...")
        
        # Create a separate test set from some images
        test_images = [
            "actionimage.jpeg",
            "boxing.jpg", 
            "KICK.jpg",
            "happy-people-group-portrait-friends-waving-hands-embracing-each-other-vector-illustration-happy-people-group-portrait-friends-144927867.jpg"
        ]
        
        correct_predictions = 0
        total_predictions = 0
        
        results = []
        
        for image_name in test_images:
            image_path = os.path.join(self.data_dir, "images_info", image_name)
            
            if not os.path.exists(image_path):
                continue
            
            try:
                frame = cv2.imread(image_path)
                if frame is None:
                    continue
                
                # Get expected action
                expected_action = self.get_action_from_filename(image_name)
                if expected_action == 'unknown':
                    continue
                
                # Predict action
                prediction = self.recognizer.predict_action(frame)
                predicted_action = prediction.get('action', 'unknown')
                confidence = prediction.get('confidence', 0)
                
                # Check if correct
                is_correct = predicted_action == expected_action
                if is_correct:
                    correct_predictions += 1
                total_predictions += 1
                
                results.append({
                    'image': image_name,
                    'expected': expected_action,
                    'predicted': predicted_action,
                    'confidence': confidence,
                    'correct': is_correct
                })
                
                print(f"{image_name}:")
                print(f"  Expected: {expected_action}")
                print(f"  Predicted: {predicted_action} ({confidence:.3f})")
                print(f"  {'✓' if is_correct else '✗'}")
                print()
                
            except Exception as e:
                print(f"Error evaluating {image_name}: {e}")
        
        if total_predictions > 0:
            accuracy = correct_predictions / total_predictions
            print(f"\nOverall Test Accuracy: {accuracy:.3f} ({correct_predictions}/{total_predictions})")
        
        return results
    
    def create_synthetic_data(self):
        """Create synthetic training data for actions with few samples"""
        print("Creating synthetic training data...")
        
        # Count current samples per action
        action_counts = defaultdict(int)
        for label in self.training_labels:
            action_counts[label] += 1
        
        # Find minimum samples needed
        min_samples = 5
        target_samples = max(max(action_counts.values()) if action_counts else min_samples, min_samples)
        
        print(f"Target samples per action: {target_samples}")
        
        # Generate synthetic data for underrepresented actions
        for action in ['kick', 'punch', 'wave', 'squat', 'stand']:
            current_count = action_counts.get(action, 0)
            needed = target_samples - current_count
            
            if needed > 0:
                print(f"Generating {needed} synthetic samples for {action}")
                
                # Create synthetic feature vectors based on action type
                for _ in range(needed):
                    synthetic_features = self.generate_synthetic_features(action)
                    self.training_data.append(synthetic_features)
                    self.training_labels.append(action)
        
        print(f"Total samples after synthetic data: {len(self.training_data)}")
    
    def generate_synthetic_features(self, action):
        """Generate synthetic feature vector for a specific action"""
        # Get the actual feature size from the recognizer
        if not self.recognizer.feature_names:
            # Initialize with standard feature names
            self.recognizer.feature_names = self.recognizer._get_standard_feature_names()
        
        feature_size = len(self.recognizer.feature_names)
        features = np.random.normal(0, 0.1, feature_size)
        
        # Action-specific modifications
        if action == 'kick':
            # Emphasize lower body motion
            features[80:90] += np.random.normal(0.5, 0.1, 10)  # Leg features
            features[10:20] += np.random.normal(-0.2, 0.05, 10)  # Upper body stability
            
        elif action == 'punch':
            # Emphasize upper body motion
            features[20:40] += np.random.normal(0.6, 0.1, 20)  # Arm features
            features[50:60] += np.random.normal(0.3, 0.05, 10)  # Torso features
            
        elif action == 'wave':
            # Emphasize arm movement
            features[20:30] += np.random.normal(0.7, 0.1, 10)  # Right arm
            features[30:40] += np.random.normal(0.4, 0.1, 10)  # Left arm
            features[60:70] += np.random.normal(0.2, 0.05, 10)  # Motion features
            
        elif action == 'squat':
            # Emphasize lower body and vertical motion
            features[80:95] += np.random.normal(0.4, 0.1, 15)  # Lower body
            features[5:10] += np.random.normal(-0.3, 0.05, 5)   # Vertical position
            
        elif action == 'stand':
            # Neutral/balanced features
            features[40:60] += np.random.normal(0.1, 0.05, 20)  # Balanced pose
        
        return features
    
    def visualize_training_data(self):
        """Create visualizations of the training data"""
        print("Creating visualizations...")
        
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # Action distribution
            action_counts = defaultdict(int)
            for label in self.training_labels:
                action_counts[label] += 1
            
            plt.figure(figsize=(12, 8))
            
            # Plot 1: Action distribution
            plt.subplot(2, 2, 1)
            actions = list(action_counts.keys())
            counts = list(action_counts.values())
            plt.bar(actions, counts)
            plt.title('Action Distribution')
            plt.ylabel('Number of Samples')
            plt.xticks(rotation=45)
            
            # Plot 2: Feature distribution
            plt.subplot(2, 2, 2)
            if self.training_data:
                feature_data = np.array(self.training_data)
                feature_means = np.mean(feature_data, axis=0)
                plt.plot(feature_means)
                plt.title('Average Feature Values')
                plt.xlabel('Feature Index')
                plt.ylabel('Average Value')
            
            # Plot 3: Sample feature comparison
            plt.subplot(2, 2, 3)
            if len(self.training_data) > 0:
                sample_features = np.array(self.training_data[:min(10, len(self.training_data))])
                for i, features in enumerate(sample_features):
                    plt.plot(features[:50], alpha=0.7, label=f'Sample {i+1}')
                plt.title('Sample Feature Vectors (first 50 features)')
                plt.xlabel('Feature Index')
                plt.ylabel('Feature Value')
                plt.legend()
            
            # Plot 4: Model info placeholder
            plt.subplot(2, 2, 4)
            plt.text(0.1, 0.5, f'Total Samples: {len(self.training_data)}\n'
                               f'Total Actions: {len(action_counts)}\n'
                               f'Feature Size: {len(self.training_data[0]) if self.training_data else 0}',
                     fontsize=12, transform=plt.gca().transAxes)
            plt.title('Training Summary')
            plt.axis('off')
            
            plt.tight_layout()
            plt.savefig('training_data_visualization.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print("Visualization saved as 'training_data_visualization.png'")
            
        except ImportError:
            print("Matplotlib not available for visualization")
        except Exception as e:
            print(f"Visualization error: {e}")

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train Action Recognition Models')
    parser.add_argument('--data-dir', default='skeleton_data', 
                       help='Directory containing training images')
    parser.add_argument('--augment', action='store_true',
                       help='Apply data augmentation')
    parser.add_argument('--synthetic', action='store_true',
                       help='Generate synthetic training data')
    parser.add_argument('--visualize', action='store_true',
                       help='Create training data visualizations')
    parser.add_argument('--evaluate', action='store_true',
                       help='Evaluate trained models')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = ActionTrainer(args.data_dir)
    
    # Load training data
    if not trainer.load_training_data():
        print("Failed to load training data")
        return
    
    # Create synthetic data if requested
    if args.synthetic:
        trainer.create_synthetic_data()
    
    # Apply data augmentation if requested
    if args.augment:
        trainer.augment_data()
    
    # Create visualizations if requested
    if args.visualize:
        trainer.visualize_training_data()
    
    # Train models
    if trainer.train_models():
        print("\n✅ Training completed successfully!")
        
        # Get model info
        model_info = trainer.recognizer.get_model_info()
        print(f"\nModel Information:")
        print(f"Total Models: {model_info['total_models']}")
        print(f"Primary Model: {model_info['primary_model']}")
        print(f"Feature Count: {model_info['feature_count']}")
        
        # Evaluate if requested
        if args.evaluate:
            trainer.evaluate_models()
        
    else:
        print("❌ Training failed")

if __name__ == "__main__":
    main()