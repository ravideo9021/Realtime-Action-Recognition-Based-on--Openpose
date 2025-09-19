#!/usr/bin/env python3
"""
Model Setup Script
Generates the required model files for the action recognition system.
Run this after cloning the repository to set up the models.
"""

import os
import sys

def setup_models():
    """Generate and train the required models."""
    try:
        # Check if train_model.py exists
        if not os.path.exists('train_model.py'):
            print("❌ train_model.py not found!")
            print("Please ensure you're in the project root directory.")
            return False
        
        print("🚀 Setting up action recognition models...")
        print("This may take a few minutes...")
        
        # Import and run the training
        import train_model
        print("✅ Models successfully generated!")
        print("📁 Model files saved in models/ directory")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Please install requirements first: pip install -r requirements.txt")
        return False
    except Exception as e:
        print(f"❌ Error setting up models: {e}")
        return False

if __name__ == "__main__":
    print("🧠 Action Recognition Model Setup")
    print("=" * 40)
    
    success = setup_models()
    
    if success:
        print("\n✅ Setup complete! You can now run:")
        print("   python enhanced_webcam_server.py")
    else:
        print("\n❌ Setup failed. Please check the error messages above.")
        sys.exit(1)