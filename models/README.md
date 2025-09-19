# Models Directory

This directory contains the trained machine learning models for action recognition.

## Setup

The model files (*.pkl) are not included in the repository due to their size. To generate them:

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Generate models:
   ```bash
   python setup_models.py
   ```
   
   Or manually:
   ```bash
   python train_model.py --synthetic --augment
   ```

## Generated Files

After running the setup, this directory will contain:

- `svm_model.pkl` - Support Vector Machine model (primary)
- `random_forest_model.pkl` - Random Forest model
- `gradient_boosting_model.pkl` - Gradient Boosting model  
- `neural_network_model.pkl` - Neural Network model
- `scalers.pkl` - Feature scaling parameters
- `encoders.pkl` - Label encoding parameters
- `feature_names.pkl` - Feature name mappings
- `metadata.json` - Model performance metrics (included in repo)

## Model Performance

See `metadata.json` for detailed performance metrics of each model.