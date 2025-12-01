"""
Configuration file for Multi-Modal White Balance Regression
"""
import os

# Data paths
DATA_ROOT = "dataset"
TRAIN_IMAGE_DIR = os.path.join(DATA_ROOT, "Train", "images")
TRAIN_CSV = os.path.join(DATA_ROOT, "Train", "sliders.csv")
VAL_IMAGE_DIR = os.path.join(DATA_ROOT, "Validation", "images")
VAL_CSV = os.path.join(DATA_ROOT, "Validation", "sliders_input.csv")

# Model parameters
IMAGE_SIZE = 256  # Input image size
BATCH_SIZE = 16
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# Temperature and Tint ranges
TEMP_MIN = 2000  # Kelvin
TEMP_MAX = 50000  # Kelvin
TINT_MIN = -150
TINT_MAX = 150

# Mired calculation: M = 1,000,000 / T
MIRED_MIN = 1000000 / TEMP_MAX  # ~20 mireds
MIRED_MAX = 1000000 / TEMP_MIN  # 500 mireds

# Metadata features to use
METADATA_FEATURES = [
    'aperture',
    'flashFired', 
    'focalLength',
    'isoSpeedRating',
    'shutterSpeed',
    'grayscale',
    'currTemp',  # As Shot WB - important reference point
    'currTint'   # As Shot WB - important reference point
]

# Model architecture
CNN_BACKBONE = 'efficientnet_b0'  # or 'resnet50', 'mobilenet_v2'
CNN_FEATURE_DIM = 1280  # EfficientNet-B0 output
METADATA_DIM = len(METADATA_FEATURES)  # Now includes currTemp and currTint
CAMERA_EMBEDDING_DIM = 16
METADATA_HIDDEN_DIM = 64
FUSION_HIDDEN_DIM = 256

# Loss weights
TEMP_WEIGHT = 1.0
TINT_WEIGHT = 1.5

# Training
WARMUP_EPOCHS = 5
MIN_LR = 1e-6
T_MAX = 10  # For cosine annealing

# Augmentation (NO COLOR JITTERING!)
USE_HORIZONTAL_FLIP = True
USE_VERTICAL_FLIP = True
USE_ROTATION = True

# Output
OUTPUT_DIR = "outputs"
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "best_model.pth")
SUBMISSION_PATH = "submission.csv"

