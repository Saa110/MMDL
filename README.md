# Multi-Modal White Balance Regression

Implementation of the Multi-Modal Illumination Regression Network (MM-IllumNet) for professional photography white balance correction.

## Overview

This project implements a deep learning solution for predicting white balance parameters (Temperature and Tint) from 16-bit TIFF images and camera metadata. The approach uses:

- **Mired transformation** for perceptually-uniform temperature regression
- **Multi-modal fusion** of visual (CNN) and metadata (MLP) features
- **Camera-specific embeddings** to handle brand-specific biases
- **16-bit TIFF handling** preserving radiometric fidelity

## Key Features

1. **Radiometric Fidelity**: Proper 16-bit TIFF ingestion using `tifffile` library
2. **Mired Space Optimization**: Temperature prediction in perceptually-uniform Mired scale
3. **Multi-Modal Architecture**: EfficientNet-B0 CNN + Metadata MLP + Fusion
4. **Camera Embeddings**: Learnable embeddings for camera model bias correction
5. **Proper Augmentation**: Geometric transforms only (NO color jittering)

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Structure

```
dataset/
├── Train/
│   ├── images/          # 16-bit TIFF images
│   └── sliders.csv      # Metadata + labels
└── Validation/
    ├── images/          # 16-bit TIFF images
    └── sliders_input.csv # Metadata (no labels)
```

## Usage

### Training

```bash
python train.py
```

This will:
- Load and preprocess 16-bit TIFF images
- Train the multi-modal model
- Save best model to `outputs/best_model.pth`
- Generate training history CSV

### Inference

```bash
python inference.py
```

This will:
- Load the trained model
- Generate predictions on validation set
- Save submission to `submission.csv`

## Architecture

```
Input: [Image (16-bit TIFF), Metadata, Camera ID]
    ↓
┌─────────────────────────────────────┐
│  Visual Path (EfficientNet-B0)      │ → CNN Features
│  Metadata Path (MLP + Embeddings)  │ → Metadata Features
└─────────────────────────────────────┘
    ↓
Fusion Layer (Concatenate + MLP)
    ↓
Regression Head (2 outputs)
    ↓
Output: [Normalized Mired, Normalized Tint]
```

## Configuration

Edit `config.py` to adjust:
- Model architecture (CNN backbone)
- Training hyperparameters
- Loss weights
- Data augmentation settings

## Key Implementation Details

1. **16-bit TIFF Loading**: Uses `tifffile` library, not OpenCV/PIL
2. **Mired Transformation**: `M = 1,000,000 / T` for temperature
3. **Normalization**: Targets normalized to [0, 1] for training
4. **Loss Function**: Weighted combination of L1 and Log-Cosh losses
5. **Augmentation**: Only geometric transforms (flip, rotate) - NO color changes

## Evaluation

The model is evaluated using Mean Absolute Error (MAE) for both Temperature and Tint:
- Temperature MAE: in Kelvin
- Tint MAE: in Tint units

Competition score: `1 / (1 + MAE)`

## References

Based on the methodology described in "Multi-modal Regression Documentation Plan.pdf":
- Mired scale for perceptual uniformity
- Multi-modal fusion architecture
- Camera-specific bias handling
- 16-bit radiometric processing

## License

See project documentation for details.

