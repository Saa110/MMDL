"""
Inference script for generating predictions on validation set
"""
import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import *
from dataset import WhiteBalanceDataset
from model import MultiModalWBModel
from utils import (
    denormalize_temperature, denormalize_tint,
    clamp_temperature, clamp_tint, round_to_nearest_int
)


def predict(model, dataloader, device):
    """Generate predictions"""
    model.eval()
    predictions = []
    ids = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predicting"):
            images = batch['image'].to(device)
            metadata = batch['metadata'].to(device)
            camera_idx = batch['camera_idx'].to(device)
            batch_ids = batch['id_global']
            
            # Forward pass
            outputs = model(images, metadata, camera_idx)
            
            # Denormalize predictions
            preds_np = outputs.cpu().numpy()
            for i, pred in enumerate(preds_np):
                temp_normalized = pred[0]
                tint_normalized = pred[1]
                
                # Convert to Kelvin and Tint
                temp_kelvin = denormalize_temperature(temp_normalized)
                tint = denormalize_tint(tint_normalized)
                
                # Clamp to valid ranges
                temp_kelvin = clamp_temperature(temp_kelvin)
                tint = clamp_tint(tint)
                
                # Round to nearest integer
                temp_kelvin = round_to_nearest_int(temp_kelvin)
                tint = round_to_nearest_int(tint)
                
                predictions.append({
                    'id_global': batch_ids[i],
                    'Temperature': temp_kelvin,
                    'Tint': tint
                })
                ids.append(batch_ids[i])
    
    return predictions


def main():
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model first to get the number of cameras used during training
    print(f"Loading model from {MODEL_SAVE_PATH}...")
    if not os.path.exists(MODEL_SAVE_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_SAVE_PATH}. Please train the model first.")
    
    # Load checkpoint with weights_only=False for PyTorch 2.6+ compatibility
    # (checkpoint contains numpy objects from training history)
    checkpoint = torch.load(MODEL_SAVE_PATH, map_location=device, weights_only=False)
    
    # Get number of cameras from checkpoint (trained model)
    # The camera_embedding shape tells us how many cameras were used during training
    if 'model_state_dict' in checkpoint:
        camera_embedding_shape = checkpoint['model_state_dict']['camera_embedding.weight'].shape
        num_cameras = camera_embedding_shape[0]
        print(f"Model was trained with {num_cameras} camera embeddings")
    else:
        # Fallback: use training dataset to get num_cameras
        print("Warning: Could not determine num_cameras from checkpoint, using training dataset...")
        train_dataset = WhiteBalanceDataset(
            TRAIN_CSV, TRAIN_IMAGE_DIR,
            transform=None,
            is_training=True
        )
        num_cameras = train_dataset.num_cameras
    
    # Create model with the same number of cameras as training
    model = MultiModalWBModel(num_cameras=num_cameras).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Now load validation dataset
    print("Loading validation dataset...")
    val_dataset = WhiteBalanceDataset(
        VAL_CSV, VAL_IMAGE_DIR,
        transform=None,  # Will use default transform
        is_training=False  # No labels available
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=False  # macOS compatibility
    )
    print(f"Model loaded. Validation MAE: {checkpoint.get('val_mae', 'N/A')}")
    
    # Generate predictions
    print("Generating predictions...")
    predictions = predict(model, val_loader, device)
    
    # Create submission DataFrame
    submission_df = pd.DataFrame(predictions)
    submission_df = submission_df.set_index('id_global')
    submission_df = submission_df.sort_index()
    
    # Ensure all validation IDs are present
    val_df = pd.read_csv(VAL_CSV)
    missing_ids = set(val_df['id_global']) - set(submission_df.index)
    if missing_ids:
        print(f"Warning: {len(missing_ids)} IDs missing predictions. Adding defaults...")
        for id_global in missing_ids:
            submission_df.loc[id_global] = [5000, 0]  # Default values
    
    submission_df = submission_df.reindex(val_df['id_global'])
    
    # Save submission
    submission_df.to_csv(SUBMISSION_PATH)
    print(f"\nSubmission saved to {SUBMISSION_PATH}")
    print(f"Shape: {submission_df.shape}")
    print(f"\nFirst few predictions:")
    print(submission_df.head())
    print(f"\nStatistics:")
    print(submission_df.describe())


if __name__ == "__main__":
    main()

