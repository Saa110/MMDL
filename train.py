"""
Training script for Multi-Modal White Balance Regression
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
from tqdm import tqdm
import pandas as pd

from config import *
from dataset import WhiteBalanceDataset
from model import MultiModalWBModel
from loss import WeightedMiredLoss
from utils import (
    denormalize_temperature, denormalize_tint,
    calculate_mae, clamp_temperature, clamp_tint
)


class Float32Transform:
    """
    Custom transform class for float32 tensors.
    Preserves 16-bit precision by working directly on float32 tensors.
    """
    def __init__(self, is_training=True):
        self.is_training = is_training
        self.use_hflip = USE_HORIZONTAL_FLIP
        self.use_vflip = USE_VERTICAL_FLIP
        self.use_rotation = USE_ROTATION
    
    def __call__(self, img_tensor):
        """
        Apply transforms to float32 tensor [C, H, W]
        """
        from torchvision.transforms import functional as F
        import random
        
        # Resize first
        img = F.resize(img_tensor, (IMAGE_SIZE, IMAGE_SIZE))
        
        if self.is_training:
            # Random horizontal flip
            if self.use_hflip and random.random() < 0.5:
                img = F.hflip(img)
            
            # Random vertical flip
            if self.use_vflip and random.random() < 0.5:
                img = F.vflip(img)
            
            # Random rotation (90, 180, 270 degrees)
            if self.use_rotation and random.random() < 0.5:
                angle = random.choice([90, 180, 270])
                img = F.rotate(img, angle)
        
        return img


def get_transforms(is_training=True):
    """
    Get data augmentation transforms.
    CRITICAL: NO COLOR JITTERING! (brightness, contrast, saturation changes)
    Only geometric transformations allowed.
    
    Returns a transform that works on float32 tensors directly.
    """
    return Float32Transform(is_training=is_training)


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        images = batch['image'].to(device)
        metadata = batch['metadata'].to(device)
        camera_idx = batch['camera_idx'].to(device)
        targets = batch['target'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images, metadata, camera_idx)
        
        # Calculate loss
        loss = criterion(outputs, targets)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        pbar.set_postfix({'loss': loss.item()})
    
    return total_loss / num_batches


def validate(model, dataloader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets_raw = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            images = batch['image'].to(device)
            metadata = batch['metadata'].to(device)
            camera_idx = batch['camera_idx'].to(device)
            targets = batch['target'].to(device)
            targets_raw = batch['target_raw'].cpu().numpy()
            
            # Forward pass
            outputs = model(images, metadata, camera_idx)
            
            # Calculate loss
            loss = criterion(outputs, targets)
            total_loss += loss.item()
            
            # Denormalize predictions
            preds_np = outputs.cpu().numpy()
            pred_temp = [denormalize_temperature(p[0]) for p in preds_np]
            pred_tint = [denormalize_tint(p[1]) for p in preds_np]
            
            # Clamp to valid ranges
            pred_temp = [clamp_temperature(t) for t in pred_temp]
            pred_tint = [clamp_tint(t) for t in pred_tint]
            
            all_preds.append(np.array([[t, ti] for t, ti in zip(pred_temp, pred_tint)]))
            all_targets_raw.append(targets_raw)
    
    # Calculate MAE
    all_preds = np.vstack(all_preds)
    all_targets_raw = np.vstack(all_targets_raw)
    
    temp_mae, tint_mae = calculate_mae(
        all_preds[:, 0], all_targets_raw[:, 0],
        all_preds[:, 1], all_targets_raw[:, 1]
    )
    
    avg_loss = total_loss / len(dataloader)
    
    return avg_loss, temp_mae, tint_mae


class TransformDataset(torch.utils.data.Dataset):
    """
    Wrapper dataset that applies transforms to base dataset.
    Must be defined at module level (not inside main()) for multiprocessing.
    """
    def __init__(self, base_dataset, indices, transform):
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        sample = self.base_dataset[self.indices[idx]]
        if self.transform and 'image' in sample:
            # Apply transform to image (already a float32 tensor)
            sample['image'] = self.transform(sample['image'])
        return sample


def main():
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Datasets
    print("Loading datasets...")
    train_dataset = WhiteBalanceDataset(
        TRAIN_CSV, TRAIN_IMAGE_DIR,
        transform=get_transforms(is_training=True),
        is_training=True
    )
    
    val_dataset = WhiteBalanceDataset(
        TRAIN_CSV, TRAIN_IMAGE_DIR,  # Use train for validation split
        transform=get_transforms(is_training=False),
        is_training=True
    )
    
    # Create full dataset first (to get num_cameras)
    full_dataset = WhiteBalanceDataset(
        TRAIN_CSV, TRAIN_IMAGE_DIR,
        transform=None,
        is_training=True
    )
    
    # Split train/val (80/20)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_indices, val_indices = torch.utils.data.random_split(
        range(len(full_dataset)), [train_size, val_size]
    )
    
    # Create datasets with proper transforms
    # TransformDataset is now defined at module level for multiprocessing compatibility
    train_dataset = TransformDataset(
        full_dataset, train_indices.indices,
        get_transforms(is_training=True)
    )
    val_dataset = TransformDataset(
        full_dataset, val_indices.indices,
        get_transforms(is_training=False)
    )
    
    # DataLoaders
    # Note: On macOS, multiprocessing uses 'spawn' which requires picklable objects
    # Set num_workers=0 if you encounter pickling issues, or ensure classes are at module level
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=False  # Set to 0 for macOS compatibility
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=False  # Set to 0 for macOS compatibility
    )
    
    # Model - get num_cameras from full_dataset
    num_cameras = full_dataset.num_cameras
    
    model = MultiModalWBModel(num_cameras=num_cameras).to(device)
    print(f"Model created with {num_cameras} camera embeddings")
    
    # Loss and optimizer
    criterion = WeightedMiredLoss(
        temp_weight=TEMP_WEIGHT,
        tint_weight=TINT_WEIGHT
    )
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    
    # Learning rate scheduler with warmup
    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        else:
            # Cosine annealing
            import math
            return MIN_LR + (LEARNING_RATE - MIN_LR) * 0.5 * (
                1 + math.cos(math.pi * (epoch - WARMUP_EPOCHS) / (NUM_EPOCHS - WARMUP_EPOCHS))
            )
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Training loop
    best_val_mae = float('inf')
    train_losses = []
    val_losses = []
    val_maes = []
    
    print("\nStarting training...")
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        print(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        
        # Validate
        val_loss, temp_mae, tint_mae = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        val_mae = (temp_mae + tint_mae) / 2.0
        val_maes.append(val_mae)
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val MAE - Temp: {temp_mae:.2f}K, Tint: {tint_mae:.2f}")
        print(f"Val MAE (avg): {val_mae:.2f}")
        
        # Save best model
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_mae': val_mae,
                'temp_mae': temp_mae,
                'tint_mae': tint_mae
            }, MODEL_SAVE_PATH)
            print(f"✓ Saved best model (MAE: {val_mae:.2f})")
        
        # Update learning rate
        scheduler.step()
    
    print(f"\nTraining complete! Best validation MAE: {best_val_mae:.2f}")
    
    # Save training history
    history = pd.DataFrame({
        'epoch': range(1, NUM_EPOCHS + 1),
        'train_loss': train_losses,
        'val_loss': val_losses,
        'val_mae': val_maes
    })
    history.to_csv(os.path.join(OUTPUT_DIR, 'training_history.csv'), index=False)


if __name__ == "__main__":
    main()

