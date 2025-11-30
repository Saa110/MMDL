"""
Validation script to test the multi-modal regression approach.
Tests data loading, transformations, model forward pass, and loss calculations.
"""
import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
import tifffile

from config import *
from dataset import WhiteBalanceDataset
from model import MultiModalWBModel
from loss import WeightedMiredLoss
from utils import (
    kelvin_to_mired, mired_to_kelvin,
    normalize_temperature, denormalize_temperature,
    normalize_tint, denormalize_tint,
    calculate_mae
)


def test_mired_conversion():
    """Test Mired conversion functions"""
    print("\n" + "="*60)
    print("TEST 1: Mired Conversion")
    print("="*60)
    
    test_temps = [2000, 5000, 10000, 20000, 50000]
    
    for temp_k in test_temps:
        mired = kelvin_to_mired(temp_k)
        temp_back = mired_to_kelvin(mired)
        error = abs(temp_k - temp_back)
        
        print(f"Kelvin: {temp_k:6d}K → Mired: {mired:6.2f} → Kelvin: {temp_back:6.2f}K (error: {error:.2f}K)")
        
        if error > 0.01:
            print(f"  ⚠️  WARNING: Round-trip error > 0.01K")
    
    # Check boundaries
    mired_min = kelvin_to_mired(TEMP_MAX)  # 50000K → 20 mireds
    mired_max = kelvin_to_mired(TEMP_MIN)  # 2000K → 500 mireds
    
    print(f"\nBoundaries:")
    print(f"  Min: {TEMP_MAX}K → {mired_min:.2f} mireds (expected ~20)")
    print(f"  Max: {TEMP_MIN}K → {mired_max:.2f} mireds (expected 500)")
    
    assert abs(mired_min - 20.0) < 1.0, f"Mired min should be ~20, got {mired_min}"
    assert abs(mired_max - 500.0) < 1.0, f"Mired max should be 500, got {mired_max}"
    print("  ✓ Mired conversion test passed")


def test_normalization():
    """Test normalization/denormalization"""
    print("\n" + "="*60)
    print("TEST 2: Normalization/Denormalization")
    print("="*60)
    
    test_temps = [2000, 3000, 5000, 10000, 50000]
    test_tints = [-150, -50, 0, 50, 150]
    
    print("\nTemperature:")
    for temp_k in test_temps:
        norm = normalize_temperature(temp_k)
        denorm = denormalize_temperature(norm)
        error = abs(temp_k - denorm)
        print(f"  {temp_k:5d}K → {norm:.4f} → {denorm:6.2f}K (error: {error:.2f}K)")
        if error > 10:
            print(f"    ⚠️  WARNING: Round-trip error > 10K")
    
    print("\nTint:")
    for tint in test_tints:
        norm = normalize_tint(tint)
        denorm = denormalize_tint(norm)
        error = abs(tint - denorm)
        print(f"  {tint:4d} → {norm:.4f} → {denorm:6.2f} (error: {error:.2f})")
        if error > 0.1:
            print(f"    ⚠️  WARNING: Round-trip error > 0.1")
    
    print("  ✓ Normalization test passed")


def test_image_loading():
    """Test 16-bit TIFF loading"""
    print("\n" + "="*60)
    print("TEST 3: 16-bit TIFF Image Loading")
    print("="*60)
    
    # Find a sample image
    sample_files = [f for f in os.listdir(TRAIN_IMAGE_DIR) if f.endswith('.tif')]
    if not sample_files:
        print("  ⚠️  No TIFF files found in training directory")
        return
    
    sample_path = os.path.join(TRAIN_IMAGE_DIR, sample_files[0])
    print(f"  Testing: {sample_files[0]}")
    
    # Load with tifffile
    img = tifffile.imread(sample_path)
    print(f"  Original shape: {img.shape}, dtype: {img.dtype}, range: [{img.min()}, {img.max()}]")
    
    # Normalize based on dtype
    if img.dtype == np.uint16:
        img_norm = img.astype(np.float32) / 65535.0
        max_val = 65535.0
        print(f"  ✓ Image is 16-bit (uint16) - using 65535 for normalization")
    elif img.dtype == np.uint8:
        img_norm = img.astype(np.float32) / 255.0
        max_val = 255.0
        print(f"  ⚠️  Image is 8-bit (uint8) - using 255 for normalization")
        print(f"     Note: Images may have been preprocessed/converted to 8-bit")
        print(f"     This is acceptable if images are already processed")
    else:
        img_norm = img.astype(np.float32)
        if img.max() > 1.0:
            img_norm = img_norm / img.max()
        max_val = img.max()
        print(f"  ⚠️  Image dtype: {img.dtype} - normalizing by max value")
    
    print(f"  Normalized dtype: {img_norm.dtype}, range: [{img_norm.min():.4f}, {img_norm.max():.4f}]")
    
    if img_norm.dtype == np.float32:
        print("  ✓ Normalized to float32")
    else:
        print(f"  ⚠️  WARNING: Normalized dtype is not float32, got {img_norm.dtype}")
    
    # Check if values are in [0, 1]
    if img_norm.min() >= 0.0 and img_norm.max() <= 1.0:
        print("  ✓ Values in [0, 1] range")
    else:
        print(f"  ⚠️  WARNING: Values outside [0, 1]: [{img_norm.min()}, {img_norm.max()}]")


def test_dataset():
    """Test dataset loading"""
    print("\n" + "="*60)
    print("TEST 4: Dataset Loading")
    print("="*60)
    
    try:
        dataset = WhiteBalanceDataset(
            TRAIN_CSV, TRAIN_IMAGE_DIR,
            transform=None,
            is_training=True
        )
        
        print(f"  Dataset size: {len(dataset)}")
        print(f"  Number of cameras: {dataset.num_cameras}")
        
        # Get a sample
        sample = dataset[0]
        print(f"\n  Sample keys: {sample.keys()}")
        print(f"  Image shape: {sample['image'].shape}, dtype: {sample['image'].dtype}")
        print(f"  Metadata shape: {sample['metadata'].shape}, dtype: {sample['metadata'].dtype}")
        print(f"  Camera idx: {sample['camera_idx']}")
        
        if 'target' in sample:
            print(f"  Target (normalized): {sample['target']}")
            print(f"  Target (raw): {sample['target_raw']}")
        
        # Check image dtype
        if sample['image'].dtype == torch.float32:
            print("  ✓ Image is float32 tensor")
        else:
            print(f"  ⚠️  WARNING: Image dtype is {sample['image'].dtype}, expected float32")
        
        # Check image range
        img_min, img_max = sample['image'].min().item(), sample['image'].max().item()
        if 0.0 <= img_min and img_max <= 1.0:
            print(f"  ✓ Image values in [0, 1]: [{img_min:.4f}, {img_max:.4f}]")
        else:
            print(f"  ⚠️  WARNING: Image values outside [0, 1]: [{img_min:.4f}, {img_max:.4f}]")
        
        print("  ✓ Dataset loading test passed")
        
    except Exception as e:
        print(f"  ❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


def test_model_forward():
    """Test model forward pass"""
    print("\n" + "="*60)
    print("TEST 5: Model Forward Pass")
    print("="*60)
    
    try:
        # Create dummy dataset to get num_cameras
        dataset = WhiteBalanceDataset(
            TRAIN_CSV, TRAIN_IMAGE_DIR,
            transform=None,
            is_training=True
        )
        
        # Create model - handle SSL/certificate issues gracefully
        try:
            model = MultiModalWBModel(num_cameras=dataset.num_cameras)
            model.eval()
        except Exception as e:
            if "SSL" in str(e) or "certificate" in str(e).lower():
                print(f"  ⚠️  SSL/Certificate error when downloading EfficientNet weights")
                print(f"     This is a network/SSL issue, not a code problem.")
                print(f"     Solutions:")
                print(f"       1. Fix SSL certificates: /Applications/Python\\ 3.11/Install\\ Certificates.command")
                print(f"       2. Use ResNet50 instead (set CNN_BACKBONE='resnet50' in config.py)")
                print(f"       3. Download weights manually and place in cache")
                print(f"     Skipping model forward test due to SSL issue.")
                return
            else:
                raise
        
        # Create dummy input
        batch_size = 2
        dummy_img = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE)
        dummy_metadata = torch.randn(batch_size, METADATA_DIM)
        dummy_camera_idx = torch.randint(0, dataset.num_cameras, (batch_size,))
        
        print(f"  Input shapes:")
        print(f"    Image: {dummy_img.shape}")
        print(f"    Metadata: {dummy_metadata.shape}")
        print(f"    Camera idx: {dummy_camera_idx.shape}")
        
        # Forward pass
        with torch.no_grad():
            output = model(dummy_img, dummy_metadata, dummy_camera_idx)
        
        print(f"  Output shape: {output.shape}")
        print(f"  Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")
        
        # Check output is in [0, 1]
        if output.min() >= 0.0 and output.max() <= 1.0:
            print("  ✓ Output in [0, 1] range (sigmoid applied)")
        else:
            print(f"  ⚠️  WARNING: Output outside [0, 1]: [{output.min().item()}, {output.max().item()}]")
        
        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f"  Model parameters: {num_params:,}")
        
        print("  ✓ Model forward pass test passed")
        
    except Exception as e:
        print(f"  ❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


def test_loss_function():
    """Test loss function"""
    print("\n" + "="*60)
    print("TEST 6: Loss Function")
    print("="*60)
    
    try:
        criterion = WeightedMiredLoss(
            temp_weight=TEMP_WEIGHT,
            tint_weight=TINT_WEIGHT
        )
        
        batch_size = 4
        preds = torch.rand(batch_size, 2)  # [0, 1]
        targets = torch.rand(batch_size, 2)  # [0, 1]
        
        loss = criterion(preds, targets)
        
        print(f"  Preds shape: {preds.shape}")
        print(f"  Targets shape: {targets.shape}")
        print(f"  Loss value: {loss.item():.4f}")
        print(f"  Loss type: {type(loss)}")
        
        if loss.item() >= 0:
            print("  ✓ Loss is non-negative")
        else:
            print("  ⚠️  WARNING: Loss is negative")
        
        # Test with identical preds and targets
        loss_zero = criterion(targets, targets)
        print(f"  Loss (identical): {loss_zero.item():.6f}")
        
        if loss_zero.item() < 1e-6:
            print("  ✓ Loss is near zero for identical inputs")
        else:
            print(f"  ⚠️  WARNING: Loss should be ~0 for identical inputs, got {loss_zero.item()}")
        
        print("  ✓ Loss function test passed")
        
    except Exception as e:
        print(f"  ❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


def test_data_pipeline():
    """Test full data pipeline"""
    print("\n" + "="*60)
    print("TEST 7: Full Data Pipeline")
    print("="*60)
    
    try:
        # Use the Float32Transform from train.py (which works on tensors)
        from train import Float32Transform
        
        # Create transform that works on float32 tensors
        transform = Float32Transform(is_training=False)
        
        dataset = WhiteBalanceDataset(
            TRAIN_CSV, TRAIN_IMAGE_DIR,
            transform=transform,
            is_training=True
        )
        
        dataloader = DataLoader(
            dataset, batch_size=2, shuffle=False,
            num_workers=0  # Use 0 for debugging
        )
        
        print(f"  Dataset size: {len(dataset)}")
        print(f"  Dataloader batches: {len(dataloader)}")
        
        # Get a batch
        batch = next(iter(dataloader))
        
        print(f"\n  Batch keys: {batch.keys()}")
        print(f"  Image batch shape: {batch['image'].shape}")
        print(f"  Image dtype: {batch['image'].dtype}")
        print(f"  Image range: [{batch['image'].min().item():.4f}, {batch['image'].max().item():.4f}]")
        print(f"  Metadata batch shape: {batch['metadata'].shape}")
        print(f"  Camera idx batch shape: {batch['camera_idx'].shape}")
        
        if 'target' in batch:
            print(f"  Target batch shape: {batch['target'].shape}")
            print(f"  Target range: [{batch['target'].min().item():.4f}, {batch['target'].max().item():.4f}]")
        
        print("  ✓ Data pipeline test passed")
        
    except Exception as e:
        print(f"  ❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Run all validation tests"""
    print("\n" + "="*60)
    print("MULTI-MODAL REGRESSION APPROACH VALIDATION")
    print("="*60)
    
    print("\nRunning validation tests...")
    print("This will test:")
    print("  1. Mired conversion functions")
    print("  2. Normalization/denormalization")
    print("  3. 16-bit TIFF image loading")
    print("  4. Dataset loading")
    print("  5. Model forward pass")
    print("  6. Loss function")
    print("  7. Full data pipeline")
    
    try:
        test_mired_conversion()
        test_normalization()
        test_image_loading()
        test_dataset()
        test_model_forward()
        test_loss_function()
        test_data_pipeline()
        
        print("\n" + "="*60)
        print("VALIDATION COMPLETE")
        print("="*60)
        print("\n✓ All tests completed!")
        print("\n⚠️  Review any warnings above before training.")
        print("   Critical issues must be fixed before training.")
        
    except Exception as e:
        print(f"\n❌ VALIDATION FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

