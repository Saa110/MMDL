"""
Dataset class for loading 16-bit TIFF images and metadata
"""
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import tifffile
from torchvision import transforms
from torchvision.transforms import functional as F
import torch.nn.functional as torch_F

from config import METADATA_FEATURES, IMAGE_SIZE, TEMP_MIN, TEMP_MAX, TINT_MIN, TINT_MAX
from utils import normalize_temperature, normalize_tint


class WhiteBalanceDataset(Dataset):
    """
    Dataset for multi-modal white balance regression.
    Handles 16-bit TIFF images and metadata fusion.
    """
    
    def __init__(self, csv_path, image_dir, transform=None, is_training=True):
        """
        Args:
            csv_path: Path to CSV file with metadata
            image_dir: Directory containing TIFF images
            transform: Optional torchvision transforms
            is_training: Whether this is training data (has labels)
        """
        self.df = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.transform = transform
        self.is_training = is_training
        
        # Create camera model mapping
        # Use first 8 characters of UUID as stable camera identifier
        # This is more stable than hash and deterministic across runs
        if 'id_global' in self.df.columns:
            # Extract first 8 chars of UUID as camera identifier
            # This provides a stable mapping that's consistent across runs
            self.df['camera_id'] = self.df['id_global'].apply(
                lambda x: str(x)[:8] if isinstance(x, str) else str(x)[:8]
            )
        else:
            self.df['camera_id'] = 'default'
        
        # Get unique camera IDs and create mapping
        unique_cameras = sorted(self.df['camera_id'].unique())
        self.camera_to_idx = {cam: idx for idx, cam in enumerate(unique_cameras)}
        self.num_cameras = len(unique_cameras)
        
        # Normalize metadata features
        self._normalize_metadata()
        
    def _normalize_metadata(self):
        """Normalize metadata features"""
        # Log transform for ISO and ShutterSpeed
        if 'isoSpeedRating' in self.df.columns:
            self.df['isoSpeedRating_log'] = np.log1p(self.df['isoSpeedRating'])
        if 'shutterSpeed' in self.df.columns:
            self.df['shutterSpeed_log'] = np.log1p(self.df['shutterSpeed'])
        
        # Normalize aperture (already in log scale typically)
        if 'aperture' in self.df.columns:
            self.df['aperture_norm'] = (self.df['aperture'] - self.df['aperture'].mean()) / (self.df['aperture'].std() + 1e-8)
        
        # Normalize focal length
        if 'focalLength' in self.df.columns:
            self.df['focalLength_norm'] = (self.df['focalLength'] - self.df['focalLength'].mean()) / (self.df['focalLength'].std() + 1e-8)
    
    def _load_16bit_tiff(self, image_path):
        """
        Load TIFF image preserving radiometric fidelity.
        CRITICAL: Use tifffile, not OpenCV or PIL for 16-bit images!
        Handles both 8-bit and 16-bit images gracefully.
        """
        try:
            # Use tifffile to preserve data fidelity
            img = tifffile.imread(image_path)
            
            # Handle different image shapes
            if len(img.shape) == 2:  # Grayscale
                img = np.stack([img, img, img], axis=-1)
            elif len(img.shape) == 3 and img.shape[2] > 3:  # RGBA or more channels
                img = img[:, :, :3]  # Take first 3 channels
            
            # Normalize to [0, 1] based on dtype
            if img.dtype == np.uint16:
                # 16-bit image: normalize by 65535
                img = img.astype(np.float32) / 65535.0
            elif img.dtype == np.uint8:
                # 8-bit image: normalize by 255
                # Note: Some images may have been preprocessed to 8-bit
                img = img.astype(np.float32) / 255.0
            else:
                # Other dtype: normalize by max value
                img = img.astype(np.float32)
                if img.max() > 1.0:
                    img = img / img.max()
            
            # Ensure values are in [0, 1]
            img = np.clip(img, 0.0, 1.0)
            
            return img
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            # Return black image as fallback
            return np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        image_filename = f"{row['id_global']}.tif"
        image_path = os.path.join(self.image_dir, image_filename)
        
        if not os.path.exists(image_path):
            # Try alternative naming
            image_filename = row['id_global'] + '.tif'
            image_path = os.path.join(self.image_dir, image_filename)
        
        img = self._load_16bit_tiff(image_path)  # float32 [0, 1], shape (H, W, 3)
        
        # CRITICAL: Preserve float32 precision - don't convert to uint8!
        # Convert numpy array to tensor first (preserves float32)
        img_tensor = torch.from_numpy(img).permute(2, 0, 1)  # (3, H, W) float32
        
        # Apply transforms (augmentation) - use functional transforms on tensors
        if self.transform:
            img = self.transform(img_tensor)
        else:
            # Default: resize and ensure correct format
            from torchvision.transforms import functional as F_func
            img = F_func.resize(img_tensor, (IMAGE_SIZE, IMAGE_SIZE))
            # Already a tensor, no need for ToTensor()
        
        # Extract metadata features in consistent order
        metadata = []
        
        # ISO (log transformed)
        if 'isoSpeedRating_log' in self.df.columns:
            metadata.append(float(row['isoSpeedRating_log']))
        elif 'isoSpeedRating' in self.df.columns:
            metadata.append(float(np.log1p(row['isoSpeedRating'])))
        else:
            metadata.append(0.0)
        
        # Shutter Speed (log transformed)
        if 'shutterSpeed_log' in self.df.columns:
            metadata.append(float(row['shutterSpeed_log']))
        elif 'shutterSpeed' in self.df.columns:
            metadata.append(float(np.log1p(row['shutterSpeed'])))
        else:
            metadata.append(0.0)
        
        # Aperture (normalized)
        if 'aperture_norm' in self.df.columns:
            metadata.append(float(row['aperture_norm']))
        elif 'aperture' in self.df.columns:
            # Normalize on the fly
            mean_apt = self.df['aperture'].mean()
            std_apt = self.df['aperture'].std() + 1e-8
            metadata.append(float((row['aperture'] - mean_apt) / std_apt))
        else:
            metadata.append(0.0)
        
        # Focal Length (normalized)
        if 'focalLength_norm' in self.df.columns:
            metadata.append(float(row['focalLength_norm']))
        elif 'focalLength' in self.df.columns:
            mean_fl = self.df['focalLength'].mean()
            std_fl = self.df['focalLength'].std() + 1e-8
            metadata.append(float((row['focalLength'] - mean_fl) / std_fl))
        else:
            metadata.append(0.0)
        
        # Flash Fired
        if 'flashFired' in self.df.columns:
            metadata.append(float(row['flashFired']))
        else:
            metadata.append(0.0)
        
        # Grayscale
        if 'grayscale' in self.df.columns:
            metadata.append(float(row['grayscale']))
        else:
            metadata.append(0.0)
        
        # As Shot WB: currTemp and currTint (important reference point)
        # Normalize currTemp using Mired transformation (same as target Temperature)
        if 'currTemp' in self.df.columns:
            curr_temp_kelvin = float(row['currTemp'])
            curr_temp_normalized = normalize_temperature(curr_temp_kelvin)
            metadata.append(curr_temp_normalized)
        else:
            metadata.append(0.5)  # Default to middle of range
        
        # Normalize currTint (same as target Tint)
        if 'currTint' in self.df.columns:
            curr_tint = float(row['currTint'])
            curr_tint_normalized = normalize_tint(curr_tint)
            metadata.append(curr_tint_normalized)
        else:
            metadata.append(0.5)  # Default to middle of range
        
        metadata = np.array(metadata, dtype=np.float32)
        
        # Camera embedding index
        camera_id = row['camera_id']
        camera_idx = self.camera_to_idx[camera_id]
        
        # Prepare output
        sample = {
            'image': img,
            'metadata': torch.FloatTensor(metadata),
            'camera_idx': torch.LongTensor([camera_idx])[0],
            'id_global': row['id_global']
        }
        
        # Add labels if training
        if self.is_training:
            # CRITICAL FIX: Use Temperature and Tint as targets, not currTemp/currTint
            # currTemp and currTint are "As Shot WB" input features, not targets!
            if 'Temperature' in row and 'Tint' in row:
                temp_kelvin = float(row['Temperature'])
                tint = float(row['Tint'])
                
                # Normalize targets
                temp_normalized = normalize_temperature(temp_kelvin)
                tint_normalized = normalize_tint(tint)
                
                sample['target'] = torch.FloatTensor([temp_normalized, tint_normalized])
                sample['target_raw'] = torch.FloatTensor([temp_kelvin, tint])  # For evaluation
            else:
                # Fallback if labels not found
                sample['target'] = torch.FloatTensor([0.5, 0.5])
                sample['target_raw'] = torch.FloatTensor([5000.0, 0.0])
        
        return sample

