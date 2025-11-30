"""
Multi-Modal White Balance Regression Model
Architecture: CNN (EfficientNet) + Metadata MLP + Fusion
"""
import torch
import torch.nn as nn
import torchvision.models as models
from config import (
    CNN_FEATURE_DIM, METADATA_DIM, CAMERA_EMBEDDING_DIM,
    METADATA_HIDDEN_DIM, FUSION_HIDDEN_DIM, CNN_BACKBONE
)


class MultiModalWBModel(nn.Module):
    """
    Multi-Modal Illumination Regression Network (MM-IllumNet)
    
    Architecture:
    1. Visual Path: CNN backbone (EfficientNet-B0) extracts image features
    2. Metadata Path: MLP processes camera settings + camera embeddings
    3. Fusion: Concatenate visual and metadata features
    4. Regression Head: Output normalized [Mired, Tint] in [0, 1]
    """
    
    def __init__(self, num_cameras=100, metadata_dim=None):
        super(MultiModalWBModel, self).__init__()
        
        if metadata_dim is None:
            metadata_dim = METADATA_DIM
        
        # 1. Visual Path: CNN Backbone
        if CNN_BACKBONE == 'efficientnet_b0':
            # Use EfficientNet-B0
            try:
                from efficientnet_pytorch import EfficientNet
                self.cnn = EfficientNet.from_pretrained('efficientnet-b0')
                # Remove classification head - EfficientNet already does global pooling
                self.cnn._fc = nn.Identity()
                cnn_feature_dim = 1280
                # EfficientNet outputs [B, 1280] directly (already pooled and flattened)
                self.use_pooling = False
            except ImportError:
                print("efficientnet_pytorch not found, using ResNet50")
                resnet = models.resnet50(pretrained=True)
                self.cnn = nn.Sequential(*list(resnet.children())[:-1])
                cnn_feature_dim = 2048
                self.use_pooling = True
        elif CNN_BACKBONE == 'resnet50':
            resnet = models.resnet50(pretrained=True)
            self.cnn = nn.Sequential(*list(resnet.children())[:-1])
            cnn_feature_dim = 2048
            self.use_pooling = True
        else:
            # Default: ResNet50
            resnet = models.resnet50(pretrained=True)
            self.cnn = nn.Sequential(*list(resnet.children())[:-1])
            cnn_feature_dim = 2048
            self.use_pooling = True
        
        # Global average pooling (only needed for ResNet, not EfficientNet)
        self.cnn_pool = nn.AdaptiveAvgPool2d(1)
        self.cnn_flatten = nn.Flatten()
        
        # Project CNN features to fixed dimension
        self.cnn_proj = nn.Linear(cnn_feature_dim, CNN_FEATURE_DIM)
        
        # 2. Metadata Path
        # Camera embedding
        self.camera_embedding = nn.Embedding(num_cameras, CAMERA_EMBEDDING_DIM)
        
        # Metadata MLP
        metadata_input_dim = metadata_dim + CAMERA_EMBEDDING_DIM
        self.metadata_mlp = nn.Sequential(
            nn.Linear(metadata_input_dim, METADATA_HIDDEN_DIM * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(METADATA_HIDDEN_DIM * 2, METADATA_HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(METADATA_HIDDEN_DIM, METADATA_HIDDEN_DIM)
        )
        
        # 3. Fusion Layer
        fusion_input_dim = CNN_FEATURE_DIM + METADATA_HIDDEN_DIM
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, FUSION_HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(FUSION_HIDDEN_DIM, FUSION_HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 4. Regression Head
        # Output: [normalized_mired, normalized_tint] in [0, 1]
        self.regressor = nn.Linear(FUSION_HIDDEN_DIM // 2, 2)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, img, metadata, camera_idx):
        """
        Forward pass
        
        Args:
            img: Image tensor [B, 3, H, W]
            metadata: Metadata tensor [B, metadata_dim]
            camera_idx: Camera index tensor [B]
        
        Returns:
            output: Normalized predictions [B, 2] where [0]=Mired, [1]=Tint
        """
        # 1. Visual Path
        vis_feats = self.cnn(img)  # EfficientNet: [B, 1280], ResNet: [B, C, H, W]
        
        # Apply pooling only if needed (ResNet outputs 4D, EfficientNet outputs 2D)
        if self.use_pooling:
            vis_feats = self.cnn_pool(vis_feats)  # [B, C, 1, 1]
            vis_feats = self.cnn_flatten(vis_feats)  # [B, C]
        
        vis_feats = self.cnn_proj(vis_feats)  # [B, CNN_FEATURE_DIM]
        
        # 2. Metadata Path
        cam_emb = self.camera_embedding(camera_idx)  # [B, CAMERA_EMBEDDING_DIM]
        meta_combined = torch.cat([metadata, cam_emb], dim=1)  # [B, metadata_dim + CAMERA_EMBEDDING_DIM]
        meta_feats = self.metadata_mlp(meta_combined)  # [B, METADATA_HIDDEN_DIM]
        
        # 3. Fusion
        fused = torch.cat([vis_feats, meta_feats], dim=1)  # [B, CNN_FEATURE_DIM + METADATA_HIDDEN_DIM]
        fused = self.fusion(fused)  # [B, FUSION_HIDDEN_DIM // 2]
        
        # 4. Regression
        raw_out = self.regressor(fused)  # [B, 2]
        output = self.sigmoid(raw_out)  # [B, 2] in [0, 1]
        
        return output

