"""
Custom loss functions for white balance regression
"""
import torch
import torch.nn as nn


class WeightedMiredLoss(nn.Module):
    """
    Weighted loss function for multi-modal white balance regression.
    Combines L1 loss (MAE) with Log-Cosh loss for smooth convergence.
    
    The loss operates in normalized space (Mired and Tint both in [0, 1])
    but weights them differently based on perceptual importance.
    """
    
    def __init__(self, temp_weight=1.0, tint_weight=1.5, use_logcosh=True):
        super(WeightedMiredLoss, self).__init__()
        self.temp_weight = temp_weight
        self.tint_weight = tint_weight
        self.use_logcosh = use_logcosh
        
        self.l1 = nn.L1Loss(reduction='none')
        
    def log_cosh(self, x):
        """Log-Cosh loss: smooth approximation of L1"""
        return torch.log(torch.cosh(x))
    
    def forward(self, preds, targets):
        """
        Calculate weighted loss
        
        Args:
            preds: [batch, 2] where [:, 0] = normalized_mired, [:, 1] = normalized_tint
            targets: [batch, 2] same format
        
        Returns:
            loss: Scalar loss value
        """
        # Calculate individual component losses
        temp_diff = preds[:, 0] - targets[:, 0]
        tint_diff = preds[:, 1] - targets[:, 1]
        
        if self.use_logcosh:
            loss_mired = self.log_cosh(temp_diff).mean()
            loss_tint = self.log_cosh(tint_diff).mean()
        else:
            loss_mired = self.l1(preds[:, 0], targets[:, 0]).mean()
            loss_tint = self.l1(preds[:, 1], targets[:, 1]).mean()
        
        # Weighted sum
        total_loss = (self.temp_weight * loss_mired) + (self.tint_weight * loss_tint)
        
        return total_loss


class ConsistencyLoss(nn.Module):
    """
    Consistency regularization loss.
    If an image is augmented (e.g., rotated), the predicted WB should be identical.
    This encourages the model to be invariant to geometric transformations.
    """
    
    def __init__(self):
        super(ConsistencyLoss, self).__init__()
        self.mse = nn.MSELoss()
    
    def forward(self, pred_original, pred_augmented):
        """
        Args:
            pred_original: Predictions on original image [B, 2]
            pred_augmented: Predictions on augmented image [B, 2]
        
        Returns:
            consistency_loss: MSE between predictions
        """
        return self.mse(pred_original, pred_augmented)

