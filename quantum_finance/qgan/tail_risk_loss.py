"""
Tail Risk Loss Functions for QGAN

This module implements loss functions specifically designed to capture
tail risk characteristics in financial data generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Dict


class TailRiskLoss(nn.Module):
    """
    Tail Risk Loss for matching extreme value distributions
    between real and generated financial data.
    """
    
    def __init__(self, 
                 percentiles: list = [1, 5, 95, 99],
                 weight_var: float = 1.0,
                 weight_cvar: float = 1.0,
                 weight_kurtosis: float = 0.5):
        """
        Initialize Tail Risk Loss.
        
        Args:
            percentiles: List of percentiles to match (default: [1, 5, 95, 99])
            weight_var: Weight for VaR (Value at Risk) loss
            weight_cvar: Weight for CVaR (Conditional Value at Risk) loss
            weight_kurtosis: Weight for kurtosis matching loss
        """
        super().__init__()
        self.percentiles = percentiles
        self.weight_var = weight_var
        self.weight_cvar = weight_cvar
        self.weight_kurtosis = weight_kurtosis
        
    def forward(self, real_data: torch.Tensor, fake_data: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Calculate tail risk loss between real and fake data.
        
        Args:
            real_data: Real financial data tensor (batch_size, features)
            fake_data: Generated financial data tensor (batch_size, features)
            
        Returns:
            Dictionary containing total loss and individual components
        """
        losses = {}
        
        # VaR Loss - match percentiles
        var_loss = self._var_loss(real_data, fake_data)
        losses['var_loss'] = var_loss
        
        # CVaR Loss - match conditional tail expectations
        cvar_loss = self._cvar_loss(real_data, fake_data)
        losses['cvar_loss'] = cvar_loss
        
        # Kurtosis Loss - match tail heaviness
        kurtosis_loss = self._kurtosis_loss(real_data, fake_data)
        losses['kurtosis_loss'] = kurtosis_loss
        
        # Total weighted loss
        total_loss = (self.weight_var * var_loss + 
                     self.weight_cvar * cvar_loss + 
                     self.weight_kurtosis * kurtosis_loss)
        
        losses['total'] = total_loss
        return losses
    
    def _var_loss(self, real_data: torch.Tensor, fake_data: torch.Tensor) -> torch.Tensor:
        """Calculate Value at Risk (VaR) matching loss."""
        var_loss = 0.0
        
        for percentile in self.percentiles:
            # Calculate percentiles for each feature
            real_var = torch.quantile(real_data, percentile / 100.0, dim=0)
            fake_var = torch.quantile(fake_data, percentile / 100.0, dim=0)
            
            # MSE loss between percentiles
            var_loss += F.mse_loss(fake_var, real_var)
            
        return var_loss / len(self.percentiles)
    
    def _cvar_loss(self, real_data: torch.Tensor, fake_data: torch.Tensor) -> torch.Tensor:
        """Calculate Conditional Value at Risk (CVaR) matching loss."""
        cvar_loss = 0.0
        
        # Focus on left tail (losses) and right tail (gains)
        for percentile in [5, 95]:  # 5% for losses, 95% for gains
            # Get threshold
            threshold_real = torch.quantile(real_data, percentile / 100.0, dim=0)
            threshold_fake = torch.quantile(fake_data, percentile / 100.0, dim=0)
            
            if percentile < 50:  # Left tail
                # Get values below threshold
                mask_real = real_data < threshold_real
                mask_fake = fake_data < threshold_fake
            else:  # Right tail
                # Get values above threshold
                mask_real = real_data > threshold_real
                mask_fake = fake_data > threshold_fake
            
            # Calculate conditional expectations
            if mask_real.any():
                cvar_real = real_data[mask_real].mean()
            else:
                cvar_real = threshold_real.mean()
                
            if mask_fake.any():
                cvar_fake = fake_data[mask_fake].mean()
            else:
                cvar_fake = threshold_fake.mean()
            
            # Add to loss
            cvar_loss += F.mse_loss(cvar_fake, cvar_real)
            
        return cvar_loss / 2
    
    def _kurtosis_loss(self, real_data: torch.Tensor, fake_data: torch.Tensor) -> torch.Tensor:
        """Calculate kurtosis matching loss."""
        # Standardize data
        real_std = real_data.std(dim=0, keepdim=True) + 1e-8
        fake_std = fake_data.std(dim=0, keepdim=True) + 1e-8
        
        real_normalized = (real_data - real_data.mean(dim=0, keepdim=True)) / real_std
        fake_normalized = (fake_data - fake_data.mean(dim=0, keepdim=True)) / fake_std
        
        # Calculate fourth moment (kurtosis)
        real_kurtosis = (real_normalized ** 4).mean(dim=0)
        fake_kurtosis = (fake_normalized ** 4).mean(dim=0)
        
        return F.mse_loss(fake_kurtosis, real_kurtosis)


class ExtremeLoss(nn.Module):
    """
    Loss function focused on extreme value theory for financial data.
    """
    
    def __init__(self, threshold_percentile: float = 95.0):
        """
        Initialize Extreme Loss.
        
        Args:
            threshold_percentile: Percentile to define extreme values
        """
        super().__init__()
        self.threshold_percentile = threshold_percentile
        
    def forward(self, real_data: torch.Tensor, fake_data: torch.Tensor) -> torch.Tensor:
        """
        Calculate extreme value matching loss.
        
        Args:
            real_data: Real financial data tensor
            fake_data: Generated financial data tensor
            
        Returns:
            Extreme value matching loss
        """
        # Get thresholds for extreme values
        threshold_low = torch.quantile(real_data, (100 - self.threshold_percentile) / 100, dim=0)
        threshold_high = torch.quantile(real_data, self.threshold_percentile / 100, dim=0)
        
        # Extract extreme values
        extreme_real_low = real_data[real_data < threshold_low]
        extreme_real_high = real_data[real_data > threshold_high]
        
        extreme_fake_low = fake_data[fake_data < threshold_low]
        extreme_fake_high = fake_data[fake_data > threshold_high]
        
        loss = 0.0
        
        # Match the distribution of extreme values
        if len(extreme_real_low) > 0 and len(extreme_fake_low) > 0:
            # Match mean and variance of extreme low values
            loss += F.mse_loss(extreme_fake_low.mean(), extreme_real_low.mean())
            loss += F.mse_loss(extreme_fake_low.var(), extreme_real_low.var())
            
        if len(extreme_real_high) > 0 and len(extreme_fake_high) > 0:
            # Match mean and variance of extreme high values
            loss += F.mse_loss(extreme_fake_high.mean(), extreme_real_high.mean())
            loss += F.mse_loss(extreme_fake_high.var(), extreme_real_high.var())
            
        # Also penalize if the count of extreme values differs significantly
        count_real = (len(extreme_real_low) + len(extreme_real_high)) / len(real_data)
        count_fake = (len(extreme_fake_low) + len(extreme_fake_high)) / len(fake_data)
        loss += F.mse_loss(torch.tensor(count_fake), torch.tensor(count_real))
        
        return loss


def calculate_tail_metrics(data: torch.Tensor, 
                          percentiles: list = [1, 5, 95, 99]) -> Dict[str, float]:
    """
    Calculate comprehensive tail risk metrics for evaluation.
    
    Args:
        data: Financial data tensor
        percentiles: List of percentiles to calculate
        
    Returns:
        Dictionary of tail risk metrics
    """
    metrics = {}
    
    # VaR at different percentiles
    for p in percentiles:
        var = torch.quantile(data, p / 100.0, dim=0).mean().item()
        metrics[f'var_{p}'] = var
        
    # CVaR (Expected Shortfall)
    for p in [5, 95]:
        threshold = torch.quantile(data, p / 100.0, dim=0)
        if p < 50:
            cvar = data[data < threshold].mean().item() if (data < threshold).any() else threshold.mean().item()
            metrics[f'cvar_{p}'] = cvar
        else:
            cvar = data[data > threshold].mean().item() if (data > threshold).any() else threshold.mean().item()
            metrics[f'cvar_{p}'] = cvar
    
    # Kurtosis
    std = data.std(dim=0, keepdim=True) + 1e-8
    normalized = (data - data.mean(dim=0, keepdim=True)) / std
    kurtosis = (normalized ** 4).mean().item()
    metrics['kurtosis'] = kurtosis
    
    # Skewness
    skewness = (normalized ** 3).mean().item()
    metrics['skewness'] = skewness
    
    return metrics