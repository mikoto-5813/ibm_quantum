"""
Tail-Focused Sampling Strategies for QGAN

This module implements sampling strategies that emphasize tail events
in financial data to improve extreme value modeling.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, Union
import pandas as pd


class TailFocusedSampler:
    """
    Sampler that oversamples extreme events to improve tail risk modeling.
    """
    
    def __init__(self, 
                 data: Union[np.ndarray, torch.Tensor, pd.DataFrame],
                 tail_threshold: float = 95.0,
                 tail_weight: float = 0.3,
                 device: str = 'cpu'):
        """
        Initialize Tail-Focused Sampler.
        
        Args:
            data: Financial data (numpy array, torch tensor, or pandas DataFrame)
            tail_threshold: Percentile to define tail events (default: 95%)
            tail_weight: Proportion of batch to be tail events (default: 30%)
            device: Device for torch tensors
        """
        self.device = device
        self.tail_threshold = tail_threshold
        self.tail_weight = tail_weight
        
        # Convert data to numpy for processing
        if isinstance(data, torch.Tensor):
            self.data = data.cpu().numpy()
        elif isinstance(data, pd.DataFrame):
            self.data = data.values
        else:
            self.data = np.array(data)
            
        # Identify tail events
        self._identify_tail_events()
        
    def _identify_tail_events(self):
        """Identify extreme events in the data."""
        # Calculate absolute values for identifying extremes
        abs_data = np.abs(self.data)
        
        # Calculate threshold for each feature
        if len(self.data.shape) == 2:
            # Multi-feature data
            thresholds = np.percentile(abs_data, self.tail_threshold, axis=0)
            self.tail_mask = np.any(abs_data > thresholds, axis=1)
        else:
            # Single feature data
            threshold = np.percentile(abs_data, self.tail_threshold)
            self.tail_mask = abs_data > threshold
            
        # Create indices for normal and tail events
        self.tail_indices = np.where(self.tail_mask)[0]
        self.normal_indices = np.where(~self.tail_mask)[0]
        
        # Calculate actual tail proportion
        self.actual_tail_proportion = len(self.tail_indices) / len(self.data)
        
    def sample_batch(self, batch_size: int, return_tensor: bool = True) -> Union[np.ndarray, torch.Tensor]:
        """
        Sample a batch with tail-focused strategy.
        
        Args:
            batch_size: Size of the batch to sample
            return_tensor: Whether to return as torch tensor
            
        Returns:
            Sampled batch with emphasis on tail events
        """
        # Calculate number of tail and normal samples
        n_tail = int(batch_size * self.tail_weight)
        n_normal = batch_size - n_tail
        
        # Adjust if we don't have enough tail events
        if n_tail > len(self.tail_indices):
            n_tail = len(self.tail_indices)
            n_normal = batch_size - n_tail
            
        # Sample indices
        if n_tail > 0:
            tail_sample_idx = np.random.choice(self.tail_indices, size=n_tail, replace=True)
        else:
            tail_sample_idx = np.array([], dtype=int)
            
        if n_normal > 0:
            normal_sample_idx = np.random.choice(self.normal_indices, size=n_normal, replace=True)
        else:
            normal_sample_idx = np.array([], dtype=int)
            
        # Combine indices and shuffle
        all_indices = np.concatenate([tail_sample_idx, normal_sample_idx])
        np.random.shuffle(all_indices)
        
        # Get samples
        batch = self.data[all_indices]
        
        if return_tensor:
            return torch.FloatTensor(batch).to(self.device)
        return batch
    
    def get_statistics(self) -> dict:
        """Get statistics about the tail events."""
        return {
            'total_samples': len(self.data),
            'tail_samples': len(self.tail_indices),
            'normal_samples': len(self.normal_indices),
            'tail_proportion': self.actual_tail_proportion,
            'tail_threshold_percentile': self.tail_threshold,
            'sampling_tail_weight': self.tail_weight
        }


class AdaptiveTailSampler(TailFocusedSampler):
    """
    Adaptive sampler that adjusts tail sampling weight based on training progress.
    """
    
    def __init__(self, 
                 data: Union[np.ndarray, torch.Tensor, pd.DataFrame],
                 initial_tail_weight: float = 0.2,
                 max_tail_weight: float = 0.5,
                 adaptation_rate: float = 0.01,
                 **kwargs):
        """
        Initialize Adaptive Tail Sampler.
        
        Args:
            data: Financial data
            initial_tail_weight: Starting tail weight
            max_tail_weight: Maximum tail weight
            adaptation_rate: Rate of adaptation
            **kwargs: Additional arguments for parent class
        """
        super().__init__(data, tail_weight=initial_tail_weight, **kwargs)
        self.initial_tail_weight = initial_tail_weight
        self.max_tail_weight = max_tail_weight
        self.adaptation_rate = adaptation_rate
        self.epoch_count = 0
        
    def update_tail_weight(self, performance_metric: float, target_metric: float):
        """
        Update tail weight based on performance.
        
        Args:
            performance_metric: Current performance (e.g., tail risk error)
            target_metric: Target performance
        """
        self.epoch_count += 1
        
        # If performance is worse than target, increase tail weight
        if performance_metric > target_metric:
            # Increase tail weight proportionally to the error
            error_ratio = (performance_metric - target_metric) / target_metric
            adjustment = min(self.adaptation_rate * error_ratio, 0.1)
            self.tail_weight = min(self.tail_weight + adjustment, self.max_tail_weight)
        else:
            # Slightly decrease tail weight if performing well
            self.tail_weight = max(self.tail_weight - self.adaptation_rate * 0.5, 
                                 self.initial_tail_weight)
            
    def get_current_weight(self) -> float:
        """Get current tail sampling weight."""
        return self.tail_weight


class TailFocusedDataset(Dataset):
    """
    PyTorch Dataset with tail-focused sampling capability.
    """
    
    def __init__(self, 
                 data: Union[np.ndarray, torch.Tensor, pd.DataFrame],
                 tail_sampler: Optional[TailFocusedSampler] = None,
                 transform=None):
        """
        Initialize dataset.
        
        Args:
            data: Financial data
            tail_sampler: Optional tail sampler instance
            transform: Optional data transformation
        """
        if isinstance(data, torch.Tensor):
            self.data = data
        elif isinstance(data, pd.DataFrame):
            self.data = torch.FloatTensor(data.values)
        else:
            self.data = torch.FloatTensor(data)
            
        self.tail_sampler = tail_sampler
        self.transform = transform
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample
    
    def get_tail_focused_batch(self, batch_size: int) -> torch.Tensor:
        """Get a batch using tail-focused sampling."""
        if self.tail_sampler:
            return self.tail_sampler.sample_batch(batch_size, return_tensor=True)
        else:
            # Regular random sampling if no tail sampler
            indices = torch.randint(0, len(self.data), (batch_size,))
            return self.data[indices]


def create_hybrid_data(real_data: np.ndarray, 
                      synthetic_data: np.ndarray,
                      tail_threshold: float = 95.0,
                      blend_ratio: float = 0.3) -> np.ndarray:
    """
    Create hybrid data that preserves tail events from real data.
    
    Args:
        real_data: Real financial data
        synthetic_data: Generated synthetic data
        tail_threshold: Percentile to define tail events
        blend_ratio: Ratio of real data to blend (0-1)
        
    Returns:
        Hybrid data combining real tail events with synthetic data
    """
    # Ensure same shape
    assert real_data.shape == synthetic_data.shape, "Data shapes must match"
    
    # Identify extreme values in real data
    abs_real = np.abs(real_data)
    if len(real_data.shape) == 2:
        thresholds = np.percentile(abs_real, tail_threshold, axis=0)
        extreme_mask = np.any(abs_real > thresholds, axis=1)
    else:
        threshold = np.percentile(abs_real, tail_threshold)
        extreme_mask = abs_real > threshold
    
    # Create hybrid data
    hybrid_data = synthetic_data.copy()
    
    # Replace extreme values with real data
    hybrid_data[extreme_mask] = real_data[extreme_mask]
    
    # Smooth blending for non-extreme values
    if blend_ratio > 0:
        # Create smooth transition using beta distribution
        alpha = np.random.beta(2, 2, size=real_data.shape)
        alpha[extreme_mask] = 1.0  # Always use real data for extremes
        
        # Blend data
        hybrid_data = alpha * real_data + (1 - alpha) * hybrid_data
        
    return hybrid_data