"""
Enhanced sampling strategies for qGAN to improve generation quality.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple


class AdaptiveNoiseSampler:
    """
    Adaptive noise injection strategy for better exploration of latent space.
    """
    
    def __init__(self, latent_dim: int, initial_noise: float = 0.1):
        """
        Initialize adaptive noise sampler.
        
        Args:
            latent_dim: Dimension of latent space
            initial_noise: Initial noise level
        """
        self.latent_dim = latent_dim
        self.noise_level = initial_noise
        self.min_noise = 0.01
        self.max_noise = 0.5
        self.adaptation_rate = 0.99
        
    def sample(self, batch_size: int, epoch: Optional[int] = None) -> torch.Tensor:
        """
        Sample from latent space with adaptive noise.
        
        Args:
            batch_size: Number of samples
            epoch: Current epoch for noise scheduling
            
        Returns:
            Latent samples with adaptive noise
        """
        # Base sampling from standard normal
        z = torch.randn(batch_size, self.latent_dim)
        
        # Add adaptive noise
        if epoch is not None:
            # Decay noise over time
            current_noise = max(
                self.min_noise,
                self.noise_level * (self.adaptation_rate ** epoch)
            )
        else:
            current_noise = self.noise_level
            
        # Add structured noise for better exploration
        noise = torch.randn_like(z) * current_noise
        z = z + noise
        
        # Normalize to unit sphere for stability
        z = z / (torch.norm(z, dim=1, keepdim=True) + 1e-8)
        
        return z
    
    def update_noise_level(self, discriminator_accuracy: float):
        """
        Update noise level based on discriminator performance.
        
        Args:
            discriminator_accuracy: Current discriminator accuracy
        """
        # If discriminator is too good, increase noise
        if discriminator_accuracy > 0.8:
            self.noise_level = min(self.max_noise, self.noise_level * 1.1)
        # If discriminator is struggling, decrease noise
        elif discriminator_accuracy < 0.6:
            self.noise_level = max(self.min_noise, self.noise_level * 0.9)


class LatentSpaceMixup:
    """
    Mixup strategy in latent space for smoother generation.
    """
    
    def __init__(self, alpha: float = 0.2):
        """
        Initialize mixup strategy.
        
        Args:
            alpha: Beta distribution parameter for mixup
        """
        self.alpha = alpha
        
    def apply_mixup(self, z: torch.Tensor, mixing_prob: float = 0.5) -> torch.Tensor:
        """
        Apply mixup to latent samples.
        
        Args:
            z: Latent samples
            mixing_prob: Probability of applying mixup
            
        Returns:
            Mixed latent samples
        """
        batch_size = z.size(0)
        
        if torch.rand(1).item() < mixing_prob:
            # Sample lambda from Beta distribution
            lam = torch.from_numpy(
                np.random.beta(self.alpha, self.alpha, size=(batch_size, 1))
            ).float()
            
            # Random permutation for mixing
            index = torch.randperm(batch_size)
            
            # Apply mixup
            z_mixed = lam * z + (1 - lam) * z[index]
            
            return z_mixed
        
        return z


class CurriculumSampler:
    """
    Curriculum learning strategy for progressive training.
    """
    
    def __init__(self, latent_dim: int, num_stages: int = 4):
        """
        Initialize curriculum sampler.
        
        Args:
            latent_dim: Dimension of latent space
            num_stages: Number of curriculum stages
        """
        self.latent_dim = latent_dim
        self.num_stages = num_stages
        self.current_stage = 0
        
    def sample(self, batch_size: int) -> torch.Tensor:
        """
        Sample based on current curriculum stage.
        
        Args:
            batch_size: Number of samples
            
        Returns:
            Curriculum-aware latent samples
        """
        # Start with simpler distributions and gradually increase complexity
        if self.current_stage == 0:
            # Stage 1: Uniform distribution
            z = torch.rand(batch_size, self.latent_dim) * 2 - 1
        elif self.current_stage == 1:
            # Stage 2: Gaussian with small variance
            z = torch.randn(batch_size, self.latent_dim) * 0.5
        elif self.current_stage == 2:
            # Stage 3: Standard Gaussian
            z = torch.randn(batch_size, self.latent_dim)
        else:
            # Stage 4: Mixture of Gaussians
            n_components = 3
            component = torch.randint(0, n_components, (batch_size,))
            z = torch.zeros(batch_size, self.latent_dim)
            
            for i in range(n_components):
                mask = (component == i)
                n_samples = mask.sum()
                if n_samples > 0:
                    mean = torch.randn(self.latent_dim) * 0.5
                    z[mask] = torch.randn(n_samples, self.latent_dim) * 0.7 + mean
        
        return z
    
    def advance_stage(self, performance_metric: float, threshold: float = 0.7):
        """
        Advance to next curriculum stage based on performance.
        
        Args:
            performance_metric: Current performance metric
            threshold: Threshold to advance stage
        """
        if performance_metric > threshold and self.current_stage < self.num_stages - 1:
            self.current_stage += 1
            return True
        return False


class EnhancedLatentSampler:
    """
    Combined enhanced sampling strategy for qGAN.
    """
    
    def __init__(self, latent_dim: int, use_adaptive_noise: bool = True,
                 use_mixup: bool = True, use_curriculum: bool = False):
        """
        Initialize enhanced sampler with multiple strategies.
        
        Args:
            latent_dim: Dimension of latent space
            use_adaptive_noise: Whether to use adaptive noise
            use_mixup: Whether to use mixup
            use_curriculum: Whether to use curriculum learning
        """
        self.latent_dim = latent_dim
        self.use_adaptive_noise = use_adaptive_noise
        self.use_mixup = use_mixup
        self.use_curriculum = use_curriculum
        
        # Initialize strategies
        if use_adaptive_noise:
            self.noise_sampler = AdaptiveNoiseSampler(latent_dim)
        if use_mixup:
            self.mixup = LatentSpaceMixup()
        if use_curriculum:
            self.curriculum = CurriculumSampler(latent_dim)
            
    def sample(self, batch_size: int, epoch: Optional[int] = None,
               discriminator_accuracy: Optional[float] = None) -> torch.Tensor:
        """
        Sample using combined strategies.
        
        Args:
            batch_size: Number of samples
            epoch: Current epoch
            discriminator_accuracy: Current discriminator accuracy
            
        Returns:
            Enhanced latent samples
        """
        # Base sampling
        if self.use_curriculum:
            z = self.curriculum.sample(batch_size)
        elif self.use_adaptive_noise:
            z = self.noise_sampler.sample(batch_size, epoch)
        else:
            z = torch.randn(batch_size, self.latent_dim)
            
        # Apply mixup if enabled
        if self.use_mixup and epoch is not None and epoch > 10:
            z = self.mixup.apply_mixup(z)
            
        # Update adaptive noise if needed
        if self.use_adaptive_noise and discriminator_accuracy is not None:
            self.noise_sampler.update_noise_level(discriminator_accuracy)
            
        return z