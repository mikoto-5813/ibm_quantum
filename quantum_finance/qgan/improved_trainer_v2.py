"""
Improved QGAN Trainer v2 with Support for Enhanced Circuit Features

This module extends the improved trainer to support the new parameterized
quantum circuits and financial-specific features.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional, Union, Callable
import logging
import time
from collections import deque

from .improved_trainer import ImprovedQGANTrainer
from .tail_risk_loss import TailRiskLoss, ExtremeLoss, calculate_tail_metrics
from .tail_sampler import TailFocusedSampler, AdaptiveTailSampler

logger = logging.getLogger(__name__)


def get_generator_parameters(generator):
    """Extract all trainable parameters from the generator"""
    params = []
    
    # Check if generator has parameters method (nn.Module)
    if hasattr(generator, 'parameters') and callable(generator.parameters):
        params_list = list(generator.parameters())
        if params_list:  # If it returns non-empty list
            return params_list
    
    # For quantum generators, get post_processor parameters
    if hasattr(generator, 'post_processor'):
        params.extend(list(generator.post_processor.parameters()))
    
    # Try to get quantum parameters
    if hasattr(generator, 'get_parameters') and callable(generator.get_parameters):
        try:
            quantum_params = generator.get_parameters()
            if quantum_params:
                params.extend(quantum_params)
        except Exception as e:
            logger.warning(f"Could not get quantum parameters: {e}")
    
    # Also check for current_params attribute (used in AdvancedQuantumGenerator)
    if hasattr(generator, 'current_params') and generator.current_params is not None:
        # Convert numpy array to torch parameter if needed
        if not isinstance(generator.current_params, torch.nn.Parameter):
            param = torch.nn.Parameter(
                torch.tensor(generator.current_params, dtype=torch.float32, requires_grad=True)
            )
            # Store it back for future reference
            generator._quantum_param = param
            params.append(param)
        else:
            params.append(generator.current_params)
    
    return params


class ImprovedQGANTrainerV2(ImprovedQGANTrainer):
    """Enhanced QGAN trainer with support for parameterized circuits"""
    
    def _original_train_step_with_tail_risk(self, real_data, batch_size, tail_sampler):
        """Store reference to parent's train_step_with_tail_risk"""
        return super().train_step_with_tail_risk(real_data, batch_size, tail_sampler)
    
    def __init__(self, generator, discriminator,
                 learning_rate_g: float = 0.0001,  # Lower LR for stability
                 learning_rate_d: float = 0.00005,  # Lower LR for stability
                 beta1: float = 0.5, beta2: float = 0.999,
                 lambda_gp: float = 10.0,
                 lambda_fm: float = 0.2,  # Balanced weight
                 lambda_tail: float = 0.15,  # Reduced tail weight
                 lambda_extreme: float = 0.05,  # Minimal extreme weight
                 lambda_correlation: float = 0.1,  # New: correlation loss
                 n_critic: int = 5,
                 tail_percentiles: list = [1, 5, 95, 99],
                 use_adaptive_weights: bool = True,
                 device: Optional[torch.device] = None):
        
        # Initialize parent class
        super().__init__(
            generator, discriminator,
            learning_rate_g, learning_rate_d,
            beta1, beta2, lambda_gp, lambda_fm,
            lambda_tail, lambda_extreme,
            n_critic, tail_percentiles, device
        )
        
        # Additional parameters for v2
        self.lambda_correlation = lambda_correlation
        self.use_adaptive_weights = use_adaptive_weights
        
        # Adaptive weight tracking
        if use_adaptive_weights:
            self.loss_history = {
                'wasserstein': deque(maxlen=20),
                'feature_matching': deque(maxlen=20),
                'tail_risk': deque(maxlen=20),
                'extreme': deque(maxlen=20),
                'correlation': deque(maxlen=20)
            }
            self.adaptive_weights = {
                'fm': lambda_fm,
                'tail': lambda_tail,
                'extreme': lambda_extreme,
                'correlation': lambda_correlation
            }
        
        # Enhanced optimizers with different strategies
        # Get generator parameters using helper function
        g_params = get_generator_parameters(generator)
        
        if not g_params:
            # Create dummy parameter if no parameters found
            logger.warning("No generator parameters found, creating dummy parameter")
            self.dummy_param = torch.nn.Parameter(torch.zeros(1))
            g_params = [self.dummy_param]
        
        # Store reference to quantum parameters if found
        if hasattr(generator, '_quantum_param'):
            self.quantum_params = generator._quantum_param
        
        self.optimizer_g = optim.AdamW(
            g_params,
            lr=learning_rate_g,
            betas=(beta1, beta2),
            weight_decay=1e-4  # Add weight decay
        )
        
        self.optimizer_d = optim.AdamW(
            discriminator.parameters(),
            lr=learning_rate_d,
            betas=(beta1, beta2),
            weight_decay=1e-4
        )
        
        # Cosine annealing schedulers for smoother learning
        self.scheduler_g = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer_g, T_0=50, T_mult=2, eta_min=1e-6
        )
        self.scheduler_d = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer_d, T_0=50, T_mult=2, eta_min=1e-6
        )
        
        # Additional loss tracking
        self.history['correlation_loss'] = []
        self.history['adaptive_weights'] = []
        
        logger.info(f"Initialized Improved QGAN Trainer v2")
        logger.info(f"  Adaptive weights: {use_adaptive_weights}")
        logger.info(f"  Lambda correlation: {lambda_correlation}")
        
    def compute_correlation_loss(self, real_data: torch.Tensor, 
                               fake_data: torch.Tensor) -> torch.Tensor:
        """Compute loss based on correlation structure matching"""
        # Compute correlation matrices
        real_corr = torch.corrcoef(real_data.T)
        fake_corr = torch.corrcoef(fake_data.T)
        
        # Handle NaN values
        real_corr = torch.nan_to_num(real_corr, nan=0.0)
        fake_corr = torch.nan_to_num(fake_corr, nan=0.0)
        
        # Frobenius norm of difference
        corr_loss = torch.norm(real_corr - fake_corr, p='fro')
        
        return corr_loss
    
    def update_adaptive_weights(self):
        """Update loss weights based on relative magnitudes"""
        if not self.use_adaptive_weights:
            return
            
        # Calculate average losses
        avg_losses = {}
        for key, history in self.loss_history.items():
            if len(history) > 0:
                avg_losses[key] = np.mean(list(history))
        
        if len(avg_losses) < 2:
            return
        
        # Normalize by Wasserstein loss
        if 'wasserstein' in avg_losses and avg_losses['wasserstein'] > 0:
            base_loss = avg_losses['wasserstein']
            
            # Update weights to balance loss contributions
            for key in ['fm', 'tail', 'extreme', 'correlation']:
                if key in ['fm', 'tail', 'extreme', 'correlation']:
                    loss_key = {
                        'fm': 'feature_matching',
                        'tail': 'tail_risk',
                        'extreme': 'extreme',
                        'correlation': 'correlation'
                    }[key]
                    
                    if loss_key in avg_losses and avg_losses[loss_key] > 0:
                        # Adjust weight inversely to loss magnitude
                        ratio = base_loss / avg_losses[loss_key]
                        
                        # Smooth update with momentum
                        old_weight = self.adaptive_weights[key]
                        new_weight = old_weight * 0.9 + ratio * 0.1
                        
                        # Clamp to reasonable range
                        min_weight = 0.01
                        max_weight = 1.0
                        self.adaptive_weights[key] = np.clip(new_weight, min_weight, max_weight)
    
    def train_step_enhanced(self, real_data: torch.Tensor, 
                          batch_size: int,
                          tail_sampler: Optional[TailFocusedSampler] = None) -> Dict[str, float]:
        """Enhanced training step with correlation loss and adaptive weights"""
        
        # Update adaptive weights periodically
        if self.use_adaptive_weights and len(self.history['d_loss']) % 10 == 0:
            self.update_adaptive_weights()
        
        # Get current weights
        if self.use_adaptive_weights:
            lambda_fm = self.adaptive_weights['fm']
            lambda_tail = self.adaptive_weights['tail']
            lambda_extreme = self.adaptive_weights['extreme']
            lambda_correlation = self.adaptive_weights['correlation']
        else:
            lambda_fm = self.lambda_fm
            lambda_tail = self.lambda_tail
            lambda_extreme = self.lambda_extreme
            lambda_correlation = self.lambda_correlation
        
        # Call the original parent method to avoid recursion
        losses = self._original_train_step_with_tail_risk(real_data, batch_size, tail_sampler)
        
        # Add correlation loss computation
        with torch.no_grad():
            # Generate fake data for correlation analysis
            latent_dim = getattr(self.generator, 'latent_dim', self.generator.num_qubits)
            noise = torch.randn(batch_size, latent_dim).to(self.device)
            
            if hasattr(self.generator, 'generate'):
                fake_data = self.generator.generate(batch_size, noise.cpu().numpy())
                fake_data = torch.from_numpy(fake_data).float().to(self.device)
            else:
                # Quantum circuit execution
                params = self.quantum_params.unsqueeze(0).repeat(batch_size, 1)
                fake_data = self.generator.forward(noise, params)
        
        # Compute correlation loss
        corr_loss = self.compute_correlation_loss(real_data[:batch_size], fake_data)
        
        # Update generator with correlation loss
        self.optimizer_g.zero_grad()
        
        # Recompute generator losses with correlation
        noise = torch.randn(batch_size, latent_dim).to(self.device)
        if hasattr(self.generator, 'generate'):
            fake_data = self.generator.generate(batch_size, noise.cpu().numpy())
            fake_data = torch.from_numpy(fake_data).float().to(self.device)
        else:
            params = self.quantum_params.unsqueeze(0).repeat(batch_size, 1)
            fake_data = self.generator.forward(noise, params)
        
        # Generator losses
        d_fake = self.discriminator(fake_data)
        g_loss = -torch.mean(d_fake)
        
        # Add all auxiliary losses
        total_g_loss = g_loss
        
        if lambda_fm > 0:
            fm_loss = losses.get('fm_loss', 0)
            if isinstance(fm_loss, torch.Tensor):
                total_g_loss = total_g_loss + lambda_fm * fm_loss
        
        if lambda_tail > 0:
            tail_loss = losses.get('tail_risk_loss', 0)
            if isinstance(tail_loss, torch.Tensor):
                total_g_loss = total_g_loss + lambda_tail * tail_loss
        
        if lambda_extreme > 0:
            extreme_loss = losses.get('extreme_loss', 0)
            if isinstance(extreme_loss, torch.Tensor):
                total_g_loss = total_g_loss + lambda_extreme * extreme_loss
        
        if lambda_correlation > 0:
            total_g_loss = total_g_loss + lambda_correlation * corr_loss
        
        total_g_loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.generator.parameters() if hasattr(self.generator, 'parameters') else [], max_norm=1.0)
        
        self.optimizer_g.step()
        
        # Update quantum parameters if needed
        if hasattr(self, 'quantum_params'):
            with torch.no_grad():
                self.quantum_params.data.clamp_(-np.pi, np.pi)
        
        # Update schedulers
        self.scheduler_g.step()
        self.scheduler_d.step()
        
        # Track losses
        losses['correlation_loss'] = corr_loss.item()
        
        if self.use_adaptive_weights:
            # Update loss history
            self.loss_history['wasserstein'].append(abs(g_loss.item()))
            if 'fm_loss' in losses:
                self.loss_history['feature_matching'].append(losses['fm_loss'])
            if 'tail_risk_loss' in losses:
                self.loss_history['tail_risk'].append(losses['tail_risk_loss'])
            if 'extreme_loss' in losses:
                self.loss_history['extreme'].append(losses['extreme_loss'])
            self.loss_history['correlation'].append(corr_loss.item())
            
            # Track adaptive weights
            self.history['adaptive_weights'].append(self.adaptive_weights.copy())
        
        # Add current weights to losses for logging
        losses['weights'] = {
            'fm': lambda_fm,
            'tail': lambda_tail,
            'extreme': lambda_extreme,
            'correlation': lambda_correlation
        }
        
        return losses
    
    def train_improved(self, real_data: np.ndarray, epochs: int = 300,
                      batch_size: int = 64, eval_interval: int = 5,
                      max_hours: float = 3.0, evaluator=None,
                      use_tail_sampling: bool = True,
                      tail_weight: float = 0.3,
                      adaptive_sampling: bool = True,
                      early_stopping_patience: int = 15,
                      target_kl: float = 0.05,
                      target_wasserstein: float = 0.1,
                      target_tail_error: float = 0.05):
        """Enhanced training with correlation loss and adaptive weights"""
        
        # Temporarily replace train_step_with_tail_risk with enhanced version
        # Store original method
        original_method = self.train_step_with_tail_risk
        
        # Set enhanced method
        self.train_step_with_tail_risk = self.train_step_enhanced
        
        try:
            # Call parent's train_improved method
            results = super().train_improved(
                real_data=real_data,
                epochs=epochs,
                batch_size=batch_size,
                eval_interval=eval_interval,
                max_hours=max_hours,
                evaluator=evaluator,
                use_tail_sampling=use_tail_sampling,
                tail_weight=tail_weight,
                adaptive_sampling=adaptive_sampling,
                early_stopping_patience=early_stopping_patience,
                target_kl=target_kl,
                target_wasserstein=target_wasserstein,
                target_tail_error=target_tail_error
            )
        finally:
            # Restore original method
            self.train_step_with_tail_risk = original_method
        
        return results