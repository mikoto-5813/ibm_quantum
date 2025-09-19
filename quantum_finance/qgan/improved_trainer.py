"""
Improved QGAN Trainer with Tail Risk Focus

This module extends the advanced trainer with tail risk loss functions,
adaptive sampling strategies, and improved learning rate scheduling.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import logging
import time

from .advanced_trainer import AdvancedQGANTrainer
from .tail_risk_loss import TailRiskLoss, ExtremeLoss, calculate_tail_metrics
from .tail_sampler import TailFocusedSampler, AdaptiveTailSampler, create_hybrid_data

logger = logging.getLogger(__name__)


class ImprovedQGANTrainer(AdvancedQGANTrainer):
    """Improved QGAN trainer with tail risk focus and adaptive strategies"""
    
    def __init__(self, generator, discriminator,
                 learning_rate_g: float = 0.0002,
                 learning_rate_d: float = 0.0001,
                 beta1: float = 0.5, beta2: float = 0.999,
                 lambda_gp: float = 10.0,
                 lambda_fm: float = 0.3,  # Reduced from 0.5 for better balance
                 lambda_tail: float = 0.2,  # Reduced from 1.0 to prevent overfitting
                 lambda_extreme: float = 0.1,  # Reduced from 0.5 for stability
                 n_critic: int = 5,
                 tail_percentiles: list = [1, 5, 95, 99],
                 device: Optional[torch.device] = None):
        
        # Initialize parent class
        super().__init__(
            generator, discriminator,
            learning_rate_g, learning_rate_d,
            beta1, beta2, lambda_gp, lambda_fm,
            n_critic, device
        )
        
        # Tail risk parameters
        self.lambda_tail = lambda_tail
        self.lambda_extreme = lambda_extreme
        
        # Initialize tail risk loss functions with adjusted weights
        self.tail_risk_loss = TailRiskLoss(
            percentiles=tail_percentiles,
            weight_var=0.5,  # Reduced from 1.0
            weight_cvar=0.5,  # Reduced from 1.0
            weight_kurtosis=0.2  # Reduced from 0.5
        )
        self.extreme_loss = ExtremeLoss(threshold_percentile=95.0)
        
        # Enhanced learning rate schedulers
        self.scheduler_g = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer_g, mode='min', factor=0.5, patience=5, verbose=True
        )
        self.scheduler_d = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer_d, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        # Additional history tracking for tail metrics
        self.history['tail_risk_loss'] = []
        self.history['extreme_loss'] = []
        self.history['tail_metrics'] = []
        
        logger.info(f"Initialized Improved QGAN Trainer with Tail Risk Focus")
        logger.info(f"  Lambda tail: {lambda_tail}, Lambda extreme: {lambda_extreme}")
        logger.info(f"  Tail percentiles: {tail_percentiles}")
        
    def train_step_with_tail_risk(self, real_data: torch.Tensor, 
                                  batch_size: int,
                                  tail_sampler: Optional[TailFocusedSampler] = None) -> Dict[str, float]:
        """Training step with tail risk loss components"""
        
        # Use tail-focused sampling if available
        if tail_sampler is not None:
            real_batch = tail_sampler.sample_batch(batch_size, return_tensor=True)
            real_batch = real_batch.to(self.device)
        else:
            real_batch = real_data.to(self.device)
        
        # Standard WGAN-GP training for discriminator
        d_losses = []
        gp_losses = []
        
        for _ in range(self.n_critic):
            self.optimizer_d.zero_grad()
            
            # Generate fake data
            latent_dim = getattr(self.generator, 'latent_dim', self.generator.num_qubits)
            noise = torch.randn(batch_size, latent_dim).to(self.device)
            
            if hasattr(self.generator, 'generate'):
                fake_data = self.generator.generate(batch_size, noise.cpu().numpy())
                fake_data = torch.FloatTensor(fake_data).to(self.device)
            else:
                fake_data = self.generator.forward(noise)
            
            fake_data_detached = fake_data.detach()
            
            # Discriminator outputs
            d_real = self.discriminator(real_batch)
            d_fake = self.discriminator(fake_data_detached)
            
            if isinstance(d_real, tuple):
                d_real = d_real[0]
            if isinstance(d_fake, tuple):
                d_fake = d_fake[0]
            
            # Wasserstein loss
            d_loss = -torch.mean(d_real) + torch.mean(d_fake)
            
            # Gradient penalty
            gp = self.gradient_penalty(real_batch, fake_data_detached)
            
            # Total discriminator loss
            d_total_loss = d_loss + self.lambda_gp * gp
            
            d_total_loss.backward()
            self.optimizer_d.step()
            
            d_losses.append(d_loss.item())
            gp_losses.append(gp.item())
        
        # Train generator with enhanced losses
        self.optimizer_g.zero_grad()
        
        # Generate fake data
        noise = torch.randn(batch_size, latent_dim).to(self.device)
        
        if hasattr(self.generator, 'generate'):
            fake_data = self.generator.generate(batch_size, noise.cpu().numpy())
            fake_data = torch.FloatTensor(fake_data).to(self.device)
        else:
            fake_data = self.generator.forward(noise)
        
        # Standard generator loss
        d_fake = self.discriminator(fake_data)
        if isinstance(d_fake, tuple):
            d_fake = d_fake[0]
        g_loss = -torch.mean(d_fake)
        
        # Feature matching loss
        fm_loss = self.feature_matching_loss(real_batch, fake_data)
        
        # Tail risk loss
        tail_risk_losses = self.tail_risk_loss(real_batch, fake_data)
        tail_loss = tail_risk_losses['total']
        
        # Extreme value loss
        extreme_loss = self.extreme_loss(real_batch, fake_data)
        
        # Total generator loss with all components
        g_total_loss = (g_loss + 
                       self.lambda_fm * fm_loss + 
                       self.lambda_tail * tail_loss +
                       self.lambda_extreme * extreme_loss)
        
        # Backward pass
        g_total_loss.backward()
        
        # Update generator parameters (including quantum parameters)
        if hasattr(self.generator, 'current_params'):
            self._update_quantum_parameters()
        
        self.optimizer_g.step()
        
        return {
            'g_loss': g_total_loss.item(),
            'd_loss': np.mean(d_losses),
            'gp_loss': np.mean(gp_losses),
            'fm_loss': fm_loss.item(),
            'tail_risk_loss': tail_loss.item(),
            'extreme_loss': extreme_loss.item(),
            'var_loss': tail_risk_losses['var_loss'].item(),
            'cvar_loss': tail_risk_losses['cvar_loss'].item(),
            'kurtosis_loss': tail_risk_losses['kurtosis_loss'].item()
        }
    
    def _update_quantum_parameters(self):
        """Update quantum parameters with gradient descent"""
        gen_params = self._get_generator_params()
        quantum_gradients = []
        
        for i, param in enumerate(gen_params):
            if i < len(self.generator.current_params):
                if param.grad is not None:
                    quantum_gradients.append(param.grad.item())
                else:
                    quantum_gradients.append(0.0)
        
        if quantum_gradients and len(quantum_gradients) == len(self.generator.current_params):
            learning_rate = self.optimizer_g.param_groups[0]['lr']
            self.generator.current_params -= learning_rate * np.array(quantum_gradients)
            self.generator.current_params = np.clip(
                self.generator.current_params, -2*np.pi, 2*np.pi
            )
            
            if hasattr(self, '_quantum_params'):
                for i, param in enumerate(self._quantum_params):
                    if i < len(self.generator.current_params):
                        param.data = torch.tensor(
                            self.generator.current_params[i], 
                            dtype=torch.float32
                        )
    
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
        """Enhanced training with tail risk focus and adaptive strategies"""
        
        start_time = time.time()
        
        # Convert to tensor
        real_tensor = torch.FloatTensor(real_data).to(self.device)
        
        # Initialize tail sampler
        if use_tail_sampling:
            if adaptive_sampling:
                tail_sampler = AdaptiveTailSampler(
                    real_data,
                    initial_tail_weight=tail_weight,
                    max_tail_weight=0.5,
                    adaptation_rate=0.01,
                    tail_threshold=95.0,
                    device=self.device
                )
            else:
                tail_sampler = TailFocusedSampler(
                    real_data,
                    tail_weight=tail_weight,
                    tail_threshold=95.0,
                    device=self.device
                )
            
            logger.info(f"Initialized tail sampler: {tail_sampler.get_statistics()}")
        else:
            tail_sampler = None
        
        # Training setup
        num_samples = len(real_tensor)
        num_batches = num_samples // batch_size
        
        best_metrics = {
            'kl': float('inf'), 
            'wasserstein': float('inf'),
            'tail_error': float('inf'),
            'epoch': 0
        }
        
        patience_counter = 0
        
        logger.info(f"Starting Improved QGAN training with tail risk focus")
        logger.info(f"  Targets - KL: {target_kl}, Wasserstein: {target_wasserstein}, Tail Error: {target_tail_error}")
        
        for epoch in range(epochs):
            epoch_losses = {
                'g_loss': [], 'd_loss': [], 'gp_loss': [], 'fm_loss': [],
                'tail_risk_loss': [], 'extreme_loss': [],
                'var_loss': [], 'cvar_loss': [], 'kurtosis_loss': []
            }
            
            # Shuffle data for regular sampling
            indices = torch.randperm(num_samples)
            
            for batch_idx in range(num_batches):
                # Get batch (either tail-focused or regular)
                if tail_sampler is None:
                    start_idx = batch_idx * batch_size
                    end_idx = start_idx + batch_size
                    batch_indices = indices[start_idx:end_idx]
                    batch_data = real_tensor[batch_indices]
                else:
                    batch_data = tail_sampler.sample_batch(batch_size, return_tensor=True)
                
                # Train step with tail risk
                losses = self.train_step_with_tail_risk(batch_data, batch_data.size(0), tail_sampler)
                
                for key, value in losses.items():
                    if key in epoch_losses:
                        epoch_losses[key].append(value)
            
            # Record average losses
            for key, values in epoch_losses.items():
                if values:  # Only record if we have values
                    if key not in self.history:
                        self.history[key] = []
                    self.history[key].append(np.mean(values))
            
            # Evaluation
            if (epoch + 1) % eval_interval == 0:
                eval_metrics = self._evaluate_with_tail_metrics(
                    real_data, evaluator, epoch, epochs
                )
                
                # Update learning rate based on KL divergence
                self.scheduler_g.step(eval_metrics['kl_divergence'])
                self.scheduler_d.step(eval_metrics['kl_divergence'])
                
                # Update best metrics
                if eval_metrics['kl_divergence'] < best_metrics['kl']:
                    best_metrics['kl'] = eval_metrics['kl_divergence']
                    best_metrics['epoch'] = epoch + 1
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if eval_metrics['wasserstein_distance'] < best_metrics['wasserstein']:
                    best_metrics['wasserstein'] = eval_metrics['wasserstein_distance']
                
                if eval_metrics['tail_error'] < best_metrics['tail_error']:
                    best_metrics['tail_error'] = eval_metrics['tail_error']
                
                # Adaptive sampling update
                if adaptive_sampling and isinstance(tail_sampler, AdaptiveTailSampler):
                    tail_sampler.update_tail_weight(
                        eval_metrics['tail_error'], 
                        target_tail_error
                    )
                    logger.info(f"  Tail sampling weight: {tail_sampler.get_current_weight():.3f}")
                
                # Check if all targets are achieved
                if (eval_metrics['kl_divergence'] <= target_kl and 
                    eval_metrics['wasserstein_distance'] <= target_wasserstein and
                    eval_metrics['tail_error'] <= target_tail_error):
                    logger.info("🎉 All target metrics achieved!")
                    break
                
                # Early stopping
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping triggered after {epoch + 1} epochs")
                    break
            
            # Check time constraint
            elapsed_hours = (time.time() - start_time) / 3600
            if elapsed_hours >= max_hours:
                logger.info(f"Reached time limit of {max_hours} hours")
                break
        
        total_time = (time.time() - start_time) / 3600
        logger.info(f"Training completed in {total_time:.2f} hours")
        logger.info(f"Best metrics achieved at epoch {best_metrics['epoch']}")
        
        return self.history, best_metrics
    
    def _evaluate_with_tail_metrics(self, real_data: np.ndarray, 
                                   evaluator, epoch: int, total_epochs: int) -> Dict[str, float]:
        """Comprehensive evaluation including tail risk metrics"""
        
        n_eval_samples = min(1000, len(real_data))
        
        # Generate samples
        if hasattr(self.generator, 'generate'):
            fake_samples = self.generator.generate(n_eval_samples)
        else:
            noise = torch.randn(n_eval_samples, self.generator.latent_dim)
            fake_samples = self.generator.forward(noise).detach().cpu().numpy()
        
        eval_real = real_data[:n_eval_samples]
        
        # Standard metrics
        kl_div = evaluator.calculate_kl_divergence(eval_real, fake_samples)
        wasserstein = evaluator.calculate_wasserstein_distance(eval_real, fake_samples)
        
        # Tail risk metrics
        real_tail_metrics = calculate_tail_metrics(torch.FloatTensor(eval_real))
        fake_tail_metrics = calculate_tail_metrics(torch.FloatTensor(fake_samples))
        
        # Calculate tail error
        tail_errors = []
        for key in ['var_5', 'cvar_5', 'kurtosis']:
            if key in real_tail_metrics and key in fake_tail_metrics:
                error = abs(real_tail_metrics[key] - fake_tail_metrics[key]) / (abs(real_tail_metrics[key]) + 1e-8)
                tail_errors.append(error)
        
        tail_error = np.mean(tail_errors) if tail_errors else float('inf')
        
        # Store in history
        self.history['kl_divergence'].append(kl_div)
        self.history['wasserstein_distance'].append(wasserstein)
        self.history['tail_metrics'].append({
            'real': real_tail_metrics,
            'fake': fake_tail_metrics,
            'error': tail_error
        })
        
        # Log results
        logger.info(f"Epoch {epoch + 1}/{total_epochs}:")
        logger.info(f"  Losses - G: {self.history['g_loss'][-1]:.4f}, "
                   f"D: {self.history['d_loss'][-1]:.4f}, "
                   f"Tail: {self.history['tail_risk_loss'][-1]:.4f}")
        logger.info(f"  Metrics - KL: {kl_div:.4f}, Wasserstein: {wasserstein:.4f}, "
                   f"Tail Error: {tail_error:.4f}")
        logger.info(f"  Tail Risk - VaR5: R={real_tail_metrics['var_5']:.4f} F={fake_tail_metrics['var_5']:.4f}, "
                   f"Kurtosis: R={real_tail_metrics['kurtosis']:.4f} F={fake_tail_metrics['kurtosis']:.4f}")
        
        return {
            'kl_divergence': kl_div,
            'wasserstein_distance': wasserstein,
            'tail_error': tail_error,
            'real_tail_metrics': real_tail_metrics,
            'fake_tail_metrics': fake_tail_metrics
        }