"""
Advanced QGAN Trainer with WGAN-GP and Feature Matching for v3
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
import time

logger = logging.getLogger(__name__)


class AdvancedQGANTrainer:
    """Advanced QGAN trainer with Feature Matching and Gradient Penalty (WGAN-GP)"""
    
    def __init__(self, generator, discriminator, 
                 learning_rate_g: float = 0.0001,
                 learning_rate_d: float = 0.00005,
                 beta1: float = 0.0, beta2: float = 0.9,
                 lambda_gp: float = 10.0,
                 lambda_fm: float = 0.1,
                 n_critic: int = 5,
                 device: Optional[torch.device] = None):
        
        self.generator = generator
        self.discriminator = discriminator
        self.lambda_gp = lambda_gp
        self.lambda_fm = lambda_fm
        self.n_critic = n_critic
        
        # Device configuration
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Move discriminator to device
        if hasattr(discriminator, 'to'):
            discriminator.to(self.device)
        
        # Optimizers with different betas for WGAN
        self.optimizer_g = optim.Adam(
            self._get_generator_params(), 
            lr=learning_rate_g, 
            betas=(beta1, beta2)
        )
        self.optimizer_d = optim.Adam(
            discriminator.parameters(), 
            lr=learning_rate_d, 
            betas=(beta1, beta2)
        )
        
        # Learning rate schedulers
        self.scheduler_g = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer_g, T_0=50, T_mult=2
        )
        self.scheduler_d = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer_d, T_0=50, T_mult=2
        )
        
        # History tracking
        self.history = {
            'g_loss': [], 'd_loss': [], 'gp_loss': [], 'fm_loss': [],
            'wasserstein_distance': [], 'kl_divergence': []
        }
        
        logger.info(f"Initialized Advanced QGAN Trainer with WGAN-GP")
        logger.info(f"  Lambda GP: {lambda_gp}, Lambda FM: {lambda_fm}")
        logger.info(f"  N-critic: {n_critic}, Device: {self.device}")
    
    def _get_generator_params(self):
        """Get generator parameters for optimization"""
        params = []
        
        # Quantum parameters
        if hasattr(self.generator, 'get_parameters'):
            params.extend(self.generator.get_parameters())
        elif hasattr(self.generator, 'current_params'):
            # Create parameter list from numpy array
            if not hasattr(self, '_quantum_params'):
                # Create persistent parameter objects
                self._quantum_params = []
                for i, p in enumerate(self.generator.current_params):
                    param = torch.nn.Parameter(
                        torch.tensor(p, requires_grad=True, dtype=torch.float32)
                    )
                    self._quantum_params.append(param)
            params.extend(self._quantum_params)
        
        # Classical post-processor parameters
        if hasattr(self.generator, 'post_processor'):
            params.extend(self.generator.post_processor.parameters())
        
        return params
    
    def gradient_penalty(self, real_data, fake_data):
        """Compute gradient penalty for WGAN-GP"""
        batch_size = real_data.size(0)
        
        # Random interpolation
        alpha = torch.rand(batch_size, 1).to(self.device)
        interpolated = alpha * real_data + (1 - alpha) * fake_data
        interpolated.requires_grad_(True)
        
        # Get discriminator output
        d_interpolated = self.discriminator(interpolated)
        if isinstance(d_interpolated, tuple):
            d_interpolated = d_interpolated[0]  # Handle tuple output
        
        # Calculate gradients
        gradients = torch.autograd.grad(
            outputs=d_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Calculate penalty
        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        gradient_penalty = ((gradient_norm - 1) ** 2).mean()
        
        return gradient_penalty
    
    def feature_matching_loss(self, real_data, fake_data):
        """Compute feature matching loss"""
        # Extract features
        if hasattr(self.discriminator, 'extract_features'):
            real_features = self.discriminator.extract_features(real_data)
            fake_features = self.discriminator.extract_features(fake_data)
        else:
            # Use discriminator forward pass as feature extraction
            real_features = self.discriminator(real_data)
            fake_features = self.discriminator(fake_data)
            
            if isinstance(real_features, tuple):
                real_features = real_features[0]
            if isinstance(fake_features, tuple):
                fake_features = fake_features[0]
        
        # L2 distance between feature means
        fm_loss = torch.mean((real_features.mean(0) - fake_features.mean(0)) ** 2)
        
        return fm_loss
    
    def train_step(self, real_data: torch.Tensor, batch_size: int) -> Dict[str, float]:
        """Single training step with WGAN-GP and Feature Matching"""
        real_data = real_data.to(self.device)
        
        # Train discriminator n_critic times
        d_losses = []
        gp_losses = []
        
        for _ in range(self.n_critic):
            self.optimizer_d.zero_grad()
            
            # Generate fake data
            if hasattr(self.generator, 'latent_dim'):
                latent_dim = self.generator.latent_dim
            else:
                latent_dim = self.generator.num_qubits
                
            noise = torch.randn(batch_size, latent_dim).to(self.device)
            
            # Generate samples
            if hasattr(self.generator, 'generate'):
                fake_data = self.generator.generate(batch_size, noise.cpu().numpy())
                fake_data = torch.FloatTensor(fake_data).to(self.device)
            else:
                # Fallback for standard generator
                fake_data = self.generator.forward(noise)
            
            # Ensure fake_data requires grad for GP
            fake_data_detached = fake_data.detach()
            
            # Discriminator outputs
            d_real = self.discriminator(real_data)
            d_fake = self.discriminator(fake_data_detached)
            
            if isinstance(d_real, tuple):
                d_real = d_real[0]
            if isinstance(d_fake, tuple):
                d_fake = d_fake[0]
            
            # Wasserstein loss
            d_loss = -torch.mean(d_real) + torch.mean(d_fake)
            
            # Gradient penalty
            gp = self.gradient_penalty(real_data, fake_data_detached)
            
            # Total discriminator loss
            d_total_loss = d_loss + self.lambda_gp * gp
            
            d_total_loss.backward()
            self.optimizer_d.step()
            
            d_losses.append(d_loss.item())
            gp_losses.append(gp.item())
        
        # Train generator
        self.optimizer_g.zero_grad()
        
        # Generate fake data
        noise = torch.randn(batch_size, latent_dim).to(self.device)
        
        if hasattr(self.generator, 'generate'):
            fake_data = self.generator.generate(batch_size, noise.cpu().numpy())
            fake_data = torch.FloatTensor(fake_data).to(self.device)
        else:
            fake_data = self.generator.forward(noise)
        
        # Generator loss (negative discriminator output for fake data)
        d_fake = self.discriminator(fake_data)
        if isinstance(d_fake, tuple):
            d_fake = d_fake[0]
            
        g_loss = -torch.mean(d_fake)
        
        # Feature matching loss
        fm_loss = self.feature_matching_loss(real_data, fake_data)
        
        # Total generator loss
        g_total_loss = g_loss + self.lambda_fm * fm_loss
        
        # Backward pass for generator
        g_total_loss.backward()
        
        # Update generator parameters if it has quantum parameters
        if hasattr(self.generator, 'current_params'):
            # Get generator parameters list
            gen_params = self._get_generator_params()
            
            # Extract gradients from quantum parameters
            quantum_gradients = []
            for i, param in enumerate(gen_params):
                if i < len(self.generator.current_params):  # Quantum parameters
                    if param.grad is not None:
                        quantum_gradients.append(param.grad.item())
                    else:
                        quantum_gradients.append(0.0)
            
            # Update quantum parameters with gradient descent
            if quantum_gradients and len(quantum_gradients) == len(self.generator.current_params):
                learning_rate = self.optimizer_g.param_groups[0]['lr']
                self.generator.current_params -= learning_rate * np.array(quantum_gradients)
                # Clip parameters to reasonable range
                self.generator.current_params = np.clip(
                    self.generator.current_params, -2*np.pi, 2*np.pi
                )
                
                # Sync back to pytorch parameters
                if hasattr(self, '_quantum_params'):
                    for i, param in enumerate(self._quantum_params):
                        if i < len(self.generator.current_params):
                            param.data = torch.tensor(
                                self.generator.current_params[i], 
                                dtype=torch.float32
                            )
        
        self.optimizer_g.step()
        
        # Update learning rates
        self.scheduler_g.step()
        self.scheduler_d.step()
        
        return {
            'g_loss': g_total_loss.item(),
            'd_loss': np.mean(d_losses),
            'gp_loss': np.mean(gp_losses),
            'fm_loss': fm_loss.item()
        }
    
    def train(self, real_data: np.ndarray, epochs: int = 300, 
              batch_size: int = 64, eval_interval: int = 10,
              max_hours: float = 3.0, evaluator=None):
        """Train QGAN with time constraint"""
        
        start_time = time.time()
        
        # Convert to tensor
        real_tensor = torch.FloatTensor(real_data).to(self.device)
        
        # Create batches
        num_samples = len(real_tensor)
        num_batches = num_samples // batch_size
        
        best_metrics = {'kl': float('inf'), 'wasserstein': float('inf')}
        
        logger.info(f"Starting Advanced QGAN training")
        logger.info(f"  Epochs: {epochs}, Batch size: {batch_size}")
        logger.info(f"  Batches per epoch: {num_batches}")
        logger.info(f"  Max training time: {max_hours} hours")
        
        for epoch in range(epochs):
            epoch_losses = {'g_loss': [], 'd_loss': [], 'gp_loss': [], 'fm_loss': []}
            
            # Shuffle data
            indices = torch.randperm(num_samples)
            
            for batch_idx in range(num_batches):
                # Get batch
                start_idx = batch_idx * batch_size
                end_idx = start_idx + batch_size
                batch_indices = indices[start_idx:end_idx]
                batch_data = real_tensor[batch_indices]
                
                # Train step
                losses = self.train_step(batch_data, batch_data.size(0))
                
                for key, value in losses.items():
                    epoch_losses[key].append(value)
            
            # Record average losses
            for key, values in epoch_losses.items():
                self.history[key].append(np.mean(values))
            
            # Evaluation
            if (epoch + 1) % eval_interval == 0 and evaluator is not None:
                # Generate samples for evaluation
                n_eval_samples = min(1000, len(real_data))
                
                if hasattr(self.generator, 'generate'):
                    fake_samples = self.generator.generate(n_eval_samples)
                else:
                    # Fallback generation
                    noise = torch.randn(n_eval_samples, self.generator.latent_dim)
                    fake_samples = self.generator.forward(noise).detach().cpu().numpy()
                
                # Calculate metrics
                kl_div = evaluator.calculate_kl_divergence(real_data[:n_eval_samples], fake_samples)
                wasserstein = evaluator.calculate_wasserstein_distance(real_data[:n_eval_samples], fake_samples)
                
                self.history['kl_divergence'].append(kl_div)
                self.history['wasserstein_distance'].append(wasserstein)
                
                # Update best metrics
                if kl_div < best_metrics['kl']:
                    best_metrics['kl'] = kl_div
                if wasserstein < best_metrics['wasserstein']:
                    best_metrics['wasserstein'] = wasserstein
                
                logger.info(f"Epoch {epoch+1}/{epochs}:")
                logger.info(f"  Losses - G: {self.history['g_loss'][-1]:.4f}, "
                           f"D: {self.history['d_loss'][-1]:.4f}, "
                           f"GP: {self.history['gp_loss'][-1]:.4f}, "
                           f"FM: {self.history['fm_loss'][-1]:.4f}")
                logger.info(f"  Metrics - KL: {kl_div:.4f}, Wasserstein: {wasserstein:.4f}")
                logger.info(f"  Best - KL: {best_metrics['kl']:.4f}, "
                           f"Wasserstein: {best_metrics['wasserstein']:.4f}")
                
                # Check if targets are achieved
                if kl_div <= 0.05 and wasserstein <= 0.1:
                    logger.info("🎉 Target metrics achieved!")
                    break
            
            # Check time constraint
            elapsed_hours = (time.time() - start_time) / 3600
            if elapsed_hours >= max_hours:
                logger.info(f"Reached time limit of {max_hours} hours")
                break
        
        total_time = (time.time() - start_time) / 3600
        logger.info(f"Training completed in {total_time:.2f} hours")
        
        return self.history, best_metrics