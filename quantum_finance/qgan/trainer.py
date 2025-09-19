# quantum_finance/qgan/trainer.py

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Union, Optional, Any
import logging
from tqdm import tqdm
import os
from collections import deque

from .generator import QuantumGenerator
from .discriminator import ClassicalDiscriminator

logger = logging.getLogger(__name__)

class QGANTrainer:
    """
    Enhanced qGAN Trainer with improved stability and performance monitoring.
    
    Features:
    - Adaptive learning rates for quantum vs classical parameters
    - Advanced gradient clipping and regularization
    - Comprehensive training monitoring and diagnostics
    - Automatic hyperparameter adjustment
    """
    
    def __init__(self,
                 generator: QuantumGenerator,
                 discriminator: ClassicalDiscriminator,
                 learning_rate: float = 0.001,
                 beta1: float = 0.9,
                 beta2: float = 0.999,
                 latent_dim: int = 4,
                 output_dir: str = './output'):
        """
        Initialize the enhanced qGAN trainer.
        
        Args:
            generator: Quantum generator instance
            discriminator: Classical discriminator instance
            learning_rate: Base learning rate for optimizers
            beta1: Beta1 parameter for Adam optimizer
            beta2: Beta2 parameter for Adam optimizer
            latent_dim: Dimension of latent space
            output_dir: Directory for saving results
        """
        self.generator = generator
        self.discriminator = discriminator
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.latent_dim = latent_dim
        self.output_dir = output_dir
        self.criterion = nn.BCELoss()
        self.num_params = self.generator.num_params

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Initialize quantum parameters with Xavier/Glorot initialization for better convergence
        # Scale based on circuit depth and number of qubits
        init_scale = 1.0 / np.sqrt(self.num_params)
        self.generator_params = nn.Parameter(
            torch.normal(0, init_scale, size=(self.num_params,))  # Adaptive initialization
        )
        
        # Different learning rates for quantum vs classical parameters
        self.g_optimizer = optim.Adam([
            {
                'params': list(self.generator.post_processor.parameters()),
                'lr': learning_rate,
                'weight_decay': 1e-5  # L2 regularization for classical params
            },
            {
                'params': [self.generator_params],
                'lr': learning_rate * 0.1,  # Lower learning rate for quantum params
                'weight_decay': 0  # No regularization for quantum params
            }
        ], betas=(beta1, beta2))
        
        self.d_optimizer = optim.Adam(
            self.discriminator.model.parameters(),
            lr=learning_rate,
            betas=(beta1, beta2),
            weight_decay=1e-5
        )
        
        self.g_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.g_optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        self.d_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.d_optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        
        self.loss_history = deque(maxlen=100)  # Recent loss history for stability monitoring
        self.gradient_norms = {'generator': [], 'discriminator': []}
        self.quantum_param_evolution = []
        
        # Training state
        self.training_step = 0
        self.best_generator_loss = float('inf')
        self.stability_threshold = 0.01  # For detecting training instability
        
        logger.info(f"Enhanced QGAN Trainer initialized with {self.num_params} quantum parameters")

    def train(self,
              real_data: torch.Tensor,
              batch_size: int = 32,
              epochs: int = 100,
              d_steps: int = 1,
              g_steps: int = 1,
              early_stopping_patience: int = 20,
              validation_data: Optional[torch.Tensor] = None,
              save_interval: int = 10,
              stability_check_interval: int = 50) -> Dict[str, Any]:
        """
        Enhanced training loop with stability monitoring and adaptive adjustments.
        
        Args:
            real_data: Real financial time series data
            batch_size: Training batch size
            epochs: Number of training epochs
            d_steps: Discriminator training steps per iteration
            g_steps: Generator training steps per iteration
            early_stopping_patience: Patience for early stopping
            validation_data: Optional validation data
            save_interval: Interval for saving checkpoints
            stability_check_interval: Interval for stability checks
            
        Returns:
            Comprehensive training results and diagnostics
        """
        # Initialize training history
        history = {
            'generator_losses': [],
            'discriminator_losses': [],
            'validation_losses': [] if validation_data is not None else None,
            'gradient_norms': {'generator': [], 'discriminator': []},
            'learning_rates': {'generator': [], 'discriminator': []},
            'quantum_param_stats': [],
            'training_time': 0,
            'stability_metrics': []
        }
        
        # Early stopping and best model tracking
        best_loss = float('inf')
        best_params = self.generator_params.clone()
        patience_counter = 0
        
        # Training setup
        num_samples = len(real_data)
        num_batches = (num_samples + batch_size - 1) // batch_size
        
        logger.info(f"Starting enhanced qGAN training:")
        logger.info(f"  Samples: {num_samples}, Batches/epoch: {num_batches}")
        logger.info(f"  Quantum parameters: {self.num_params}")
        logger.info(f"  Output dimension: {self.generator.output_dim}")
        
        start_time = time.time()
        
        try:
            for epoch in range(epochs):
                epoch_metrics = self._train_epoch(
                    real_data, batch_size, num_batches, d_steps, g_steps
                )
                
                # Record epoch metrics
                history['generator_losses'].append(epoch_metrics['avg_g_loss'])
                history['discriminator_losses'].append(epoch_metrics['avg_d_loss'])
                history['gradient_norms']['generator'].append(epoch_metrics['g_grad_norm'])
                history['gradient_norms']['discriminator'].append(epoch_metrics['d_grad_norm'])
                
                # Record learning rates
                history['learning_rates']['generator'].append(
                    self.g_optimizer.param_groups[0]['lr']
                )
                history['learning_rates']['discriminator'].append(
                    self.d_optimizer.param_groups[0]['lr']
                )
                
                # Record quantum parameter statistics
                param_stats = self._analyze_quantum_parameters()
                history['quantum_param_stats'].append(param_stats)
                
                # Validation and early stopping
                val_loss = None
                if validation_data is not None:
                    val_loss = self._comprehensive_validation(validation_data, batch_size)
                    history['validation_losses'].append(val_loss)
                    
                    # Early stopping check
                    if val_loss < best_loss:
                        best_loss = val_loss
                        best_params = self.generator_params.clone()
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        
                    if patience_counter >= early_stopping_patience:
                        logger.info(f"Early stopping triggered at epoch {epoch+1}")
                        break
                    
                    # Adaptive learning rate scheduling
                    self.g_scheduler.step(val_loss)
                    self.d_scheduler.step(val_loss)
                else:
                    # Use generator loss for early stopping if no validation data
                    current_loss = epoch_metrics['avg_g_loss']
                    if current_loss < best_loss:
                        best_loss = current_loss
                        best_params = self.generator_params.clone()
                        patience_counter = 0
                    else:
                        patience_counter += 1
                
                # Stability monitoring and intervention
                if (epoch + 1) % stability_check_interval == 0:
                    stability_metrics = self._check_training_stability(history)
                    history['stability_metrics'].append(stability_metrics)
                    
                    if stability_metrics['instability_detected']:
                        logger.warning("Training instability detected - applying interventions")
                        self._apply_stability_interventions()
                
                # Progress logging
                self._log_training_progress(epoch, epochs, epoch_metrics, val_loss)
                
                # Save checkpoints
                if (epoch + 1) % save_interval == 0:
                    self._save_enhanced_checkpoint(epoch + 1, history)

        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
        except Exception as e:
            logger.error(f"Training error: {e}")
            raise
        
        # Finalize training
        total_time = time.time() - start_time
        history['training_time'] = total_time
        
        # Restore best parameters
        self.generator_params = best_params
        
        # Save final results
        self._save_enhanced_checkpoint('final', history)
        self._generate_training_report(history)
        
        logger.info(f"Training completed in {total_time:.2f} seconds")
        
        return {
            'training_history': history,
            'optimal_parameters': best_params.detach(),
            'final_parameters': self.generator_params.detach(),
            'best_loss': best_loss,
            'total_training_time': total_time,
            'quantum_circuit_info': self.generator.get_circuit_info()
        }

    def _train_epoch(self, real_data: torch.Tensor, batch_size: int, 
                    num_batches: int, d_steps: int, g_steps: int) -> Dict[str, float]:
        """
        Train for one epoch with enhanced monitoring.
        
        Args:
            real_data: Training data
            batch_size: Batch size
            num_batches: Number of batches per epoch
            d_steps: Discriminator steps per iteration
            g_steps: Generator steps per iteration
            
        Returns:
            Epoch training metrics
        """
        epoch_g_losses = []
        epoch_d_losses = []
        g_grad_norms = []
        d_grad_norms = []
        
        # Create progress bar
        pbar = tqdm(range(num_batches), desc="Training")
        
        # Shuffle data
        indices = torch.randperm(len(real_data))
        
        for batch_idx in pbar:
            # Get batch
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(real_data))
            batch_indices = indices[start_idx:end_idx]
            real_batch = real_data[batch_indices]
            current_batch_size = len(real_batch)
            
            # Train discriminator
            d_loss, d_grad_norm = self._train_discriminator_enhanced(
                real_batch, current_batch_size, d_steps
            )
            epoch_d_losses.append(d_loss)
            d_grad_norms.append(d_grad_norm)
            
            # Train generator
            g_loss, g_grad_norm = self._train_generator_enhanced(current_batch_size, g_steps)
            epoch_g_losses.append(g_loss)
            g_grad_norms.append(g_grad_norm)
            
            # Update progress bar
            pbar.set_postfix({
                'G_Loss': f"{g_loss:.4f}",
                'D_Loss': f"{d_loss:.4f}",
                'G_Grad': f"{g_grad_norm:.4f}",
                'D_Grad': f"{d_grad_norm:.4f}"
            })
            
            self.training_step += 1
        
        return {
            'avg_g_loss': np.mean(epoch_g_losses),
            'avg_d_loss': np.mean(epoch_d_losses),
            'g_grad_norm': np.mean(g_grad_norms),
            'd_grad_norm': np.mean(d_grad_norms)
        }

    def _train_discriminator_enhanced(self, real_batch: torch.Tensor, 
                                    batch_size: int, steps: int) -> Tuple[float, float]:
        """
        Enhanced discriminator training with gradient monitoring.
        
        Args:
            real_batch: Real data batch
            batch_size: Batch size
            steps: Number of training steps
            
        Returns:
            Average loss and gradient norm
        """
        losses = []
        grad_norms = []
        
        for _ in range(steps):
            self.d_optimizer.zero_grad()
            
            # Train on real data
            real_output = self.discriminator.forward(real_batch)
            real_target = torch.ones_like(real_output) * 0.9  # Label smoothing
            real_loss = self.criterion(real_output, real_target)
            
            # Generate fake data
            with torch.no_grad():
                latent_input = torch.randn(batch_size, self.latent_dim)
                fake_batch = self.generator.forward(latent_input, self.generator_params)
            
            # Train on fake data
            fake_output = self.discriminator.forward(fake_batch)
            fake_target = torch.zeros_like(fake_output) + 0.1  # Label smoothing
            fake_loss = self.criterion(fake_output, fake_target)
            
            # Total discriminator loss
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            
            # Gradient clipping and monitoring
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.discriminator.model.parameters(), max_norm=1.0
            )
            grad_norms.append(grad_norm.item())
            
            self.d_optimizer.step()
            losses.append(d_loss.item())
        
        return np.mean(losses), np.mean(grad_norms)

    def _train_generator_enhanced(self, batch_size: int, steps: int) -> Tuple[float, float]:
        """
        Enhanced generator training with gradient monitoring and regularization.
        
        Args:
            batch_size: Batch size
            steps: Number of training steps
            
        Returns:
            Average loss and gradient norm
        """
        losses = []
        grad_norms = []
        
        for _ in range(steps):
            self.g_optimizer.zero_grad()
            
            # Generate fake data
            latent_input = torch.randn(batch_size, self.latent_dim)
            fake_batch = self.generator.forward(latent_input, self.generator_params)
            
            # Discriminator evaluation
            fake_output = self.discriminator.forward(fake_batch)
            target = torch.ones_like(fake_output)
            
            # Basic adversarial loss
            g_loss = self.criterion(fake_output, target)
            
            # Add regularization for quantum parameters
            quantum_reg = 0.001 * torch.sum(self.generator_params ** 2)
            total_loss = g_loss + quantum_reg
            
            total_loss.backward()
            
            # Enhanced gradient clipping for quantum parameters
            # Different clipping norms for quantum vs classical parameters
            quantum_grad_norm = torch.nn.utils.clip_grad_norm_(
                [self.generator_params], max_norm=0.1
            )
            classical_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.generator.post_processor.parameters(), max_norm=1.0
            )
            
            total_grad_norm = max(quantum_grad_norm.item(), classical_grad_norm.item())
            grad_norms.append(total_grad_norm)
            
            self.g_optimizer.step()
            losses.append(g_loss.item())  # Record only adversarial loss, not regularized
        
        return np.mean(losses), np.mean(grad_norms)

    def _comprehensive_validation(self, validation_data: torch.Tensor, batch_size: int) -> float:
        """
        Comprehensive validation with multiple metrics.
        
        Args:
            validation_data: Validation dataset
            batch_size: Batch size for validation
            
        Returns:
            Composite validation score
        """
        with torch.no_grad():
            # Generate samples for validation
            n_val_samples = min(1000, len(validation_data))
            generated_samples = self.generate_samples(n_val_samples)
            
            # Calculate multiple validation metrics
            real_samples = validation_data[:n_val_samples].numpy()
            
            # 1. Statistical similarity
            mean_diff = abs(np.mean(real_samples) - np.mean(generated_samples))
            std_diff = abs(np.std(real_samples) - np.std(generated_samples))
            
            # 2. Distribution similarity (simplified KL divergence approximation)
            real_hist, _ = np.histogram(real_samples.flatten(), bins=50, density=True)
            gen_hist, _ = np.histogram(generated_samples.flatten(), bins=50, density=True)
            
            # Add small epsilon to avoid log(0)
            epsilon = 1e-8
            real_hist += epsilon
            gen_hist += epsilon
            
            # Normalize
            real_hist /= real_hist.sum()
            gen_hist /= gen_hist.sum()
            
            kl_div = np.sum(real_hist * np.log(real_hist / gen_hist))
            
            # 3. Composite validation score
            composite_score = mean_diff + std_diff + 0.1 * kl_div
            
        return composite_score

    def _analyze_quantum_parameters(self) -> Dict[str, float]:
        """
        Analyze quantum parameter statistics for monitoring.
        
        Returns:
            Dictionary of quantum parameter statistics
        """
        params = self.generator_params.detach()
        
        return {
            'mean': params.mean().item(),
            'std': params.std().item(),
            'min': params.min().item(),
            'max': params.max().item(),
            'l2_norm': torch.norm(params, p=2).item(),
            'gradient_norm': params.grad.norm().item() if params.grad is not None else 0.0
        }

    def _check_training_stability(self, history: Dict) -> Dict[str, Any]:
        """
        Check training stability and detect potential issues.
        
        Args:
            history: Training history
            
        Returns:
            Stability metrics and warnings
        """
        recent_window = 20
        stability_metrics = {'instability_detected': False, 'warnings': []}
        
        if len(history['generator_losses']) >= recent_window:
            recent_g_losses = history['generator_losses'][-recent_window:]
            recent_d_losses = history['discriminator_losses'][-recent_window:]
            
            # Check for loss oscillations
            g_loss_std = np.std(recent_g_losses)
            d_loss_std = np.std(recent_d_losses)
            
            if g_loss_std > self.stability_threshold:
                stability_metrics['warnings'].append('High generator loss variance')
                stability_metrics['instability_detected'] = True
            
            if d_loss_std > self.stability_threshold:
                stability_metrics['warnings'].append('High discriminator loss variance')
                stability_metrics['instability_detected'] = True
            
            # Check for loss divergence
            recent_g_mean = np.mean(recent_g_losses)
            recent_d_mean = np.mean(recent_d_losses)
            
            if recent_g_mean > 5.0 or recent_d_mean > 5.0:
                stability_metrics['warnings'].append('Loss divergence detected')
                stability_metrics['instability_detected'] = True
            
            stability_metrics.update({
                'generator_loss_std': g_loss_std,
                'discriminator_loss_std': d_loss_std,
                'recent_generator_mean': recent_g_mean,
                'recent_discriminator_mean': recent_d_mean
            })
        
        return stability_metrics

    def _apply_stability_interventions(self):
        """Apply interventions when training instability is detected."""
        # Reduce learning rates
        for param_group in self.g_optimizer.param_groups:
            param_group['lr'] *= 0.5
        
        for param_group in self.d_optimizer.param_groups:
            param_group['lr'] *= 0.5
        
        # Reset quantum parameters if they're too large
        if torch.norm(self.generator_params) > 10.0:
            self.generator_params.data = torch.normal(0, 0.01, size=self.generator_params.shape)
            logger.info("Reset quantum parameters due to instability")
        
        logger.info("Applied stability interventions: reduced learning rates")

    def _log_training_progress(self, epoch: int, total_epochs: int, 
                             metrics: Dict[str, float], val_loss: Optional[float]):
        """Log training progress with enhanced information."""
        log_msg = (
            f"Epoch {epoch+1}/{total_epochs}: "
            f"G_Loss={metrics['avg_g_loss']:.6f}, "
            f"D_Loss={metrics['avg_d_loss']:.6f}, "
            f"G_Grad={metrics['g_grad_norm']:.4f}, "
            f"D_Grad={metrics['d_grad_norm']:.4f}"
        )
        
        if val_loss is not None:
            log_msg += f", Val_Loss={val_loss:.6f}"
        
        # Add quantum parameter info
        param_norm = torch.norm(self.generator_params).item()
        log_msg += f", Q_Param_Norm={param_norm:.4f}"
        
        logger.info(log_msg)

    def _save_enhanced_checkpoint(self, epoch, history: Dict):
        """Save enhanced checkpoint with comprehensive state."""
        checkpoint_path = os.path.join(self.output_dir, f'enhanced_qgan_checkpoint_{epoch}.pt')
        
        torch.save({
            'epoch': epoch,
            'generator_params': self.generator_params.detach(),
            'discriminator_state_dict': self.discriminator.model.state_dict(),
            'g_optimizer_state_dict': self.g_optimizer.state_dict(),
            'd_optimizer_state_dict': self.d_optimizer.state_dict(),
            'g_scheduler_state_dict': self.g_scheduler.state_dict(),
            'd_scheduler_state_dict': self.d_scheduler.state_dict(),
            'training_history': history,
            'quantum_circuit_info': self.generator.get_circuit_info(),
            'training_step': self.training_step
        }, checkpoint_path)
        
        logger.info(f"Enhanced checkpoint saved: {checkpoint_path}")

    def _generate_training_report(self, history: Dict):
        """Generate comprehensive training report with visualizations."""
        # Create training plots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Loss curves
        axes[0, 0].plot(history['generator_losses'], label='Generator', alpha=0.8)
        axes[0, 0].plot(history['discriminator_losses'], label='Discriminator', alpha=0.8)
        if history['validation_losses']:
            axes[0, 0].plot(history['validation_losses'], label='Validation', alpha=0.8)
        axes[0, 0].set_title('Training Losses')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Gradient norms
        axes[0, 1].plot(history['gradient_norms']['generator'], label='Generator Grad', alpha=0.8)
        axes[0, 1].plot(history['gradient_norms']['discriminator'], label='Discriminator Grad', alpha=0.8)
        axes[0, 1].set_title('Gradient Norms')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Gradient Norm')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Learning rates
        axes[0, 2].plot(history['learning_rates']['generator'], label='Generator LR', alpha=0.8)
        axes[0, 2].plot(history['learning_rates']['discriminator'], label='Discriminator LR', alpha=0.8)
        axes[0, 2].set_title('Learning Rates')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Learning Rate')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].set_yscale('log')
        
        # Quantum parameter evolution
        if history['quantum_param_stats']:
            param_means = [stats['mean'] for stats in history['quantum_param_stats']]
            param_stds = [stats['std'] for stats in history['quantum_param_stats']]
            param_norms = [stats['l2_norm'] for stats in history['quantum_param_stats']]
            
            axes[1, 0].plot(param_means, label='Mean', alpha=0.8)
            axes[1, 0].plot(param_stds, label='Std', alpha=0.8)
            axes[1, 0].set_title('Quantum Parameter Statistics')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Value')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            axes[1, 1].plot(param_norms, alpha=0.8, color='purple')
            axes[1, 1].set_title('Quantum Parameter L2 Norm')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('L2 Norm')
            axes[1, 1].grid(True, alpha=0.3)
        
        # Stability metrics
        if history['stability_metrics']:
            stability_data = history['stability_metrics']
            if stability_data and 'generator_loss_std' in stability_data[0]:
                g_stds = [m.get('generator_loss_std', 0) for m in stability_data]
                d_stds = [m.get('discriminator_loss_std', 0) for m in stability_data]
                
                axes[1, 2].plot(g_stds, label='Generator Loss Std', alpha=0.8)
                axes[1, 2].plot(d_stds, label='Discriminator Loss Std', alpha=0.8)
                axes[1, 2].axhline(y=self.stability_threshold, color='red', 
                                 linestyle='--', alpha=0.7, label='Stability Threshold')
                axes[1, 2].set_title('Training Stability Metrics')
                axes[1, 2].set_xlabel('Stability Check')
                axes[1, 2].set_ylabel('Loss Standard Deviation')
                axes[1, 2].legend()
                axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'enhanced_training_report.png'), dpi=300)
        plt.close()
        
        logger.info("Enhanced training report generated")

    def generate_samples(self, num_samples: int) -> np.ndarray:
        """
        Generate samples using the trained quantum generator.
        
        Args:
            num_samples: Number of samples to generate
            
        Returns:
            Generated financial time series samples
        """
        with torch.no_grad():
            latent_input = torch.randn(num_samples, self.latent_dim)
            generated = self.generator.forward(latent_input, self.generator_params)
        
        return generated.numpy()

    def load_enhanced_checkpoint(self, checkpoint_path: str):
        """Load enhanced checkpoint with full state restoration."""
        checkpoint = torch.load(checkpoint_path)
        
        self.generator_params = nn.Parameter(checkpoint['generator_params'])
        self.discriminator.model.load_state_dict(checkpoint['discriminator_state_dict'])
        self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
        self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
        
        if 'g_scheduler_state_dict' in checkpoint:
            self.g_scheduler.load_state_dict(checkpoint['g_scheduler_state_dict'])
        if 'd_scheduler_state_dict' in checkpoint:
            self.d_scheduler.load_state_dict(checkpoint['d_scheduler_state_dict'])
        
        if 'training_step' in checkpoint:
            self.training_step = checkpoint['training_step']
        
        logger.info(f"Enhanced checkpoint loaded from {checkpoint_path}")
        
        return checkpoint.get('training_history', {}), checkpoint.get('quantum_circuit_info', {})