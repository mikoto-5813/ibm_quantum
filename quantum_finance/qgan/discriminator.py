import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
import numpy as np
from typing import List, Union, Dict, Tuple, Optional
import logging
import math

logger = logging.getLogger(__name__)

class FinancialFeatureExtractor(nn.Module):
    """
    A specialized module for extracting features from financial time series data
    - Volatility clustering
    - Nonlinear dependencies
    - Tail risk features
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Convolutional layer for volatility detection
        self.volatility_conv = nn.Conv1d(
            in_channels=input_dim,
            out_channels=hidden_dim // 2,
            kernel_size=5,
            padding=2
        )
        
        # Nonlinear transformation layer (captures the non-Gaussian nature of financial data)
        self.nonlinear_transform = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),  # Bounded activation function to adapt to the range of financial data
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.1)
        )
        
        # Tail risk detection layer
        self.tail_risk_detector = nn.Sequential(
            nn.Linear(2, hidden_dim // 4),  # 2 features: left and right tail means
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 4, hidden_dim // 4)
        )
        
        # Correlation structure extraction
        # Calculate the appropriate number of heads for the input dimension
        num_heads = self._calculate_compatible_heads(input_dim)
        self.correlation_extractor = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        
        # Calculate the output dimension
        self.output_dim = (
            hidden_dim // 2 +  # volatility features
            hidden_dim +       # nonlinear features
            hidden_dim // 4 +  # tail risk features
            input_dim          # correlation features
        )
        
    def _calculate_compatible_heads(self, embed_dim: int) -> int:
        """
        Calculate the maximum number of heads that fit the input dimension
        
        Args:
            embed_dim: Input dimension
            
        Returns:
            int: Maximum number of heads that fit the input dimension
        """
        # Calculate the divisors of the input dimension
        divisors = [i for i in range(1, min(embed_dim + 1, 9)) if embed_dim % i == 0]
        # Limit to 8 heads
        return max(divisors) if divisors else 1
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_length, input_dim) or (batch_size, input_dim)
        Returns:
            enhanced_features: (batch_size, output_dim)
        """
        batch_size = x.size(0)
        
        # Unify the shape of the input
        if len(x.shape) == 2:  # (batch_size, input_dim)
            x = x.unsqueeze(1)  # (batch_size, 1, input_dim)
        
        seq_length = x.size(1)
        
        # 1. Volatility features
        abs_returns = torch.abs(x)
        vol_features = self.volatility_conv(abs_returns.transpose(1, 2))  # (B, H//2, S)
        vol_features = torch.mean(vol_features, dim=2)  # (B, H//2)
        
        # 2. Nonlinear transformation features
        x_flat = x.reshape(batch_size * seq_length, self.input_dim)
        nonlinear_features = self.nonlinear_transform(x_flat)
        nonlinear_features = nonlinear_features.view(batch_size, seq_length, -1)
        nonlinear_features = torch.mean(nonlinear_features, dim=1)  # (B, H)
        
        # 3. Tail risk features
        x_reshaped = x.reshape(batch_size, -1)  # (B, seq_length * input_dim)
        x_sorted, _ = torch.sort(x_reshaped, dim=1)
        tail_size = max(1, x_sorted.size(1) // 20)  # 5%
        
        # Extract and average tail features
        left_tail_mean = x_sorted[:, :tail_size].mean(dim=1, keepdim=True)  # (B, 1)
        right_tail_mean = x_sorted[:, -tail_size:].mean(dim=1, keepdim=True)  # (B, 1)
        tail_input = torch.cat([left_tail_mean, right_tail_mean], dim=1)  # (B, 2)
        tail_features = self.tail_risk_detector(tail_input)  # (B, H//4)
        
        # 4. Correlation structure features
        if seq_length > 1:
            corr_features, _ = self.correlation_extractor(x, x, x)
            corr_features = torch.mean(corr_features, dim=1)  # (B, input_dim)
        else:
            corr_features = x.squeeze(1)  # (B, input_dim)
        
        # Combine
        enhanced_features = torch.cat([
            vol_features,
            nonlinear_features,
            tail_features,
            corr_features
        ], dim=1)
        
        return enhanced_features


class TemporalAttentionModule(nn.Module):
    """
    Temporal attention module that focuses on important time points in the sequence
    """
    
    def __init__(self, input_dim: int, num_heads: int = 8):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        self.norm = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_length, input_dim)
        Returns:
            attended_x: (batch_size, seq_length, input_dim)
        """
        attended_x, attention_weights = self.attention(x, x, x)
        attended_x = self.norm(attended_x + x)  # Residual connection
        attended_x = self.dropout(attended_x)
        return attended_x


class EnhancedFinancialDiscriminator:
    """
    Advanced Discriminator specialized for financial time series data
    
    Key improvements:
    1. Financial feature extraction (volatility, tail risk, correlation)
    2. Consideration of temporal dependencies (LSTM + Attention)
    3. Comprehensive regularization (Spectral Norm, Dropout, BatchNorm, Gradient Penalty)
    4. Advanced loss functions for stable training
    """
    
    def __init__(self, 
                 input_dim: int = 21,
                 sequence_length: int = 20,
                 hidden_dims: List[int] = [128, 64, 32],
                 lstm_hidden_size: int = 64,
                 num_lstm_layers: int = 2,
                 attention_heads: Optional[int] = None,  # Make attention_heads optional
                 dropout_rate: float = 0.3,
                 use_spectral_norm: bool = True,
                 use_gradient_penalty: bool = True):
        """
        Initialization of the financial time series specialized Discriminator
        
        Args:
            input_dim: Input feature number (number of stocks)
            sequence_length: Length of the time series
            hidden_dims: List of hidden layer sizes
            lstm_hidden_size: LSTM hidden layer size
            num_lstm_layers: Number of LSTM layers
            attention_heads: Number of attention heads (automatically calculated if None)
            dropout_rate: Dropout rate
            use_spectral_norm: Use spectral normalization
            use_gradient_penalty: Use
        """
        self.input_dim = input_dim
        self.sequence_length = sequence_length
        self.hidden_dims = hidden_dims
        self.lstm_hidden_size = lstm_hidden_size
        self.num_lstm_layers = num_lstm_layers
        # Calculate the appropriate number of heads for the input dimension
        self.attention_heads = attention_heads if attention_heads is not None else self._calculate_compatible_heads(input_dim)
        self.dropout_rate = dropout_rate
        self.use_spectral_norm = use_spectral_norm
        self.use_gradient_penalty = use_gradient_penalty
        
        # Build the model
        self.model = self._build_enhanced_model()
        
        # Learning-related settings
        self.criterion = nn.BCEWithLogitsLoss()  # More stable
        self.optimizer = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Training statistics
        self.training_stats = {
            'gradient_norms': [],
            'real_scores': [],
            'fake_scores': [],
            'losses': []
        }
        
        logger.info(f"Enhanced Financial Discriminator initialized:")
        logger.info(f"  Input dim: {input_dim}, Sequence length: {sequence_length}")
        logger.info(f"  LSTM: {num_lstm_layers} layers × {lstm_hidden_size} units")
        logger.info(f"  Hidden dims: {hidden_dims}")
        logger.info(f"  Total parameters: {self._count_parameters()}")
    
    def _calculate_compatible_heads(self, embed_dim: int) -> int:
        """
        Calculate the maximum number of heads that fit the input dimension
        
        Args:
            embed_dim: Input dimension
            
        Returns:
            int: Maximum number of heads that fit the input dimension
        """
        # Calculate the divisors of the input dimension
        divisors = [i for i in range(1, min(embed_dim + 1, 9)) if embed_dim % i == 0]
        # Limit to 8 heads
        return max(divisors) if divisors else 1
    
    def _build_enhanced_model(self) -> nn.Module:
        """Build the enhanced Discriminator model"""
        
        class EnhancedDiscriminatorNetwork(nn.Module):
            def __init__(self, parent):
                super().__init__()
                self.parent = parent
                
                # 1. Financial feature extraction module
                self.financial_features = FinancialFeatureExtractor(
                    input_dim=parent.input_dim,
                    hidden_dim=64
                )
                
                # Get the output dimension of the financial features
                self.financial_feature_dim = self.financial_features.output_dim
                
                # 2. Temporal processing module
                self.temporal_lstm = nn.LSTM(
                    input_size=parent.input_dim,
                    hidden_size=parent.lstm_hidden_size,
                    num_layers=parent.num_lstm_layers,
                    batch_first=True,
                    dropout=parent.dropout_rate if parent.num_lstm_layers > 1 else 0,
                    bidirectional=True
                )
                
                # Output size of the bidirectional LSTM
                self.lstm_output_size = parent.lstm_hidden_size * 2
                
                # 3. Attention mechanism
                self.attention = TemporalAttentionModule(
                    input_dim=self.lstm_output_size,
                    num_heads=parent.attention_heads
                )
                
                # 4. Feature fusion layer
                fusion_input_dim = self.financial_feature_dim + self.lstm_output_size
                self.feature_fusion = nn.Sequential(
                    nn.Linear(fusion_input_dim, parent.hidden_dims[0]),
                    nn.BatchNorm1d(parent.hidden_dims[0]),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Dropout(parent.dropout_rate)
                )
                
                # Apply spectral normalization
                if parent.use_spectral_norm:
                    self.feature_fusion[0] = spectral_norm(self.feature_fusion[0])
                
                # 5. Classification layer
                self.classifier = self._build_classifier_layers(parent)
            
            def _build_classifier_layers(self, parent):
                """Build the classification layer"""
                layers = []
                prev_dim = parent.hidden_dims[0]
                
                # Hidden layers
                for i, hidden_dim in enumerate(parent.hidden_dims[1:], 1):
                    linear_layer = nn.Linear(prev_dim, hidden_dim)
                    if parent.use_spectral_norm:
                        linear_layer = spectral_norm(linear_layer)
                    
                    layers.extend([
                        linear_layer,
                        nn.BatchNorm1d(hidden_dim),
                        nn.LeakyReLU(0.2, inplace=True),
                        nn.Dropout(parent.dropout_rate * (0.8 ** i))  # Gradually lower the dropout rate
                    ])
                    prev_dim = hidden_dim
                
                # Output layer
                output_layer = nn.Linear(prev_dim, 1)
                if parent.use_spectral_norm:
                    output_layer = spectral_norm(output_layer)
                layers.append(output_layer)
                
                return nn.Sequential(*layers)
            
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                """
                Args:
                    x: (batch_size, sequence_length, input_dim) or (batch_size, input_dim)
                Returns:
                    logits: (batch_size, 1)
                """
                batch_size = x.size(0)
                
                # Unify the shape of the input
                if len(x.shape) == 2:  # (batch_size, input_dim)
                    x = x.unsqueeze(1)  # (batch_size, 1, input_dim)
                
                # 1. Financial feature extraction
                financial_features = self.financial_features(x)  # (batch_size, financial_feature_dim)
                
                # 2. Temporal feature extraction
                lstm_out, _ = self.temporal_lstm(x)  # (batch_size, seq_length, lstm_hidden_size*2)
                
                # 3. Apply attention mechanism
                attended_out = self.attention(lstm_out)  # (batch_size, seq_length, lstm_hidden_size*2)
                
                # 4. Aggregate temporal features
                temporal_features = torch.mean(attended_out, dim=1)  # (batch_size, lstm_hidden_size*2)
                
                # 5. Feature fusion
                combined_features = torch.cat([financial_features, temporal_features], dim=1)
                fused_features = self.feature_fusion(combined_features)
                
                # 6. Classification
                logits = self.classifier(fused_features)
                
                return logits
        
        return EnhancedDiscriminatorNetwork(self)
    
    def forward(self, input_data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            input_data: Input data
            
        Returns:
            torch.Tensor: Probability of the discrimination result
        """
        logits = self.model(input_data)
        return torch.sigmoid(logits)
    
    def compute_gradient_penalty(self, real_data: torch.Tensor, fake_data: torch.Tensor, lambda_gp: float = 10.0) -> torch.Tensor:
        """
        Calculate the WGAN-GP style gradient penalty
        
        Args:
            real_data: Real data
            fake_data: Generated data
            lambda_gp: Weight of the gradient penalty
            
        Returns:
            gradient_penalty: Gradient penalty
        """
        batch_size = real_data.size(0)
        
        # Generate random interpolation points
        alpha = torch.rand(batch_size, 1, 1, device=self.device)
        if len(real_data.shape) == 2:
            alpha = alpha.squeeze(-1)  # (batch_size, 1)
        
        interpolated = alpha * real_data + (1 - alpha) * fake_data
        interpolated.requires_grad_(True)
        
        # Output of the discriminator at the interpolation points
        d_interpolated = self.model(interpolated)
        
        # Calculate the gradients
        gradients = torch.autograd.grad(
            outputs=d_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # Calculate the L2 norm of the gradients
        gradients = gradients.view(batch_size, -1)
        gradient_penalty = lambda_gp * ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        
        return gradient_penalty
    
    def train_step(self, 
                  real_data: torch.Tensor, 
                  fake_data: torch.Tensor, 
                  optimizer: torch.optim.Optimizer,
                  lambda_gp: float = 10.0,
                  feature_matching_weight: float = 0.1) -> Dict[str, float]:
        """
        Advanced training step
        
        Args:
            real_data: Real data batch
            fake_data: Generated data batch
            optimizer: Optimizer
            lambda_gp: Weight of the gradient penalty
            feature_matching_weight: Weight of the feature matching loss
            
        Returns:
            Dict[str, float]: Training metrics
        """
        self.model.train()
        optimizer.zero_grad()
        
        # Discriminate real data
        real_logits = self.model(real_data)
        real_labels = torch.ones_like(real_logits) * 0.9  # Label smoothing
        real_loss = self.criterion(real_logits, real_labels)
        
        # Discriminate generated data
        fake_logits = self.model(fake_data.detach())  # Disconnect the generator's gradient
        fake_labels = torch.zeros_like(fake_logits) + 0.1  # Label smoothing
        fake_loss = self.criterion(fake_logits, fake_labels)
        
        # Basic adversarial loss
        adversarial_loss = (real_loss + fake_loss) / 2
        
        # Gradient penalty
        gradient_penalty = 0
        if self.use_gradient_penalty:
            gradient_penalty = self.compute_gradient_penalty(real_data, fake_data, lambda_gp)
        
        # Feature matching loss (more stable training)
        feature_matching_loss = 0
        if feature_matching_weight > 0:
            with torch.no_grad():
                real_features = self._extract_features(real_data)
            fake_features = self._extract_features(fake_data)
            feature_matching_loss = F.mse_loss(fake_features, real_features) * feature_matching_weight
        
        # Total loss
        total_loss = adversarial_loss + gradient_penalty + feature_matching_loss
        
        # Backpropagation and update
        total_loss.backward()
        
        # Gradient clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Update statistics
        with torch.no_grad():
            real_acc = ((torch.sigmoid(real_logits) > 0.5).float() == (real_labels > 0.5).float()).float().mean()
            fake_acc = ((torch.sigmoid(fake_logits) > 0.5).float() == (fake_labels > 0.5).float()).float().mean()
            accuracy = (real_acc + fake_acc) / 2
            
            self.training_stats['gradient_norms'].append(grad_norm.item())
            self.training_stats['real_scores'].append(torch.sigmoid(real_logits).mean().item())
            self.training_stats['fake_scores'].append(torch.sigmoid(fake_logits).mean().item())
            self.training_stats['losses'].append(total_loss.item())
        
        return {
            "total_loss": total_loss.item(),
            "adversarial_loss": adversarial_loss.item(),
            "gradient_penalty": gradient_penalty.item() if isinstance(gradient_penalty, torch.Tensor) else gradient_penalty,
            "feature_matching_loss": feature_matching_loss.item() if isinstance(feature_matching_loss, torch.Tensor) else feature_matching_loss,
            "real_loss": real_loss.item(),
            "fake_loss": fake_loss.item(),
            "accuracy": accuracy.item(),
            "real_accuracy": real_acc.item(),
            "fake_accuracy": fake_acc.item(),
            "gradient_norm": grad_norm.item(),
            "real_score_mean": torch.sigmoid(real_logits).mean().item(),
            "fake_score_mean": torch.sigmoid(fake_logits).mean().item()
        }
    
    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract intermediate features (for feature matching)"""
        self.model.eval()
        with torch.no_grad():
            # Extract financial features
            if len(x.shape) == 2:
                x = x.unsqueeze(1)
            
            financial_features = self.model.financial_features(x)
            lstm_out, _ = self.model.temporal_lstm(x)
            attended_out = self.model.attention(lstm_out)
            temporal_features = torch.mean(attended_out, dim=1)
            
            combined_features = torch.cat([financial_features, temporal_features], dim=1)
            return combined_features
    
    def evaluate(self, 
                real_data: torch.Tensor, 
                fake_data: torch.Tensor) -> Dict[str, float]:
        """
        Evaluation mode (no gradient calculation)
        """
        self.model.eval()
        with torch.no_grad():
            # Discriminate real data
            real_logits = self.model(real_data)
            real_probs = torch.sigmoid(real_logits)
            real_labels = torch.ones_like(real_logits)
            real_loss = self.criterion(real_logits, real_labels)
            
            # Discriminate generated data
            fake_logits = self.model(fake_data)
            fake_probs = torch.sigmoid(fake_logits)
            fake_labels = torch.zeros_like(fake_logits)
            fake_loss = self.criterion(fake_logits, fake_labels)
            
            # Calculate accuracy
            real_acc = ((real_probs > 0.5).float() == real_labels).float().mean()
            fake_acc = ((fake_probs > 0.5).float() == fake_labels).float().mean()
            accuracy = (real_acc + fake_acc) / 2
            
            total_loss = (real_loss + fake_loss) / 2
            
        return {
            "loss": total_loss.item(),
            "real_loss": real_loss.item(),
            "fake_loss": fake_loss.item(),
            "accuracy": accuracy.item(),
            "real_accuracy": real_acc.item(),
            "fake_accuracy": fake_acc.item(),
            "real_score_mean": real_probs.mean().item(),
            "fake_score_mean": fake_probs.mean().item(),
            "real_score_std": real_probs.std().item(),
            "fake_score_std": fake_probs.std().item()
        }
    
    def get_training_diagnostics(self) -> Dict[str, any]:
        """Get training diagnostic information"""
        if not self.training_stats['losses']:
            return {"message": "No training data available"}
        
        return {
            "recent_gradient_norm": np.mean(self.training_stats['gradient_norms'][-10:]),
            "recent_loss": np.mean(self.training_stats['losses'][-10:]),
            "loss_stability": np.std(self.training_stats['losses'][-20:]) if len(self.training_stats['losses']) >= 20 else 0,
            "discriminator_balance": abs(np.mean(self.training_stats['real_scores'][-10:]) - 
                                       np.mean(self.training_stats['fake_scores'][-10:])),
            "total_training_steps": len(self.training_stats['losses'])
        }
    
    def _count_parameters(self) -> int:
        """Count the number of parameters"""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def save_model(self, path: str) -> None:
        """Save the model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': {
                'input_dim': self.input_dim,
                'sequence_length': self.sequence_length,
                'hidden_dims': self.hidden_dims,
                'lstm_hidden_size': self.lstm_hidden_size,
                'num_lstm_layers': self.num_lstm_layers,
                'attention_heads': self.attention_heads,
                'dropout_rate': self.dropout_rate,
                'use_spectral_norm': self.use_spectral_norm,
                'use_gradient_penalty': self.use_gradient_penalty
            },
            'training_stats': self.training_stats
        }, path)
        logger.info(f"Enhanced Discriminator saved to {path}")
    
    @classmethod
    def load_model(cls, path: str) -> 'EnhancedFinancialDiscriminator':
        """Load the saved model"""
        checkpoint = torch.load(path, map_location='cpu')
        config = checkpoint['config']
        
        discriminator = cls(**config)
        discriminator.model.load_state_dict(checkpoint['model_state_dict'])
        discriminator.training_stats = checkpoint.get('training_stats', {})
        
        logger.info(f"Enhanced Discriminator loaded from {path}")
        return discriminator


class ClassicalDiscriminator:
    """
    Wrapper class for backward compatibility that uses the enhanced discriminator implementation.
    """
    
    def __init__(self, 
                 input_dim: int = 21, 
                 hidden_dims: List[int] = [128, 64, 32],
                 sequence_length: int = 20):
        """
        Initialize the wrapper with enhanced discriminator implementation.
        
        Args:
            input_dim: Input dimension (number of features)
            hidden_dims: List of hidden layer dimensions
            sequence_length: Length of time series sequences
        """
        # Create the enhanced discriminator instance
        self.enhanced_discriminator = EnhancedFinancialDiscriminator(
            input_dim=input_dim,
            sequence_length=sequence_length,
            hidden_dims=hidden_dims,
            lstm_hidden_size=64,  # Default values for enhanced features
            num_lstm_layers=2,
            attention_heads=8,
            dropout_rate=0.3,
            use_spectral_norm=True,
            use_gradient_penalty=True
        )
        
        # Set up interface attributes
        self.model = self.enhanced_discriminator.model
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.sequence_length = sequence_length
        
        logger.info(f"Classical Discriminator wrapper initialized with Enhanced Financial Discriminator")
        logger.info(f"  Enhanced features: Financial feature extraction, LSTM, Attention, Advanced regularization")
    
    def forward(self, input_data: torch.Tensor) -> torch.Tensor:
        """Forward pass interface"""
        return self.enhanced_discriminator.forward(input_data)
    
    def train_step(self, real_data: torch.Tensor, fake_data: torch.Tensor, 
                  optimizer: torch.optim.Optimizer) -> Dict[str, float]:
        """Training step interface"""
        return self.enhanced_discriminator.train_step(real_data, fake_data, optimizer)
    
    def evaluate(self, real_data: torch.Tensor, fake_data: torch.Tensor) -> Dict[str, float]:
        """Evaluation interface"""
        return self.enhanced_discriminator.evaluate(real_data, fake_data)
    
    def save_model(self, path: str) -> None:
        """Model saving interface"""
        self.enhanced_discriminator.save_model(path)
    
    @classmethod
    def load_model(cls, path: str) -> 'ClassicalDiscriminator':
        """Model loading interface"""
        # Load the enhanced discriminator
        enhanced_disc = EnhancedFinancialDiscriminator.load_model(path)
        
        # Create wrapper instance
        wrapper = cls.__new__(cls)
        wrapper.enhanced_discriminator = enhanced_disc
        wrapper.model = enhanced_disc.model
        wrapper.input_dim = enhanced_disc.input_dim
        wrapper.hidden_dims = enhanced_disc.hidden_dims
        wrapper.sequence_length = enhanced_disc.sequence_length
        
        return wrapper


if __name__ == "__main__":
    # Test code for the enhanced discriminator
    logging.basicConfig(level=logging.INFO)
    
    # Test for the enhanced discriminator
    print("Testing Enhanced Financial Discriminator...")
    
    # Parameter settings
    batch_size, seq_length, input_dim = 32, 20, 21
    
    # Generate sample data
    real_data = torch.randn(batch_size, seq_length, input_dim)
    fake_data = torch.randn(batch_size, seq_length, input_dim)
    
    # Initialize the discriminator
    discriminator = ClassicalDiscriminator(
        input_dim=input_dim,
        sequence_length=seq_length,
        hidden_dims=[128, 64, 32],
        lstm_hidden_size=64,
        num_lstm_layers=2,
        attention_heads=8
    )
    
    print(f"Model parameters: {discriminator._count_parameters():,}")
    
    # Forward pass test
    real_output = discriminator.forward(real_data)
    fake_output = discriminator.forward(fake_data)
    
    print(f"Real output shape: {real_output.shape}")
    print(f"Fake output shape: {fake_output.shape}")
    print(f"Real scores: {real_output.mean().item():.4f} ± {real_output.std().item():.4f}")
    print(f"Fake scores: {fake_output.mean().item():.4f} ± {fake_output.std().item():.4f}")
    
    # Test for the training step
    optimizer = torch.optim.Adam(discriminator.model.parameters(), lr=0.0002)
    
    train_metrics = discriminator.train_step(real_data, fake_data, optimizer)
    print(f"\nTraining metrics:")
    for key, value in train_metrics.items():
        print(f"  {key}: {value:.6f}")
    
    # Test for the evaluation
    eval_metrics = discriminator.evaluate(real_data, fake_data)
    print(f"\nEvaluation metrics:")
    for key, value in eval_metrics.items():
        print(f"  {key}: {value:.6f}")
    
    # Test for backward compatibility
    print(f"\nTesting backward compatibility...")
    classic_discriminator = ClassicalDiscriminator(input_dim=input_dim, hidden_dims=[128, 64, 32])
    classic_output = classic_discriminator.forward(real_data)
    print(f"Classic interface output shape: {classic_output.shape}")
    
    print(f"\nAll tests passed! Enhanced Financial Discriminator is ready for use.")