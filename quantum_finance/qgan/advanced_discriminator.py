"""
Advanced Discriminator with Feature Extraction for v3
"""

import torch
import torch.nn as nn
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


class AdvancedDiscriminator(nn.Module):
    """Advanced discriminator with feature extraction for Feature Matching loss"""
    
    def __init__(self, input_dim: int, hidden_dims: List[int] = [128, 64, 32, 16],
                 dropout_rate: float = 0.3, use_spectral_norm: bool = True):
        """
        Initialize advanced discriminator
        
        Args:
            input_dim: Input dimension
            hidden_dims: List of hidden layer dimensions
            dropout_rate: Dropout rate
            use_spectral_norm: Whether to use spectral normalization
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.use_spectral_norm = use_spectral_norm
        
        # Build feature extraction layers
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            # Linear layer with optional spectral normalization
            if use_spectral_norm:
                linear = nn.utils.spectral_norm(nn.Linear(prev_dim, hidden_dim))
            else:
                linear = nn.Linear(prev_dim, hidden_dim)
            
            layers.append(linear)
            
            # Activation
            layers.append(nn.LeakyReLU(0.2))
            
            # Batch normalization for middle layers
            if i < len(hidden_dims) - 1:
                layers.append(nn.BatchNorm1d(hidden_dim))
                
            # Dropout for regularization (not on last hidden layer)
            if i < len(hidden_dims) - 1:
                layers.append(nn.Dropout(dropout_rate))
            
            prev_dim = hidden_dim
        
        # Feature extraction layers (without final activation)
        self.feature_extractor = nn.Sequential(*layers)
        
        # Final classification layer
        if use_spectral_norm:
            self.classifier = nn.utils.spectral_norm(nn.Linear(hidden_dims[-1], 1))
        else:
            self.classifier = nn.Linear(hidden_dims[-1], 1)
        
        # Initialize weights
        self._initialize_weights()
        
        # Log architecture
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f"Initialized Advanced Discriminator")
        logger.info(f"  Input dim: {input_dim}")
        logger.info(f"  Hidden dims: {hidden_dims}")
        logger.info(f"  Spectral norm: {use_spectral_norm}")
        logger.info(f"  Dropout rate: {dropout_rate}")
        logger.info(f"  Total parameters: {total_params:,}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor
            
        Returns:
            Discriminator output (probability)
        """
        features = self.feature_extractor(x)
        output = self.classifier(features)
        return torch.sigmoid(output)
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features for Feature Matching loss
        
        Args:
            x: Input tensor
            
        Returns:
            Feature tensor
        """
        return self.feature_extractor(x)
    
    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with feature extraction
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (output, features)
        """
        features = self.feature_extractor(x)
        output = self.classifier(features)
        return torch.sigmoid(output), features
    
    def _initialize_weights(self):
        """Initialize weights using Xavier/He initialization"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # He initialization for LeakyReLU
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


class AdvancedFinancialDiscriminator(AdvancedDiscriminator):
    """Advanced discriminator with financial-specific features"""
    
    def __init__(self, input_dim: int, hidden_dims: List[int] = [128, 64, 32, 16],
                 dropout_rate: float = 0.3, use_spectral_norm: bool = True,
                 use_attention: bool = True):
        """
        Initialize with financial-specific enhancements
        
        Args:
            input_dim: Input dimension
            hidden_dims: List of hidden layer dimensions  
            dropout_rate: Dropout rate
            use_spectral_norm: Whether to use spectral normalization
            use_attention: Whether to use attention mechanism
        """
        # Add financial feature extraction layer
        self.use_attention = use_attention
        
        # Initialize base discriminator
        super().__init__(input_dim, hidden_dims, dropout_rate, use_spectral_norm)
        
        # Add attention mechanism if requested
        if use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_dims[0],
                num_heads=4,
                dropout=dropout_rate
            )
            
        # Financial-specific feature extractors
        self.moment_extractor = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 4)  # Mean, std, skew, kurtosis
        )
        
        self.correlation_extractor = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 16)  # Correlation features
        )
        
        logger.info(f"Added financial-specific features")
        logger.info(f"  Attention: {use_attention}")
        logger.info(f"  Moment extraction: 4 features")
        logger.info(f"  Correlation extraction: 16 features")
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features including financial-specific ones"""
        # Base features
        base_features = self.feature_extractor(x)
        
        # Financial features
        moment_features = self.moment_extractor(x)
        corr_features = self.correlation_extractor(x)
        
        # Concatenate all features
        all_features = torch.cat([base_features, moment_features, corr_features], dim=1)
        
        return all_features