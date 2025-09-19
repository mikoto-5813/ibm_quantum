"""
Quantum Generative Adversarial Network (qGAN) module for financial time series generation.
"""

from .generator import QuantumGenerator
from .discriminator import ClassicalDiscriminator
from .trainer import QGANTrainer
from .evaluator import QGANEvaluator
from .sampling_strategy import EnhancedLatentSampler, AdaptiveNoiseSampler
from .advanced_generator import AdvancedQuantumGenerator
from .advanced_discriminator import AdvancedDiscriminator, AdvancedFinancialDiscriminator
from .advanced_trainer import AdvancedQGANTrainer
from .improved_trainer import ImprovedQGANTrainer
from .improved_trainer_v2 import ImprovedQGANTrainerV2
from .improved_generator_v2 import ImprovedQuantumGeneratorV2
from .tail_risk_loss import TailRiskLoss, ExtremeLoss, calculate_tail_metrics
from .tail_sampler import TailFocusedSampler, AdaptiveTailSampler, TailFocusedDataset, create_hybrid_data

__all__ = [
    'QuantumGenerator',
    'ClassicalDiscriminator',
    'QGANTrainer',
    'QGANEvaluator',
    'EnhancedLatentSampler',
    'AdaptiveNoiseSampler',
    'AdvancedQuantumGenerator',
    'AdvancedDiscriminator',
    'AdvancedFinancialDiscriminator',
    'AdvancedQGANTrainer',
    'ImprovedQGANTrainer',
    'ImprovedQGANTrainerV2',
    'ImprovedQuantumGeneratorV2',
    'TailRiskLoss',
    'ExtremeLoss',
    'calculate_tail_metrics',
    'TailFocusedSampler',
    'AdaptiveTailSampler',
    'TailFocusedDataset',
    'create_hybrid_data'
]