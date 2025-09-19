"""
Improved QUBO formulation for Portfolio Optimization

This module implements enhanced QUBO formulation with better numerical stability,
adaptive penalty parameters, and validation tools.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class ImprovedPortfolioQUBO:
    """
    Enhanced QUBO formulation with improved stability and constraint handling.
    
    Key improvements:
    1. Adaptive penalty parameters based on problem scale
    2. Better discretization scheme
    3. Validation tools for QUBO solutions
    4. Support for warm start from classical solutions
    """
    
    def __init__(self, 
                 returns: np.ndarray, 
                 covariance: np.ndarray, 
                 risk_free_rate: float = 0.02):
        """Initialize with portfolio data."""
        self.returns = returns
        self.covariance = covariance
        self.risk_free_rate = risk_free_rate
        self.num_assets = len(returns)
        
        # Validate inputs
        self._validate_inputs()
        
        # Calculate problem scale for adaptive penalties
        self.return_scale = np.abs(returns).max()
        self.risk_scale = np.sqrt(np.diag(covariance)).max()
        
        logger.info(f"Initialized ImprovedPortfolioQUBO with {self.num_assets} assets")
        logger.info(f"Return scale: {self.return_scale:.4f}, Risk scale: {self.risk_scale:.4f}")
    
    def _validate_inputs(self):
        """Validate input data."""
        if self.covariance.shape != (self.num_assets, self.num_assets):
            raise ValueError(f"Covariance shape mismatch")
        
        # Check positive semi-definite
        eigenvalues = np.linalg.eigvals(self.covariance)
        if np.min(eigenvalues) < -1e-8:
            logger.warning("Covariance matrix is not positive semi-definite")
            # Fix by adding small diagonal term
            self.covariance += np.eye(self.num_assets) * 1e-6
    
    def formulate_mean_variance_qubo(self, 
                                   risk_aversion: float,
                                   discretization_bits: int = 3,
                                   use_log_scale: bool = True) -> Tuple[np.ndarray, Dict]:
        """
        Formulate mean-variance optimization as QUBO with improved scaling.
        
        Args:
            risk_aversion: Risk aversion parameter (λ)
            discretization_bits: Number of bits per asset
            use_log_scale: Use logarithmic discretization for better resolution
            
        Returns:
            Tuple of (QUBO matrix, metadata dict)
        """
        num_vars = self.num_assets * discretization_bits
        Q = np.zeros((num_vars, num_vars))
        
        # Improved discretization scheme
        if use_log_scale:
            # Logarithmic scale for better resolution at lower weights
            bit_weights = np.array([2**(-2*i-1) for i in range(discretization_bits)])
        else:
            # Standard binary discretization
            bit_weights = np.array([2**(-i-1) for i in range(discretization_bits)])
        
        # Normalize bit weights to ensure max weight ≤ 1
        bit_weights = bit_weights / bit_weights.sum() * 0.95  # Leave 5% margin
        
        # Scale factors for numerical stability
        return_scaling = 1.0 / (self.return_scale + 1e-6)
        risk_scaling = 1.0 / (self.risk_scale**2 + 1e-6)
        
        # Linear terms (expected returns)
        for i in range(self.num_assets):
            for k in range(discretization_bits):
                idx = i * discretization_bits + k
                # Negative because we maximize returns (QUBO minimizes)
                Q[idx, idx] -= return_scaling * self.returns[i] * bit_weights[k]
        
        # Quadratic terms (risk)
        for i in range(self.num_assets):
            for j in range(self.num_assets):
                for k1 in range(discretization_bits):
                    for k2 in range(discretization_bits):
                        idx1 = i * discretization_bits + k1
                        idx2 = j * discretization_bits + k2
                        Q[idx1, idx2] += risk_aversion * risk_scaling * \
                                       self.covariance[i, j] * bit_weights[k1] * bit_weights[k2]
        
        metadata = {
            'discretization_bits': discretization_bits,
            'bit_weights': bit_weights,
            'return_scaling': return_scaling,
            'risk_scaling': risk_scaling,
            'use_log_scale': use_log_scale
        }
        
        logger.info(f"QUBO matrix created: {Q.shape}, density: {np.count_nonzero(Q)/Q.size:.2%}")
        
        return Q, metadata
    
    def add_improved_constraints(self, 
                               Q: np.ndarray,
                               constraints: Dict,
                               metadata: Dict,
                               adaptive_penalties: bool = True) -> np.ndarray:
        """
        Add constraints with adaptive penalty parameters.
        
        Args:
            Q: QUBO matrix
            constraints: Constraint dictionary
            metadata: Metadata from QUBO formulation
            adaptive_penalties: Use adaptive penalty scaling
            
        Returns:
            Updated QUBO matrix
        """
        Q = Q.copy()
        bit_weights = metadata['bit_weights']
        discretization_bits = metadata['discretization_bits']
        
        # Calculate adaptive penalty strengths
        if adaptive_penalties:
            # Base penalty on the scale of the objective function
            obj_scale = np.abs(Q).max()
            base_penalty = obj_scale * 10  # Ensure constraints dominate
        else:
            base_penalty = 100.0
        
        # Budget constraint (weights sum to 1)
        if "budget" in constraints:
            target_sum = constraints["budget"].get("target_sum", 1.0)
            penalty = base_penalty * 2.0  # Budget is most important
            
            # Add penalty for (Σw_i - 1)²
            for i in range(self.num_assets):
                for j in range(self.num_assets):
                    for k1 in range(discretization_bits):
                        for k2 in range(discretization_bits):
                            idx1 = i * discretization_bits + k1
                            idx2 = j * discretization_bits + k2
                            Q[idx1, idx2] += penalty * bit_weights[k1] * bit_weights[k2]
            
            # Linear terms
            for i in range(self.num_assets):
                for k in range(discretization_bits):
                    idx = i * discretization_bits + k
                    Q[idx, idx] -= 2 * penalty * target_sum * bit_weights[k]
            
            logger.info(f"Added budget constraint with penalty: {penalty:.2f}")
        
        # Position constraints
        if "position" in constraints:
            min_pos = constraints["position"].get("min_position", 0.0)
            max_pos = constraints["position"].get("max_position", 1.0)
            penalty = base_penalty * 0.5
            
            # For each asset, add soft constraints
            for i in range(self.num_assets):
                asset_bits = range(i * discretization_bits, (i+1) * discretization_bits)
                
                # Penalty for exceeding max position
                if max_pos < 1.0:
                    for k1 in asset_bits:
                        for k2 in asset_bits:
                            w1 = bit_weights[k1 % discretization_bits]
                            w2 = bit_weights[k2 % discretization_bits]
                            if w1 + w2 > max_pos:
                                Q[k1, k2] += penalty * (w1 + w2 - max_pos)
            
            logger.info(f"Added position constraints with penalty: {penalty:.2f}")
        
        # Cardinality constraint (limit number of assets)
        if "cardinality" in constraints:
            max_assets = constraints["cardinality"].get("max_assets", self.num_assets)
            penalty = base_penalty * 0.3
            
            # Add indicator variables for each asset (simplified approach)
            # Penalize having too many assets with non-zero weights
            for i in range(self.num_assets):
                for j in range(i+1, self.num_assets):
                    # Penalize both assets being active
                    for k1 in range(discretization_bits):
                        for k2 in range(discretization_bits):
                            idx1 = i * discretization_bits + k1
                            idx2 = j * discretization_bits + k2
                            if i >= max_assets or j >= max_assets:
                                Q[idx1, idx2] += penalty * 0.1
            
            logger.info(f"Added cardinality constraint with penalty: {penalty:.2f}")
        
        return Q
    
    def validate_qubo_solution(self, 
                             binary_solution: np.ndarray,
                             Q: np.ndarray,
                             metadata: Dict,
                             constraints: Dict) -> Dict:
        """
        Validate a QUBO solution and return diagnostics.
        
        Args:
            binary_solution: Binary solution vector
            Q: QUBO matrix
            metadata: Metadata from formulation
            constraints: Constraints dictionary
            
        Returns:
            Dictionary with validation results
        """
        # Convert to portfolio weights
        weights = self.binary_to_weights_improved(binary_solution, metadata)
        
        # Calculate objective value
        energy = binary_solution @ Q @ binary_solution
        
        # Calculate portfolio metrics
        portfolio_return = weights @ self.returns
        portfolio_variance = weights @ self.covariance @ weights
        portfolio_risk = np.sqrt(portfolio_variance)
        sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_risk if portfolio_risk > 0 else 0
        
        # Check constraints
        constraint_violations = {}
        
        # Budget constraint
        weight_sum = weights.sum()
        budget_violation = abs(weight_sum - 1.0)
        constraint_violations['budget'] = budget_violation
        
        # Position constraints
        if "position" in constraints:
            min_pos = constraints["position"].get("min_position", 0.0)
            max_pos = constraints["position"].get("max_position", 1.0)
            
            position_violations = []
            for i, w in enumerate(weights):
                if w > 1e-6:  # Asset is selected
                    if w < min_pos:
                        position_violations.append(f"Asset {i}: {w:.4f} < {min_pos}")
                    elif w > max_pos:
                        position_violations.append(f"Asset {i}: {w:.4f} > {max_pos}")
            
            constraint_violations['position'] = position_violations
        
        # Cardinality constraint
        if "cardinality" in constraints:
            max_assets = constraints["cardinality"].get("max_assets", self.num_assets)
            active_assets = np.sum(weights > 1e-6)
            cardinality_violation = max(0, active_assets - max_assets)
            constraint_violations['cardinality'] = cardinality_violation
        
        validation_result = {
            'energy': energy,
            'weights': weights,
            'weight_sum': weight_sum,
            'portfolio_return': portfolio_return,
            'portfolio_risk': portfolio_risk,
            'sharpe_ratio': sharpe_ratio,
            'active_assets': np.sum(weights > 1e-6),
            'max_weight': weights.max(),
            'min_weight': weights[weights > 1e-6].min() if np.any(weights > 1e-6) else 0,
            'constraint_violations': constraint_violations,
            'is_valid': budget_violation < 0.01 and len(position_violations) == 0
        }
        
        return validation_result
    
    def binary_to_weights_improved(self, 
                                 binary_solution: np.ndarray,
                                 metadata: Dict) -> np.ndarray:
        """
        Convert binary solution to portfolio weights with improved normalization.
        
        Args:
            binary_solution: Binary solution vector
            metadata: Metadata containing bit weights and discretization info
            
        Returns:
            Portfolio weight vector
        """
        bit_weights = metadata['bit_weights']
        discretization_bits = metadata['discretization_bits']
        
        weights = np.zeros(self.num_assets)
        
        for i in range(self.num_assets):
            asset_bits = binary_solution[i*discretization_bits:(i+1)*discretization_bits]
            weights[i] = np.sum(asset_bits * bit_weights)
        
        # Improved normalization
        weight_sum = weights.sum()
        if weight_sum > 1e-6:
            # Standard normalization
            weights = weights / weight_sum
        else:
            # Fallback to equal weights if all zeros
            logger.warning("All weights are zero, using equal weights")
            weights = np.ones(self.num_assets) / self.num_assets
        
        return weights
    
    def create_warm_start(self, 
                        classical_weights: np.ndarray,
                        metadata: Dict) -> np.ndarray:
        """
        Create initial binary solution from classical portfolio weights.
        
        Args:
            classical_weights: Portfolio weights from classical optimizer
            metadata: Metadata with discretization info
            
        Returns:
            Binary solution vector
        """
        bit_weights = metadata['bit_weights']
        discretization_bits = metadata['discretization_bits']
        num_vars = self.num_assets * discretization_bits
        
        binary_solution = np.zeros(num_vars, dtype=int)
        
        for i in range(self.num_assets):
            if classical_weights[i] > 1e-6:
                # Find best binary representation
                remaining_weight = classical_weights[i]
                for k in range(discretization_bits):
                    if remaining_weight >= bit_weights[k] * 0.8:  # 80% threshold
                        idx = i * discretization_bits + k
                        binary_solution[idx] = 1
                        remaining_weight -= bit_weights[k]
        
        return binary_solution


if __name__ == "__main__":
    # Test improved QUBO formulation
    np.random.seed(42)
    
    # Create test data
    num_assets = 5
    returns = np.array([0.12, 0.10, 0.15, 0.08, 0.11])
    cov = np.array([
        [0.05, 0.01, 0.02, 0.01, 0.01],
        [0.01, 0.04, 0.01, 0.01, 0.02],
        [0.02, 0.01, 0.06, 0.02, 0.01],
        [0.01, 0.01, 0.02, 0.03, 0.01],
        [0.01, 0.02, 0.01, 0.01, 0.04]
    ])
    
    # Initialize improved QUBO
    qubo = ImprovedPortfolioQUBO(returns, cov)
    
    # Formulate QUBO
    Q, metadata = qubo.formulate_mean_variance_qubo(risk_aversion=2.0, discretization_bits=3)
    
    # Add constraints
    constraints = {
        "budget": {"target_sum": 1.0},
        "position": {"min_position": 0.05, "max_position": 0.4},
        "cardinality": {"max_assets": 3}
    }
    
    Q_constrained = qubo.add_improved_constraints(Q, constraints, metadata)
    
    # Test with random solution
    binary_sol = np.random.randint(0, 2, size=num_assets * 3)
    validation = qubo.validate_qubo_solution(binary_sol, Q_constrained, metadata, constraints)
    
    print("Validation results:")
    for key, value in validation.items():
        if key != 'weights':
            print(f"  {key}: {value}")