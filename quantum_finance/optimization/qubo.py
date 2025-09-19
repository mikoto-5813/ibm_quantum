import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)

class PortfolioQUBO:
    """
    Formulate portfolio optimization as QUBO (Quadratic Unconstrained Binary Optimization).
    
    This class implements the conversion of portfolio optimization problems 
    (such as Sharpe ratio maximization) into QUBO matrices for quantum annealing.
    """
    
    def __init__(self, 
                 returns: np.ndarray, 
                 covariance: np.ndarray, 
                 risk_free_rate: float = 0.02):
        """
        Initialize the QUBO problem formulation.
        
        Args:
            returns (np.ndarray): Expected returns for each asset
            covariance (np.ndarray): Covariance matrix of asset returns
            risk_free_rate (float): Risk-free rate (annual)
        """
        self.returns = returns
        self.covariance = covariance
        self.risk_free_rate = risk_free_rate
        self.num_assets = len(returns)
        
        # Verify dimensions
        if self.covariance.shape != (self.num_assets, self.num_assets):
            raise ValueError(f"Covariance matrix shape {self.covariance.shape} does not match " +
                            f"expected shape ({self.num_assets}, {self.num_assets})")
        
        logger.info(f"Initialized PortfolioQUBO with {self.num_assets} assets and risk-free rate {risk_free_rate}")
    
    def formulate_sharpe_ratio_qubo(self, 
                                  risk_aversion: float, 
                                  discretization_level: int = 8) -> np.ndarray:
        """
        Formulate QUBO matrix for Sharpe ratio maximization.
        
        Args:
            risk_aversion (float): Risk aversion parameter
            discretization_level (int): Bit precision for discretization (power of 2)
            
        Returns:
            np.ndarray: QUBO matrix
        """
        logger.info(f"Formulating Sharpe ratio QUBO with {discretization_level}-bit discretization")
        
        # Calculate number of binary variables
        num_bin_vars = self.num_assets * discretization_level
        
        # Initialize QUBO matrix
        Q = np.zeros((num_bin_vars, num_bin_vars))
        
        # Calculate discretization weights
        # Each weight corresponds to the value of a bit position in binary representation
        bit_weights = np.array([2**(-i-1) for i in range(discretization_level)])
        
        # Precompute weight matrices for performance
        weight_i = np.repeat(bit_weights, self.num_assets)
        assets_i = np.tile(np.arange(self.num_assets), discretization_level)
        
        # Calculate return component (linear terms)
        # We want to maximize returns, but QUBO is formulated as a minimization problem,
        # so we use the negative of expected returns
        for i in range(num_bin_vars):
            asset_i = assets_i[i]
            w_i = weight_i[i]
            # Linear term for returns (diagonal elements)
            Q[i, i] -= (self.returns[asset_i] - self.risk_free_rate) * w_i
        
        # Calculate risk component (quadratic terms)
        for i in range(num_bin_vars):
            asset_i = assets_i[i]
            w_i = weight_i[i]
            
            for j in range(num_bin_vars):
                asset_j = assets_i[j]
                w_j = weight_i[j]
                
                # Quadratic term for risk
                Q[i, j] += risk_aversion * self.covariance[asset_i, asset_j] * w_i * w_j
        
        logger.info(f"QUBO matrix shape: {Q.shape}")
        return Q
    
    def formulate_min_risk_qubo(self, 
                              target_return: float, 
                              discretization_level: int = 8) -> np.ndarray:
        """
        Formulate QUBO matrix for risk minimization under specified return.
        
        Args:
            target_return (float): Target return constraint
            discretization_level (int): Bit precision for discretization
            
        Returns:
            np.ndarray: QUBO matrix
        """
        logger.info(f"Formulating minimum risk QUBO with target return {target_return}")
        
        # Calculate number of binary variables
        num_bin_vars = self.num_assets * discretization_level
        
        # Initialize QUBO matrix
        Q = np.zeros((num_bin_vars, num_bin_vars))
        
        # Calculate discretization weights
        bit_weights = np.array([2**(-i-1) for i in range(discretization_level)])
        
        # Precompute arrays
        weight_i = np.repeat(bit_weights, self.num_assets)
        assets_i = np.tile(np.arange(self.num_assets), discretization_level)
        
        # Calculate risk component (quadratic terms)
        for i in range(num_bin_vars):
            asset_i = assets_i[i]
            w_i = weight_i[i]
            
            for j in range(num_bin_vars):
                asset_j = assets_i[j]
                w_j = weight_i[j]
                
                # Quadratic term for risk
                Q[i, j] += self.covariance[asset_i, asset_j] * w_i * w_j
        
        # Add return constraint as penalty
        # We need to ensure that weighted sum of returns meets the target
        penalty = 10.0  # Penalty coefficient for return constraint
        
        for i in range(num_bin_vars):
            asset_i = assets_i[i]
            w_i = weight_i[i]
            
            for j in range(num_bin_vars):
                asset_j = assets_i[j]
                w_j = weight_i[j]
                
                # Penalty term for return constraint
                Q[i, j] += penalty * w_i * w_j * self.returns[asset_i] * self.returns[asset_j]
        
        # Linear terms for return constraint
        for i in range(num_bin_vars):
            asset_i = assets_i[i]
            w_i = weight_i[i]
            
            # Linear term (diagonal)
            Q[i, i] -= 2 * penalty * target_return * w_i * self.returns[asset_i]
        
        # Constant term (can be ignored for optimization but useful for evaluating solution quality)
        # constant_term = penalty * target_return**2
        
        logger.info(f"QUBO matrix shape: {Q.shape}")
        return Q
    
    def add_constraints(self, 
                      qubo_matrix: np.ndarray, 
                      constraints: Dict, 
                      penalty_strength: float = 1.0) -> np.ndarray:
        """
        Add constraints to QUBO matrix.
        
        Args:
            qubo_matrix (np.ndarray): QUBO matrix
            constraints (Dict): Dictionary of constraints
            penalty_strength (float): Strength of penalty terms
            
        Returns:
            np.ndarray: QUBO matrix with constraints
        """
        # Make a copy to avoid modifying the original
        Q = qubo_matrix.copy()
        
        # Get dimensions
        num_bin_vars = Q.shape[0]
        discretization_level = num_bin_vars // self.num_assets
        
        # Calculate discretization weights
        bit_weights = np.array([2**(-i-1) for i in range(discretization_level)])
        
        # Precompute arrays
        weight_i = np.repeat(bit_weights, self.num_assets)
        assets_i = np.tile(np.arange(self.num_assets), discretization_level)
        
        # Apply budget constraint (sum of weights = 1)
        if "budget" in constraints:
            logger.info("Adding budget constraint")
            target_sum = constraints["budget"].get("target_sum", 1.0)
            
            for i in range(num_bin_vars):
                w_i = weight_i[i]
                
                for j in range(num_bin_vars):
                    w_j = weight_i[j]
                    
                    # Add penalty for deviation from target sum
                    Q[i, j] += penalty_strength * w_i * w_j
            
            # Linear terms
            for i in range(num_bin_vars):
                w_i = weight_i[i]
                Q[i, i] -= 2 * penalty_strength * target_sum * w_i
            
            # Constant term (can be ignored for optimization)
            # constant_term = penalty_strength * target_sum**2
        
        # Apply cardinality constraint (limit number of assets)
        if "cardinality" in constraints:
            logger.info("Adding cardinality constraint")
            max_assets = constraints["cardinality"].get("max_assets", self.num_assets // 2)
            
            # Convert to asset-level constraint rather than bit-level
            # We need to ensure that for each asset, at least one bit is set if the asset is selected
            # This is a complex constraint that may require a different approach
            
            # This is a simplified implementation
            asset_indicators = np.zeros((self.num_assets, num_bin_vars))
            for i in range(self.num_assets):
                asset_indicators[i, i*discretization_level:(i+1)*discretization_level] = bit_weights
            
            # Add quadratic penalty for exceeding max_assets
            for i in range(self.num_assets):
                for j in range(self.num_assets):
                    if i == j:
                        continue
                        
                    # Get corresponding bits for assets i and j
                    bits_i = slice(i*discretization_level, (i+1)*discretization_level)
                    bits_j = slice(j*discretization_level, (j+1)*discretization_level)
                    
                    # Add penalty terms
                    for bi in range(bits_i.start, bits_i.stop):
                        for bj in range(bits_j.start, bits_j.stop):
                            Q[bi, bj] += penalty_strength * weight_i[bi] * weight_i[bj]
        
        # Apply position constraints (min/max weights)
        if "position" in constraints:
            logger.info("Adding position constraints")
            min_position = constraints["position"].get("min_position", 0.0)
            max_position = constraints["position"].get("max_position", 0.2)
            
            # For each asset
            for asset in range(self.num_assets):
                # Get corresponding bits for this asset
                bits = slice(asset*discretization_level, (asset+1)*discretization_level)
                
                # Add penalty for positions below minimum
                if min_position > 0:
                    for i in range(bits.start, bits.stop):
                        w_i = weight_i[i]
                        Q[i, i] -= penalty_strength * min_position * w_i
                
                # Add penalty for positions above maximum
                if max_position < 1.0:
                    for i in range(bits.start, bits.stop):
                        for j in range(bits.start, bits.stop):
                            if max_position < weight_i[i] + weight_i[j]:
                                Q[i, j] += penalty_strength
        
        # Apply sector constraints
        if "sector" in constraints:
            logger.info("Adding sector constraints")
            sector_mapping = constraints["sector"].get("sector_mapping", {})
            max_sector_exposure = constraints["sector"].get("max_sector_exposure", {})
            
            if sector_mapping and max_sector_exposure:
                # Group assets by sector
                sectors = {}
                for asset, sector in sector_mapping.items():
                    if sector not in sectors:
                        sectors[sector] = []
                    asset_idx = None
                    # Find the asset index in our array
                    for i, name in enumerate(constraints["asset_names"]):
                        if name == asset:
                            asset_idx = i
                            break
                    if asset_idx is not None:
                        sectors[sector].append(asset_idx)
                
                # For each sector with a constraint
                for sector, max_exposure in max_sector_exposure.items():
                    if sector in sectors:
                        # Get assets in this sector
                        sector_assets = sectors[sector]
                        
                        # Calculate total weight of sector assets
                        for i in range(num_bin_vars):
                            asset_i = assets_i[i]
                            if asset_i in sector_assets:
                                w_i = weight_i[i]
                                
                                for j in range(num_bin_vars):
                                    asset_j = assets_i[j]
                                    if asset_j in sector_assets:
                                        w_j = weight_i[j]
                                        
                                        # Add penalty for exceeding sector exposure
                                        if w_i + w_j > max_exposure:
                                            Q[i, j] += penalty_strength
        
        return Q
    
    def binary_to_portfolio_weights(self, 
                                  binary_solution: np.ndarray, 
                                  discretization_level: int) -> np.ndarray:
        """
        Convert binary solution to portfolio weights.
        
        Args:
            binary_solution (np.ndarray): Binary solution vector
            discretization_level (int): Bit precision used in discretization
            
        Returns:
            np.ndarray: Portfolio weights
        """
        # Calculate portfolio weights from binary solution
        weights = np.zeros(self.num_assets)
        
        # Calculate bit weights
        bit_weights = np.array([2**(-i-1) for i in range(discretization_level)])
        
        # For each asset
        for i in range(self.num_assets):
            # Extract bits for this asset
            asset_bits = binary_solution[i*discretization_level:(i+1)*discretization_level]
            
            # Calculate weight as sum of binary digits * corresponding powers of 2
            weights[i] = np.sum(asset_bits * bit_weights)
        
        # Normalize weights to sum to 1
        if np.sum(weights) > 0:
            weights = weights / np.sum(weights)
        
        return weights


if __name__ == "__main__":
    # Test the QUBO formulation
    # Create sample data
    np.random.seed(42)
    num_assets = 5
    returns = np.random.normal(0.1, 0.05, num_assets)  # Expected returns around 10%
    cov_matrix = np.random.normal(0.0, 0.01, (num_assets, num_assets))
    cov_matrix = cov_matrix.T @ cov_matrix  # Ensure positive semi-definite
    np.fill_diagonal(cov_matrix, np.random.uniform(0.01, 0.05, num_assets))  # Set diagonal elements
    
    # Initialize QUBO formulation
    qubo_formulation = PortfolioQUBO(returns, cov_matrix, risk_free_rate=0.02)
    
    # Test Sharpe ratio QUBO
    sharpe_qubo = qubo_formulation.formulate_sharpe_ratio_qubo(risk_aversion=1.0, discretization_level=4)
    print(f"Sharpe ratio QUBO shape: {sharpe_qubo.shape}")
    
    # Test minimum risk QUBO
    min_risk_qubo = qubo_formulation.formulate_min_risk_qubo(target_return=0.1, discretization_level=4)
    print(f"Minimum risk QUBO shape: {min_risk_qubo.shape}")
    
    # Test constraints
    constraints = {
        "budget": {"target_sum": 1.0},
        "cardinality": {"max_assets": 3},
        "position": {"min_position": 0.05, "max_position": 0.4},
        "asset_names": [f"Asset_{i}" for i in range(num_assets)]
    }
    
    qubo_with_constraints = qubo_formulation.add_constraints(sharpe_qubo, constraints, penalty_strength=2.0)
    print(f"QUBO with constraints shape: {qubo_with_constraints.shape}")
    
    # Test binary to weights conversion
    binary_solution = np.random.randint(0, 2, num_assets * 4)
    weights = qubo_formulation.binary_to_portfolio_weights(binary_solution, discretization_level=4)
    print(f"Converted weights: {weights}")
    print(f"Sum of weights: {np.sum(weights)}")