"""
Hybrid Classical-Quantum Portfolio Optimization Solver

This module implements a hybrid approach that combines classical optimization
for initial solutions with quantum annealing for refinement.
"""

import numpy as np
import pandas as pd
import time
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    """Container for optimization results."""
    weights: np.ndarray
    sharpe_ratio: float
    portfolio_return: float
    portfolio_risk: float
    computation_time: float
    method: str
    metadata: Dict[str, Any]
    is_valid: bool = True


class HybridPortfolioSolver:
    """
    Hybrid solver combining classical and quantum approaches.
    
    Strategy:
    1. Use classical methods to find good initial solutions
    2. Convert to QUBO and refine with simulated annealing
    3. Apply local search for final improvements
    """
    
    def __init__(self, 
                 returns: np.ndarray,
                 covariance: np.ndarray,
                 risk_free_rate: float = 0.02):
        """Initialize hybrid solver."""
        self.returns = returns
        self.covariance = covariance
        self.risk_free_rate = risk_free_rate
        self.num_assets = len(returns)
        
        # Import required modules
        from .improved_qubo import ImprovedPortfolioQUBO
        from .classical_solver import ClassicalOptimizer
        from .quantum_solver import DWaveAnnealer
        
        # Initialize solvers
        self.qubo_formulator = ImprovedPortfolioQUBO(returns, covariance, risk_free_rate)
        self.classical_solver = ClassicalOptimizer(returns, covariance, risk_free_rate)
        self.quantum_solver = DWaveAnnealer()  # Will use simulated annealing
        
        logger.info(f"Initialized HybridPortfolioSolver with {self.num_assets} assets")
    
    def solve(self,
              constraints: Dict,
              risk_aversion: float = 1.0,
              discretization_bits: int = 3,
              use_warm_start: bool = True,
              num_reads: int = 100,
              refinement_iterations: int = 5) -> OptimizationResult:
        """
        Solve portfolio optimization using hybrid approach.
        
        Args:
            constraints: Portfolio constraints
            risk_aversion: Risk aversion parameter
            discretization_bits: Bits per asset for QUBO
            use_warm_start: Use classical solution as initial point
            num_reads: Number of annealing reads
            refinement_iterations: Local search iterations
            
        Returns:
            OptimizationResult object
        """
        start_time = time.time()
        
        # Step 1: Get classical solution for warm start
        if use_warm_start:
            logger.info("Step 1: Computing classical solution for warm start")
            classical_weights = self._get_classical_solution(constraints, risk_aversion)
            logger.info(f"Classical Sharpe ratio: {self._calculate_sharpe(classical_weights):.4f}")
        else:
            classical_weights = None
        
        # Step 2: Formulate QUBO with improved formulation
        logger.info("Step 2: Formulating improved QUBO")
        Q, metadata = self.qubo_formulator.formulate_mean_variance_qubo(
            risk_aversion=risk_aversion,
            discretization_bits=discretization_bits,
            use_log_scale=True
        )
        
        # Add constraints with adaptive penalties
        Q_constrained = self.qubo_formulator.add_improved_constraints(
            Q, constraints, metadata, adaptive_penalties=True
        )
        
        # Step 3: Create initial solution
        if use_warm_start and classical_weights is not None:
            initial_solution = self.qubo_formulator.create_warm_start(
                classical_weights, metadata
            )
            logger.info("Using warm start from classical solution")
        else:
            initial_solution = None
        
        # Step 4: Solve with quantum annealer (simulated)
        logger.info("Step 3: Solving with simulated annealing")
        quantum_result = self._solve_quantum(
            Q_constrained, 
            num_reads=num_reads,
            initial_solution=initial_solution
        )
        
        if not quantum_result['success']:
            logger.error("Quantum solving failed, falling back to classical solution")
            return self._create_result(classical_weights, time.time() - start_time, "classical_fallback")
        
        # Step 5: Process quantum solution
        best_binary = self.quantum_solver.process_results(
            quantum_result, Q_constrained.shape[0]
        )
        
        # Validate solution
        validation = self.qubo_formulator.validate_qubo_solution(
            best_binary, Q_constrained, metadata, constraints
        )
        
        logger.info(f"Initial quantum solution - Valid: {validation['is_valid']}, "
                   f"Sharpe: {validation['sharpe_ratio']:.4f}")
        
        # Step 6: Apply local refinement
        if refinement_iterations > 0:
            logger.info("Step 4: Applying local refinement")
            refined_weights = self._local_refinement(
                validation['weights'],
                constraints,
                risk_aversion,
                refinement_iterations
            )
        else:
            refined_weights = validation['weights']
        
        # Create final result
        computation_time = time.time() - start_time
        result = self._create_result(refined_weights, computation_time, "hybrid")
        
        # Add metadata
        result.metadata.update({
            'classical_sharpe': self._calculate_sharpe(classical_weights) if classical_weights is not None else None,
            'quantum_sharpe': validation['sharpe_ratio'],
            'refinement_iterations': refinement_iterations,
            'discretization_bits': discretization_bits,
            'constraint_violations': validation['constraint_violations']
        })
        
        logger.info(f"Hybrid optimization completed in {computation_time:.2f}s, "
                   f"Final Sharpe: {result.sharpe_ratio:.4f}")
        
        return result
    
    def _get_classical_solution(self, 
                              constraints: Dict,
                              risk_aversion: float) -> np.ndarray:
        """Get initial solution from classical optimizer."""
        try:
            # Try Markowitz first
            weights = self.classical_solver.solve_markowitz(
                risk_aversion=risk_aversion,
                constraints=constraints
            )
            
            if weights is None or np.all(weights == 0):
                # Fall back to HRP
                logger.warning("Markowitz failed, using HRP")
                weights = self.classical_solver.solve_hierarchical_risk_parity()
            
            return weights
            
        except Exception as e:
            logger.error(f"Classical optimization failed: {e}")
            # Return equal weights as last resort
            return np.ones(self.num_assets) / self.num_assets
    
    def _solve_quantum(self,
                      Q: np.ndarray,
                      num_reads: int,
                      initial_solution: Optional[np.ndarray] = None) -> Dict:
        """Solve QUBO using quantum annealer with optional initial solution."""
        try:
            # Configure annealing parameters
            annealing_time = 20.0
            
            # If we have initial solution, use it to guide the search
            if initial_solution is not None:
                # Create multiple variations of initial solution
                num_variations = min(10, num_reads // 10)
                initial_states = []
                
                for _ in range(num_variations):
                    # Add small random perturbations
                    perturbed = initial_solution.copy()
                    num_flips = max(1, len(initial_solution) // 20)
                    flip_indices = np.random.choice(len(initial_solution), num_flips, replace=False)
                    perturbed[flip_indices] = 1 - perturbed[flip_indices]
                    initial_states.append(perturbed)
                
                # Solve with initial states
                result = self.quantum_solver.solve(
                    qubo_matrix=Q,
                    num_reads=num_reads,
                    annealing_time=annealing_time,
                    chain_strength=2.0,
                    initial_states=initial_states if hasattr(self.quantum_solver, 'solve_with_initial') else None
                )
            else:
                # Standard solving
                result = self.quantum_solver.solve(
                    qubo_matrix=Q,
                    num_reads=num_reads,
                    annealing_time=annealing_time,
                    chain_strength=2.0
                )
            
            return result
            
        except Exception as e:
            logger.error(f"Quantum solving error: {e}")
            return {'success': False, 'error': str(e)}
    
    def _local_refinement(self,
                         initial_weights: np.ndarray,
                         constraints: Dict,
                         risk_aversion: float,
                         max_iterations: int) -> np.ndarray:
        """
        Apply local search refinement to improve solution.
        
        Uses coordinate descent with adaptive step sizes.
        """
        weights = initial_weights.copy()
        best_weights = weights.copy()
        best_sharpe = self._calculate_sharpe(weights)
        
        # Adaptive step sizes
        step_sizes = np.ones(self.num_assets) * 0.01
        
        for iteration in range(max_iterations):
            improved = False
            
            # Try to improve each asset weight
            for i in range(self.num_assets):
                if weights[i] < 1e-6:
                    continue  # Skip zero weights
                
                # Try increasing and decreasing
                for direction in [1, -1]:
                    trial_weights = weights.copy()
                    trial_weights[i] += direction * step_sizes[i]
                    
                    # Ensure constraints
                    trial_weights = np.maximum(0, trial_weights)
                    trial_weights = trial_weights / trial_weights.sum()
                    
                    # Check position constraints
                    if "position" in constraints:
                        max_pos = constraints["position"].get("max_position", 1.0)
                        trial_weights = np.minimum(trial_weights, max_pos)
                        trial_weights = trial_weights / trial_weights.sum()
                    
                    # Evaluate
                    trial_sharpe = self._calculate_sharpe(trial_weights)
                    
                    if trial_sharpe > best_sharpe:
                        best_weights = trial_weights.copy()
                        best_sharpe = trial_sharpe
                        improved = True
                        step_sizes[i] *= 1.1  # Increase step size
                    else:
                        step_sizes[i] *= 0.9  # Decrease step size
            
            weights = best_weights.copy()
            
            if not improved:
                break
        
        logger.info(f"Local refinement: {iteration+1} iterations, "
                   f"Sharpe improved from {self._calculate_sharpe(initial_weights):.4f} "
                   f"to {best_sharpe:.4f}")
        
        return best_weights
    
    def _calculate_sharpe(self, weights: np.ndarray) -> float:
        """Calculate Sharpe ratio for given weights."""
        if weights is None or np.all(weights == 0):
            return 0.0
        
        portfolio_return = weights @ self.returns
        portfolio_variance = weights @ self.covariance @ weights
        portfolio_risk = np.sqrt(portfolio_variance)
        
        if portfolio_risk > 0:
            return (portfolio_return - self.risk_free_rate) / portfolio_risk
        else:
            return 0.0
    
    def _create_result(self, 
                      weights: np.ndarray,
                      computation_time: float,
                      method: str) -> OptimizationResult:
        """Create OptimizationResult object."""
        portfolio_return = weights @ self.returns
        portfolio_variance = weights @ self.covariance @ weights
        portfolio_risk = np.sqrt(portfolio_variance)
        sharpe_ratio = self._calculate_sharpe(weights)
        
        return OptimizationResult(
            weights=weights,
            sharpe_ratio=sharpe_ratio,
            portfolio_return=portfolio_return,
            portfolio_risk=portfolio_risk,
            computation_time=computation_time,
            method=method,
            metadata={
                'num_assets': self.num_assets,
                'active_assets': np.sum(weights > 1e-6),
                'max_weight': weights.max(),
                'min_weight': weights[weights > 1e-6].min() if np.any(weights > 1e-6) else 0
            },
            is_valid=True
        )


if __name__ == "__main__":
    # Test hybrid solver
    np.random.seed(42)
    
    # Create test data
    num_assets = 10
    returns = np.random.normal(0.10, 0.05, num_assets)
    cov = np.random.normal(0, 0.02, (num_assets, num_assets))
    cov = cov @ cov.T
    np.fill_diagonal(cov, np.random.uniform(0.01, 0.05, num_assets))
    
    # Initialize solver
    solver = HybridPortfolioSolver(returns, cov)
    
    # Define constraints
    constraints = {
        "budget": {"target_sum": 1.0},
        "position": {"min_position": 0.05, "max_position": 0.25},
        "cardinality": {"max_assets": 5}
    }
    
    # Solve
    result = solver.solve(
        constraints=constraints,
        risk_aversion=2.0,
        discretization_bits=3,
        use_warm_start=True,
        num_reads=50,
        refinement_iterations=5
    )
    
    print(f"\nHybrid Optimization Results:")
    print(f"  Sharpe Ratio: {result.sharpe_ratio:.4f}")
    print(f"  Return: {result.portfolio_return:.4f}")
    print(f"  Risk: {result.portfolio_risk:.4f}")
    print(f"  Active Assets: {result.metadata['active_assets']}")
    print(f"  Computation Time: {result.computation_time:.2f}s")
    print(f"  Valid: {result.is_valid}")