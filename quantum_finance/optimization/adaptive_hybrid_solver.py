"""
Adaptive Hybrid Solver for Portfolio Optimization

This module provides an adaptive hybrid solver that dynamically adjusts
the balance between classical and quantum methods based on problem characteristics.
"""

import numpy as np
import time
from typing import Dict, List, Optional, Tuple
import logging

from .improved_qubo import ImprovedPortfolioQUBO
from .efficient_quantum_solver import EfficientQuantumSolver
from .classical_solver import ClassicalOptimizer
from .hybrid_solver import OptimizationResult

logger = logging.getLogger(__name__)


class AdaptiveHybridSolver:
    """
    Adaptive hybrid solver that intelligently balances classical and quantum methods.
    
    Key features:
    1. Problem complexity analysis
    2. Dynamic method selection
    3. Adaptive resource allocation
    4. Performance-based learning
    """
    
    def __init__(self,
                 returns: np.ndarray,
                 covariance: np.ndarray,
                 risk_free_rate: float = 0.02,
                 api_token: Optional[str] = None):
        """Initialize the adaptive hybrid solver."""
        self.returns = returns
        self.covariance = covariance
        self.risk_free_rate = risk_free_rate
        self.n_assets = len(returns)
        
        # Initialize components
        self.qubo_formulator = ImprovedPortfolioQUBO(returns, covariance, risk_free_rate)
        self.quantum_solver = EfficientQuantumSolver(api_token)
        self.classical_solver = ClassicalOptimizer(returns, covariance, risk_free_rate)
        
        # Adaptive parameters
        self.complexity_threshold = 100  # Threshold for quantum vs classical
        self.quantum_ratio = 0.5  # Initial quantum/classical balance
        self.performance_history = []
        
        logger.info(f"Initialized AdaptiveHybridSolver with {self.n_assets} assets")
    
    def solve(self,
              constraints: Dict,
              risk_aversion: float = 1.0,
              discretization_bits: int = 3,
              num_reads: int = 100,
              adaptive_mode: str = 'auto') -> OptimizationResult:
        """
        Solve portfolio optimization with adaptive method selection.
        
        Args:
            constraints: Portfolio constraints
            risk_aversion: Risk aversion parameter
            discretization_bits: Bits for weight discretization
            num_reads: Number of quantum annealing reads
            adaptive_mode: 'auto', 'quantum', 'classical', or 'hybrid'
            
        Returns:
            OptimizationResult object
        """
        start_time = time.time()
        
        # Analyze problem complexity
        complexity = self._analyze_complexity(constraints, discretization_bits)
        logger.info(f"Problem complexity: {complexity:.2f}")
        
        # Select solving strategy
        if adaptive_mode == 'auto':
            strategy = self._select_strategy(complexity)
        else:
            strategy = adaptive_mode
        
        logger.info(f"Selected strategy: {strategy}")
        
        # Execute strategy
        if strategy == 'classical':
            result = self._solve_classical(constraints, risk_aversion)
        elif strategy == 'quantum':
            result = self._solve_quantum(
                constraints, risk_aversion, discretization_bits, num_reads
            )
        else:  # hybrid
            result = self._solve_adaptive_hybrid(
                constraints, risk_aversion, discretization_bits, num_reads
            )
        
        # Update performance history
        computation_time = time.time() - start_time
        self._update_performance(strategy, result.sharpe_ratio, computation_time)
        
        # Update result with computation time
        result.computation_time = computation_time
        result.metadata['strategy'] = strategy
        result.metadata['complexity'] = complexity
        
        return result
    
    def _analyze_complexity(self, constraints: Dict, discretization_bits: int) -> float:
        """Analyze problem complexity to guide method selection."""
        # Factor 1: Problem size
        size_factor = self.n_assets * discretization_bits
        
        # Factor 2: Constraint complexity
        constraint_factor = 0
        
        # Handle different constraint structures
        if 'cardinality' in constraints:
            if isinstance(constraints['cardinality'], dict):
                # Extract max_assets from constraint dict
                max_assets = constraints['cardinality'].get('max_assets', self.n_assets)
                constraint_factor += max_assets / self.n_assets
            else:
                constraint_factor += constraints['cardinality'] / self.n_assets
                
        if 'sector' in constraints:
            if isinstance(constraints['sector'], dict):
                # Count unique sectors from sector_mapping
                sector_mapping = constraints['sector'].get('sector_mapping', {})
                constraint_factor += len(set(sector_mapping.values())) / self.n_assets
            else:
                constraint_factor += 0.3
                
        if 'position' in constraints:
            constraint_factor += 0.5
        
        # Factor 3: Correlation structure
        corr_matrix = self.covariance / np.sqrt(np.diag(self.covariance)[:, None] * np.diag(self.covariance)[None, :])
        avg_correlation = (np.sum(np.abs(corr_matrix)) - self.n_assets) / (self.n_assets * (self.n_assets - 1))
        
        # Factor 4: Return dispersion
        return_dispersion = np.std(self.returns) / np.mean(np.abs(self.returns))
        
        # Combined complexity score
        complexity = (
            size_factor * 1.0 +
            constraint_factor * 20.0 +
            avg_correlation * 50.0 +
            return_dispersion * 30.0
        )
        
        return complexity
    
    def _select_strategy(self, complexity: float) -> str:
        """Select solving strategy based on complexity and history."""
        # Use performance history to adjust thresholds
        if self.performance_history:
            recent_performance = self.performance_history[-10:]
            quantum_success = np.mean([
                p['sharpe_ratio'] for p in recent_performance 
                if p['strategy'] == 'quantum'
            ] or [0])
            classical_success = np.mean([
                p['sharpe_ratio'] for p in recent_performance 
                if p['strategy'] == 'classical'
            ] or [0])
            
            # Adjust threshold based on performance
            if quantum_success > classical_success * 1.1:
                self.complexity_threshold *= 0.95  # Lower threshold
            elif classical_success > quantum_success * 1.1:
                self.complexity_threshold *= 1.05  # Raise threshold
        
        # Decision logic
        if complexity < self.complexity_threshold * 0.7:
            return 'classical'
        elif complexity > self.complexity_threshold * 1.3:
            return 'quantum'
        else:
            return 'hybrid'
    
    def _solve_classical(self, constraints: Dict, risk_aversion: float) -> OptimizationResult:
        """Solve using pure classical method."""
        weights = self.classical_solver.solve_markowitz(
            risk_aversion=risk_aversion,
            constraints=constraints
        )
        
        portfolio_return = np.dot(self.returns, weights)
        portfolio_risk = np.sqrt(np.dot(weights, np.dot(self.covariance, weights)))
        sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_risk
        
        return OptimizationResult(
            weights=weights,
            sharpe_ratio=sharpe_ratio,
            portfolio_return=portfolio_return,
            portfolio_risk=portfolio_risk,
            computation_time=0,
            method='classical',
            metadata={
                'active_assets': np.sum(weights > 1e-4),
                'solver': 'markowitz'
            }
        )
    
    def _solve_quantum(self,
                       constraints: Dict,
                       risk_aversion: float,
                       discretization_bits: int,
                       num_reads: int) -> OptimizationResult:
        """Solve using pure quantum method."""
        # Formulate complete QUBO with constraints
        qubo_matrix, qubo_info = self._formulate_complete_qubo(
            risk_aversion=risk_aversion,
            discretization_bits=discretization_bits,
            constraints=constraints,
            use_log_scale=True
        )
        
        # Solve with quantum annealer
        solution = self.quantum_solver.solve(
            qubo_matrix,
            num_reads=num_reads,
            early_stopping=True,
            parallel_workers=4
        )
        
        # Convert to weights
        best_binary = solution['best_sample']
        bit_weights = qubo_info.get('bit_weights', np.array([2**(-i-1) for i in range(discretization_bits)]))
        # Update qubo_info with bit_weights
        qubo_info['bit_weights'] = bit_weights
        weights = self.qubo_formulator.binary_to_weights_improved(
            best_binary,
            qubo_info
        )
        
        # Validate and adjust
        weights = self._validate_weights(weights, constraints)
        
        portfolio_return = np.dot(self.returns, weights)
        portfolio_risk = np.sqrt(np.dot(weights, np.dot(self.covariance, weights)))
        sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_risk
        
        return OptimizationResult(
            weights=weights,
            sharpe_ratio=sharpe_ratio,
            portfolio_return=portfolio_return,
            portfolio_risk=portfolio_risk,
            computation_time=solution['computation_time'],
            method='quantum',
            metadata={
                'active_assets': np.sum(weights > 1e-4),
                'solver': 'quantum_annealing',
                'best_energy': solution['best_energy'],
                'unique_solutions': solution['num_unique']
            }
        )
    
    def _solve_adaptive_hybrid(self,
                               constraints: Dict,
                               risk_aversion: float,
                               discretization_bits: int,
                               num_reads: int) -> OptimizationResult:
        """Solve using adaptive hybrid approach."""
        # Phase 1: Quick classical solution
        classical_result = self._solve_classical(constraints, risk_aversion)
        
        # Phase 2: Determine quantum budget based on classical performance
        if classical_result.sharpe_ratio > 2.0:
            # Good classical solution, minimal quantum effort
            quantum_reads = int(num_reads * 0.2)
            refinement_iterations = 2
        elif classical_result.sharpe_ratio > 1.5:
            # Moderate classical solution, balanced effort
            quantum_reads = int(num_reads * 0.5)
            refinement_iterations = 5
        else:
            # Poor classical solution, more quantum effort
            quantum_reads = num_reads
            refinement_iterations = 10
        
        # Phase 3: Quantum refinement with warm start
        # Use the complete QUBO formulation with constraints
        qubo_matrix, qubo_info = self._formulate_complete_qubo(
            risk_aversion=risk_aversion,
            discretization_bits=discretization_bits,
            constraints=constraints,
            use_log_scale=True
        )
        
        # Create warm start from classical solution
        bit_weights = qubo_info.get('bit_weights', np.array([2**(-i-1) for i in range(discretization_bits)]))
        warm_start_binary = self._create_warm_start_binary(
            classical_result.weights,
            bit_weights,
            qubo_info.get('use_log_scale', True)
        )
        
        # Quantum solve with warm start
        quantum_solution = self.quantum_solver.solve(
            qubo_matrix,
            num_reads=quantum_reads,
            initial_states=[warm_start_binary],
            early_stopping=True
        )
        
        # Convert to weights
        # Update qubo_info to match expected metadata format
        qubo_info['bit_weights'] = bit_weights
        quantum_weights = self.qubo_formulator.binary_to_weights_improved(
            quantum_solution['best_sample'],
            qubo_info
        )
        
        # Phase 4: Local refinement
        best_weights = quantum_weights
        best_sharpe = self._calculate_sharpe(quantum_weights)
        
        for _ in range(refinement_iterations):
            # Gradient-based refinement
            refined_weights = self._local_refinement(
                best_weights,
                constraints,
                risk_aversion
            )
            
            refined_sharpe = self._calculate_sharpe(refined_weights)
            if refined_sharpe > best_sharpe:
                best_weights = refined_weights
                best_sharpe = refined_sharpe
        
        # Final validation
        best_weights = self._validate_weights(best_weights, constraints)
        
        portfolio_return = np.dot(self.returns, best_weights)
        portfolio_risk = np.sqrt(np.dot(best_weights, np.dot(self.covariance, best_weights)))
        
        return OptimizationResult(
            weights=best_weights,
            sharpe_ratio=best_sharpe,
            portfolio_return=portfolio_return,
            portfolio_risk=portfolio_risk,
            computation_time=quantum_solution['computation_time'],
            method='adaptive_hybrid',
            metadata={
                'active_assets': np.sum(best_weights > 1e-4),
                'classical_sharpe': classical_result.sharpe_ratio,
                'quantum_reads': quantum_reads,
                'refinement_iterations': refinement_iterations,
                'improvement': best_sharpe - classical_result.sharpe_ratio
            }
        )
    
    def _create_warm_start_binary(self,
                                  weights: np.ndarray,
                                  bit_weights: np.ndarray,
                                  use_log_scale: bool) -> np.ndarray:
        """Convert continuous weights to binary representation."""
        n_assets = len(weights)
        n_bits = len(bit_weights)
        binary = np.zeros(n_assets * n_bits, dtype=int)
        
        for i in range(n_assets):
            if weights[i] > 1e-6:
                # Find closest discretization level
                if use_log_scale:
                    target = np.log(weights[i] + 1e-8)
                    levels = np.log(bit_weights + 1e-8)
                else:
                    target = weights[i]
                    levels = bit_weights
                
                closest_idx = np.argmin(np.abs(levels - target))
                binary[i * n_bits + closest_idx] = 1
        
        return binary
    
    def _local_refinement(self,
                          weights: np.ndarray,
                          constraints: Dict,
                          risk_aversion: float,
                          step_size: float = 0.001) -> np.ndarray:
        """Local gradient-based refinement."""
        refined_weights = weights.copy()
        
        # Calculate gradient of Sharpe ratio
        gradient = self._sharpe_gradient(refined_weights, risk_aversion)
        
        # Update weights in gradient direction
        refined_weights += step_size * gradient
        
        # Project onto constraints
        refined_weights = self._project_onto_constraints(refined_weights, constraints)
        
        return refined_weights
    
    def _sharpe_gradient(self, weights: np.ndarray, risk_aversion: float) -> np.ndarray:
        """Calculate gradient of Sharpe ratio."""
        portfolio_return = np.dot(self.returns, weights)
        portfolio_variance = np.dot(weights, np.dot(self.covariance, weights))
        portfolio_risk = np.sqrt(portfolio_variance)
        
        # Gradient of return
        grad_return = self.returns
        
        # Gradient of risk
        grad_risk = np.dot(self.covariance, weights) / portfolio_risk
        
        # Gradient of Sharpe ratio
        numerator = grad_return * portfolio_risk - (portfolio_return - self.risk_free_rate) * grad_risk
        denominator = portfolio_variance
        
        return numerator / denominator
    
    def _project_onto_constraints(self, weights: np.ndarray, constraints: Dict) -> np.ndarray:
        """Project weights onto constraint set."""
        # Budget constraint
        weights = weights / np.sum(weights)
        
        # Position constraints
        if 'min_weight' in constraints:
            weights[weights < constraints['min_weight']] = 0
        if 'max_weight' in constraints:
            weights = np.minimum(weights, constraints['max_weight'])
        
        # Renormalize
        if np.sum(weights) > 0:
            weights = weights / np.sum(weights)
        
        return weights
    
    def _validate_weights(self, weights: np.ndarray, constraints: Dict) -> np.ndarray:
        """Validate and adjust weights to satisfy constraints."""
        # Remove tiny weights
        weights[weights < 1e-4] = 0
        
        # Ensure budget constraint
        if np.sum(weights) > 0:
            weights = weights / np.sum(weights)
        else:
            # Fallback to equal weight
            weights = np.ones(self.n_assets) / self.n_assets
        
        return weights
    
    def _calculate_sharpe(self, weights: np.ndarray) -> float:
        """Calculate Sharpe ratio for given weights."""
        portfolio_return = np.dot(self.returns, weights)
        portfolio_risk = np.sqrt(np.dot(weights, np.dot(self.covariance, weights)))
        
        if portfolio_risk > 0:
            return (portfolio_return - self.risk_free_rate) / portfolio_risk
        else:
            return 0
    
    def _update_performance(self, strategy: str, sharpe_ratio: float, computation_time: float):
        """Update performance history for adaptive learning."""
        self.performance_history.append({
            'strategy': strategy,
            'sharpe_ratio': sharpe_ratio,
            'computation_time': computation_time,
            'timestamp': time.time()
        })
        
        # Limit history size
        if len(self.performance_history) > 100:
            self.performance_history = self.performance_history[-100:]
    
    def _formulate_complete_qubo(self,
                                  risk_aversion: float,
                                  discretization_bits: int,
                                  constraints: Dict,
                                  use_log_scale: bool = True) -> Tuple[np.ndarray, Dict]:
        """Formulate complete QUBO with constraints."""
        # Get base QUBO
        qubo_matrix, qubo_info = self.qubo_formulator.formulate_mean_variance_qubo(
            risk_aversion=risk_aversion,
            discretization_bits=discretization_bits,
            use_log_scale=use_log_scale
        )
        
        # Add constraints manually
        n_bits = discretization_bits
        n_assets = self.n_assets
        
        # Adaptive penalty strengths based on problem scale
        base_penalty = max(
            np.abs(self.returns).max() * 10,
            np.sqrt(np.diag(self.covariance)).max() * 10
        )
        
        # Budget constraint penalty
        if 'budget' in constraints:
            penalty = base_penalty * 2.0
            # Add penalty for budget constraint
            for i in range(n_assets * n_bits):
                for j in range(i, n_assets * n_bits):
                    asset_i = i // n_bits
                    asset_j = j // n_bits
                    bit_i = i % n_bits
                    bit_j = j % n_bits
                    
                    # Get bit weights from qubo_info
                    bit_weights = qubo_info.get('bit_weights', qubo_info.get('discretization_levels', []))
                    if not len(bit_weights):
                        # Fallback to default weights
                        bit_weights = np.array([2**(-i-1) for i in range(n_bits)])
                        bit_weights = bit_weights / bit_weights.sum() * 0.95
                    
                    weight_i = bit_weights[bit_i]
                    weight_j = bit_weights[bit_j]
                    
                    if i == j:
                        # Linear term: penalty * (w_i - 1)^2
                        qubo_matrix[i, i] += penalty * (weight_i**2 - 2*weight_i)
                    else:
                        # Quadratic term: 2 * penalty * w_i * w_j
                        qubo_matrix[i, j] += penalty * weight_i * weight_j
                        qubo_matrix[j, i] += penalty * weight_i * weight_j
        
        # Cardinality constraint (simplified)
        if 'cardinality' in constraints and isinstance(constraints['cardinality'], dict):
            max_assets = constraints['cardinality'].get('max_assets', n_assets)
            # This is a simplification - full implementation would need auxiliary variables
            penalty = base_penalty * 0.5
            # Penalize too many active assets
            for i in range(n_assets):
                for k in range(n_bits):
                    idx = i * n_bits + k
                    qubo_matrix[idx, idx] += penalty / max_assets
        
        return qubo_matrix, qubo_info
    
    def get_adaptive_summary(self) -> Dict:
        """Get summary of adaptive behavior."""
        if not self.performance_history:
            return {}
        
        strategies = ['classical', 'quantum', 'hybrid']
        summary = {}
        
        for strategy in strategies:
            strategy_results = [p for p in self.performance_history if p['strategy'] == strategy]
            if strategy_results:
                summary[strategy] = {
                    'count': len(strategy_results),
                    'avg_sharpe': np.mean([r['sharpe_ratio'] for r in strategy_results]),
                    'avg_time': np.mean([r['computation_time'] for r in strategy_results])
                }
        
        summary['current_threshold'] = self.complexity_threshold
        summary['total_optimizations'] = len(self.performance_history)
        
        return summary