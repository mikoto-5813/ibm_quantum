"""
Circuit Optimizer for Quantum Portfolio Optimization

This module provides circuit-level optimizations for quantum annealing,
reducing the computational complexity of QUBO problems.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.csgraph import connected_components

logger = logging.getLogger(__name__)


class CircuitOptimizer:
    """
    Optimizes quantum circuits and QUBO formulations for efficiency.
    
    Key optimizations:
    1. QUBO sparsification
    2. Variable reduction through preprocessing
    3. Symmetry exploitation
    4. Graph decomposition
    """
    
    def __init__(self):
        """Initialize the circuit optimizer."""
        self.optimization_stats = {
            'original_variables': 0,
            'reduced_variables': 0,
            'original_terms': 0,
            'reduced_terms': 0,
            'symmetries_found': 0
        }
    
    def optimize_qubo(self,
                      qubo_matrix: np.ndarray,
                      threshold: float = 1e-6,
                      max_fill: float = 0.8) -> Tuple[np.ndarray, Dict]:
        """
        Optimize QUBO matrix for quantum annealing.
        
        Args:
            qubo_matrix: Original QUBO matrix
            threshold: Threshold for removing small coefficients
            max_fill: Maximum fill factor for sparsification
            
        Returns:
            Optimized QUBO matrix and optimization info
        """
        original_size = qubo_matrix.shape[0]
        original_terms = np.count_nonzero(qubo_matrix)
        
        # Step 1: Sparsification
        sparse_qubo = self._sparsify_qubo(qubo_matrix, threshold, max_fill)
        
        # Step 2: Variable reduction
        reduced_qubo, var_mapping = self._reduce_variables(sparse_qubo)
        
        # Step 3: Symmetry detection and exploitation
        symmetric_qubo, symmetry_info = self._exploit_symmetries(reduced_qubo)
        
        # Step 4: Graph decomposition
        decomposed_qubo, decomp_info = self._decompose_graph(symmetric_qubo)
        
        # Update statistics
        self.optimization_stats['original_variables'] = original_size
        self.optimization_stats['reduced_variables'] = decomposed_qubo.shape[0]
        self.optimization_stats['original_terms'] = original_terms
        self.optimization_stats['reduced_terms'] = np.count_nonzero(decomposed_qubo)
        
        optimization_info = {
            'original_size': original_size,
            'optimized_size': decomposed_qubo.shape[0],
            'reduction_ratio': 1 - decomposed_qubo.shape[0] / original_size,
            'sparsity': 1 - np.count_nonzero(decomposed_qubo) / decomposed_qubo.size,
            'variable_mapping': var_mapping,
            'symmetry_groups': symmetry_info,
            'decomposition': decomp_info
        }
        
        logger.info(f"QUBO optimization: {original_size} → {decomposed_qubo.shape[0]} variables "
                   f"({optimization_info['reduction_ratio']:.1%} reduction)")
        
        return decomposed_qubo, optimization_info
    
    def _sparsify_qubo(self,
                       qubo_matrix: np.ndarray,
                       threshold: float,
                       max_fill: float) -> np.ndarray:
        """Remove small coefficients while maintaining problem structure."""
        sparse_qubo = qubo_matrix.copy()
        
        # Calculate threshold dynamically based on matrix scale
        matrix_scale = np.max(np.abs(qubo_matrix))
        dynamic_threshold = max(threshold, matrix_scale * 1e-4)
        
        # Remove small off-diagonal terms
        mask = np.abs(sparse_qubo) < dynamic_threshold
        np.fill_diagonal(mask, False)  # Keep diagonal terms
        sparse_qubo[mask] = 0
        
        # Ensure sparsity doesn't exceed max_fill
        current_fill = np.count_nonzero(sparse_qubo) / sparse_qubo.size
        
        if current_fill > max_fill:
            # Remove smallest terms until we reach target sparsity
            flat_qubo = sparse_qubo.flatten()
            nonzero_vals = flat_qubo[flat_qubo != 0]
            threshold_val = np.percentile(np.abs(nonzero_vals), (1 - max_fill) * 100)
            
            mask = np.abs(sparse_qubo) < threshold_val
            np.fill_diagonal(mask, False)
            sparse_qubo[mask] = 0
        
        return sparse_qubo
    
    def _reduce_variables(self,
                          qubo_matrix: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Reduce variables through preprocessing and constraint analysis."""
        n_vars = qubo_matrix.shape[0]
        active_vars = []
        var_mapping = {}
        
        # Identify variables that can be fixed
        fixed_vars = {}
        
        for i in range(n_vars):
            # Check if variable has very strong bias
            diagonal_term = qubo_matrix[i, i]
            off_diagonal_sum = np.sum(np.abs(qubo_matrix[i, :])) - np.abs(diagonal_term)
            
            if np.abs(diagonal_term) > 10 * off_diagonal_sum and off_diagonal_sum > 0:
                # Variable strongly biased
                fixed_vars[i] = 1 if diagonal_term < 0 else 0
            else:
                active_vars.append(i)
                var_mapping[len(active_vars) - 1] = i
        
        # Create reduced QUBO
        if fixed_vars:
            logger.info(f"Fixed {len(fixed_vars)} variables through preprocessing")
            
            # Calculate contribution of fixed variables
            fixed_contribution = 0
            for i, val_i in fixed_vars.items():
                if val_i == 1:
                    fixed_contribution += qubo_matrix[i, i]
                    for j, val_j in fixed_vars.items():
                        if i != j and val_j == 1:
                            fixed_contribution += qubo_matrix[i, j]
            
            # Build reduced matrix
            reduced_size = len(active_vars)
            reduced_qubo = np.zeros((reduced_size, reduced_size))
            
            for new_i, old_i in enumerate(active_vars):
                for new_j, old_j in enumerate(active_vars):
                    reduced_qubo[new_i, new_j] = qubo_matrix[old_i, old_j]
                
                # Add contributions from fixed variables
                for fixed_var, fixed_val in fixed_vars.items():
                    if fixed_val == 1:
                        reduced_qubo[new_i, new_i] += qubo_matrix[old_i, fixed_var]
        else:
            reduced_qubo = qubo_matrix
            var_mapping = {i: i for i in range(n_vars)}
        
        var_mapping['fixed_vars'] = fixed_vars
        
        return reduced_qubo, var_mapping
    
    def _exploit_symmetries(self,
                            qubo_matrix: np.ndarray) -> Tuple[np.ndarray, List]:
        """Detect and exploit symmetries in the QUBO."""
        n_vars = qubo_matrix.shape[0]
        symmetry_groups = []
        
        # Find variables with identical coefficients
        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                # Check if rows/columns are identical (up to permutation)
                row_i = qubo_matrix[i, :]
                row_j = qubo_matrix[j, :]
                
                if np.allclose(sorted(row_i), sorted(row_j)):
                    # Found symmetry
                    found = False
                    for group in symmetry_groups:
                        if i in group:
                            group.add(j)
                            found = True
                            break
                        elif j in group:
                            group.add(i)
                            found = True
                            break
                    
                    if not found:
                        symmetry_groups.append({i, j})
        
        # Merge overlapping groups
        merged_groups = []
        for group in symmetry_groups:
            merged = False
            for merged_group in merged_groups:
                if group & merged_group:
                    merged_group.update(group)
                    merged = True
                    break
            if not merged:
                merged_groups.append(group)
        
        self.optimization_stats['symmetries_found'] = len(merged_groups)
        
        if merged_groups:
            logger.info(f"Found {len(merged_groups)} symmetry groups")
            
            # Create symmetry-reduced QUBO
            # For now, we just identify symmetries without reduction
            # Full reduction would require careful constraint handling
        
        return qubo_matrix, merged_groups
    
    def _decompose_graph(self,
                         qubo_matrix: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Decompose QUBO graph into connected components."""
        # Create adjacency matrix
        adjacency = (qubo_matrix != 0).astype(int)
        
        # Find connected components
        n_components, labels = connected_components(
            csgraph=adjacency,
            directed=False,
            return_labels=True
        )
        
        decomp_info = {
            'num_components': n_components,
            'component_sizes': []
        }
        
        if n_components > 1:
            logger.info(f"QUBO decomposes into {n_components} independent subproblems")
            
            # Get component sizes
            for comp in range(n_components):
                comp_size = np.sum(labels == comp)
                decomp_info['component_sizes'].append(comp_size)
            
            # Reorder variables by component
            sorted_indices = np.argsort(labels)
            reordered_qubo = qubo_matrix[sorted_indices][:, sorted_indices]
            
            decomp_info['variable_order'] = sorted_indices
            decomp_info['component_labels'] = labels
            
            return reordered_qubo, decomp_info
        
        return qubo_matrix, decomp_info
    
    def create_efficient_embedding(self,
                                   qubo_matrix: np.ndarray,
                                   hardware_graph: Optional[Dict] = None) -> Dict:
        """
        Create efficient embedding for quantum hardware.
        
        Args:
            qubo_matrix: QUBO matrix to embed
            hardware_graph: Hardware topology (if available)
            
        Returns:
            Embedding information
        """
        n_vars = qubo_matrix.shape[0]
        
        # Calculate interaction graph density
        interaction_graph = (qubo_matrix != 0).astype(int)
        np.fill_diagonal(interaction_graph, 0)
        density = np.sum(interaction_graph) / (n_vars * (n_vars - 1))
        
        # Suggest embedding strategy based on density
        if density < 0.1:
            strategy = 'sparse'
            chain_length = 2
        elif density < 0.3:
            strategy = 'moderate'
            chain_length = 3
        else:
            strategy = 'dense'
            chain_length = 4
        
        embedding_info = {
            'strategy': strategy,
            'suggested_chain_length': chain_length,
            'graph_density': density,
            'max_vertex_degree': np.max(np.sum(interaction_graph, axis=1)),
            'estimated_qubits': n_vars * chain_length
        }
        
        return embedding_info
    
    def suggest_bit_encoding(self,
                             weight_range: Tuple[float, float],
                             num_assets: int,
                             cardinality: int) -> Dict:
        """
        Suggest optimal bit encoding for portfolio weights.
        
        Args:
            weight_range: Min and max weight constraints
            num_assets: Total number of assets
            cardinality: Maximum number of assets in portfolio
            
        Returns:
            Encoding suggestions
        """
        min_weight, max_weight = weight_range
        
        # Calculate required precision
        weight_precision = min_weight / 2  # Half of minimum weight
        
        # Determine bits needed
        if max_weight <= 0.2:  # Concentrated portfolios
            suggested_bits = 2
            encoding = 'logarithmic'
        elif max_weight <= 0.5:  # Moderate concentration
            suggested_bits = 3
            encoding = 'logarithmic'
        else:  # Highly diversified
            suggested_bits = 4
            encoding = 'linear'
        
        # Estimate QUBO size
        qubo_size = num_assets * suggested_bits
        
        # Check if size is manageable
        if qubo_size > 100:
            # Suggest variable reduction
            suggested_bits = max(2, suggested_bits - 1)
            encoding = 'logarithmic'
        
        encoding_info = {
            'suggested_bits': suggested_bits,
            'encoding_type': encoding,
            'achievable_precision': 1 / (2 ** suggested_bits),
            'qubo_variables': num_assets * suggested_bits,
            'weight_levels': 2 ** suggested_bits
        }
        
        return encoding_info
    
    def get_optimization_summary(self) -> Dict:
        """Get summary of optimization statistics."""
        if self.optimization_stats['original_variables'] > 0:
            reduction_ratio = (
                1 - self.optimization_stats['reduced_variables'] / 
                self.optimization_stats['original_variables']
            )
            sparsity_improvement = (
                1 - self.optimization_stats['reduced_terms'] / 
                self.optimization_stats['original_terms']
            )
        else:
            reduction_ratio = 0
            sparsity_improvement = 0
        
        return {
            'variable_reduction': f"{reduction_ratio:.1%}",
            'sparsity_improvement': f"{sparsity_improvement:.1%}",
            'symmetries_found': self.optimization_stats['symmetries_found'],
            'original_problem_size': self.optimization_stats['original_variables'],
            'optimized_problem_size': self.optimization_stats['reduced_variables']
        }