"""
Efficient Quantum Solver for Portfolio Optimization

This module provides an optimized quantum solver that reduces computational
complexity while maintaining solution quality.
"""

import numpy as np
import time
from typing import Dict, List, Optional, Tuple
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing
import os
import sys

logger = logging.getLogger(__name__)


class EfficientQuantumSolver:
    """
    Efficient quantum solver with reduced computational complexity.
    
    Key optimizations:
    1. Parallel processing for multiple reads
    2. Early stopping based on solution convergence
    3. Adaptive annealing schedule
    4. Solution caching and reuse
    """
    
    def __init__(self, api_token: Optional[str] = None):
        """Initialize the efficient quantum solver."""
        self.api_token = api_token
        self.use_dwave = api_token is not None
        
        # Solution cache for warm starts
        self.solution_cache = {}
        self.cache_size = 100
        
        # Performance tracking
        self.performance_history = []
        
        if self.use_dwave:
            try:
                from dwave.system import DWaveSampler, EmbeddingComposite
                self.sampler = EmbeddingComposite(DWaveSampler(token=api_token))
                self.solver_name = self.sampler.child.solver.name
                logger.info(f"Connected to D-Wave solver: {self.solver_name}")
            except Exception as e:
                logger.warning(f"Failed to connect to D-Wave: {e}")
                self.use_dwave = False
        
        if not self.use_dwave:
            logger.info("Using optimized simulated annealing")
    
    def solve(self, 
              qubo_matrix: np.ndarray,
              num_reads: int = 100,
              annealing_time: float = 20.0,
              chain_strength: float = 1.5,
              initial_states: Optional[List[np.ndarray]] = None,
              early_stopping: bool = True,
              parallel_workers: Optional[int] = None) -> Dict:
        """
        Solve QUBO with efficiency optimizations.
        
        Args:
            qubo_matrix: QUBO matrix
            num_reads: Number of annealing runs
            annealing_time: Annealing time in microseconds
            chain_strength: Chain strength for embedding
            initial_states: Initial states for warm start
            early_stopping: Enable early stopping
            parallel_workers: Number of parallel workers
            
        Returns:
            Solution dictionary with samples and energies
        """
        start_time = time.time()
        
        # Check cache
        cache_key = self._get_cache_key(qubo_matrix)
        if cache_key in self.solution_cache:
            logger.info("Using cached solution as warm start")
            cached_solution = self.solution_cache[cache_key]
            if initial_states is None:
                initial_states = [cached_solution['best_sample']]
        
        if self.use_dwave:
            result = self._solve_dwave(
                qubo_matrix, num_reads, annealing_time, 
                chain_strength, initial_states
            )
        else:
            result = self._solve_simulated_parallel(
                qubo_matrix, num_reads, annealing_time,
                initial_states, early_stopping, parallel_workers
            )
        
        # Update cache
        self._update_cache(cache_key, result)
        
        # Track performance
        computation_time = time.time() - start_time
        self.performance_history.append({
            'time': computation_time,
            'num_reads': num_reads,
            'best_energy': result['best_energy'],
            'unique_solutions': result['num_unique']
        })
        
        result['computation_time'] = computation_time
        return result
    
    def _solve_simulated_parallel(self,
                                  qubo_matrix: np.ndarray,
                                  num_reads: int,
                                  annealing_time: float,
                                  initial_states: Optional[List[np.ndarray]],
                                  early_stopping: bool,
                                  parallel_workers: Optional[int]) -> Dict:
        """Parallel simulated annealing with early stopping."""
        n_vars = qubo_matrix.shape[0]
        
        # Determine number of workers
        if parallel_workers is None:
            # For Jupyter compatibility, use fewer workers
            if 'ipykernel' in sys.modules:
                parallel_workers = min(2, multiprocessing.cpu_count())
            else:
                parallel_workers = min(multiprocessing.cpu_count(), 8)
        
        # Distribute reads across workers
        reads_per_worker = num_reads // parallel_workers
        remaining_reads = num_reads % parallel_workers
        
        # Prepare initial states
        if initial_states:
            warm_starts = initial_states * (num_reads // len(initial_states))
            warm_starts = warm_starts[:num_reads]
        else:
            warm_starts = [None] * num_reads
        
        # Parallel execution
        all_samples = []
        all_energies = []
        best_energy = float('inf')
        convergence_count = 0
        
        # Use ThreadPoolExecutor in Jupyter environments
        if 'ipykernel' in sys.modules:
            executor_class = ThreadPoolExecutor
        else:
            executor_class = ProcessPoolExecutor
            
        with executor_class(max_workers=parallel_workers) as executor:
            # Submit tasks
            futures = []
            for i in range(parallel_workers):
                worker_reads = reads_per_worker + (1 if i < remaining_reads else 0)
                start_idx = i * reads_per_worker + min(i, remaining_reads)
                worker_warm_starts = warm_starts[start_idx:start_idx + worker_reads]
                
                future = executor.submit(
                    self._worker_annealing,
                    qubo_matrix,
                    worker_reads,
                    annealing_time,
                    worker_warm_starts
                )
                futures.append(future)
            
            # Collect results with early stopping
            for future in as_completed(futures):
                samples, energies = future.result()
                all_samples.extend(samples)
                all_energies.extend(energies)
                
                # Check for convergence
                current_best = min(energies)
                if current_best < best_energy:
                    best_energy = current_best
                    convergence_count = 0
                else:
                    convergence_count += 1
                
                # Early stopping condition
                if early_stopping and convergence_count >= 3:
                    logger.info(f"Early stopping: converged after {len(all_samples)} reads")
                    # Cancel remaining futures
                    for f in futures:
                        f.cancel()
                    break
        
        # Process results
        all_samples = np.array(all_samples)
        all_energies = np.array(all_energies)
        
        # Sort by energy
        sorted_idx = np.argsort(all_energies)
        all_samples = all_samples[sorted_idx]
        all_energies = all_energies[sorted_idx]
        
        # Find unique solutions
        unique_samples, unique_indices = np.unique(
            all_samples, axis=0, return_index=True
        )
        unique_energies = all_energies[unique_indices]
        
        return {
            'samples': all_samples,
            'energies': all_energies,
            'unique_samples': unique_samples,
            'unique_energies': unique_energies,
            'best_sample': all_samples[0],
            'best_energy': all_energies[0],
            'num_unique': len(unique_samples),
            'actual_reads': len(all_samples)
        }
    
    def _worker_annealing(self,
                          qubo_matrix: np.ndarray,
                          num_reads: int,
                          annealing_time: float,
                          initial_states: List[Optional[np.ndarray]]) -> Tuple[List, List]:
        """Worker function for parallel annealing."""
        samples = []
        energies = []
        
        for i in range(num_reads):
            # Adaptive temperature schedule
            if i < num_reads // 3:
                # High temperature exploration
                beta_schedule = np.linspace(0.1, 2.0, int(annealing_time))
            elif i < 2 * num_reads // 3:
                # Medium temperature refinement
                beta_schedule = np.linspace(0.5, 5.0, int(annealing_time))
            else:
                # Low temperature exploitation
                beta_schedule = np.linspace(1.0, 10.0, int(annealing_time))
            
            # Run single annealing
            sample, energy = self._single_annealing(
                qubo_matrix,
                beta_schedule,
                initial_states[i] if initial_states else None
            )
            
            samples.append(sample)
            energies.append(energy)
        
        return samples, energies
    
    def _single_annealing(self,
                          qubo_matrix: np.ndarray,
                          beta_schedule: np.ndarray,
                          initial_state: Optional[np.ndarray]) -> Tuple[np.ndarray, float]:
        """Single simulated annealing run with adaptive schedule."""
        n_vars = qubo_matrix.shape[0]
        
        # Initialize state
        if initial_state is not None:
            state = initial_state.copy()
        else:
            state = np.random.randint(0, 2, n_vars)
        
        # Calculate initial energy
        energy = state.T @ qubo_matrix @ state
        
        # Annealing process
        for beta in beta_schedule:
            # Random variable to flip
            flip_idx = np.random.randint(0, n_vars)
            
            # Calculate energy change
            delta_e = self._calculate_delta_energy(
                qubo_matrix, state, flip_idx
            )
            
            # Metropolis criterion
            if delta_e < 0 or np.random.random() < np.exp(-beta * delta_e):
                state[flip_idx] = 1 - state[flip_idx]
                energy += delta_e
        
        return state, energy
    
    def _calculate_delta_energy(self,
                                qubo_matrix: np.ndarray,
                                state: np.ndarray,
                                flip_idx: int) -> float:
        """Efficiently calculate energy change for single bit flip."""
        old_val = state[flip_idx]
        new_val = 1 - old_val
        
        # Energy change from diagonal term
        delta_e = qubo_matrix[flip_idx, flip_idx] * (new_val - old_val)
        
        # Energy change from off-diagonal terms
        for j in range(len(state)):
            if j != flip_idx and state[j] == 1:
                delta_e += 2 * qubo_matrix[flip_idx, j] * (new_val - old_val)
        
        return delta_e
    
    def _get_cache_key(self, qubo_matrix: np.ndarray) -> str:
        """Generate cache key from QUBO matrix."""
        # Use matrix statistics as key
        return f"{qubo_matrix.shape}_{np.sum(qubo_matrix):.6f}_{np.std(qubo_matrix):.6f}"
    
    def _update_cache(self, key: str, solution: Dict) -> None:
        """Update solution cache with LRU policy."""
        self.solution_cache[key] = {
            'best_sample': solution['best_sample'],
            'best_energy': solution['best_energy'],
            'timestamp': time.time()
        }
        
        # Maintain cache size
        if len(self.solution_cache) > self.cache_size:
            # Remove oldest entry
            oldest_key = min(
                self.solution_cache.keys(),
                key=lambda k: self.solution_cache[k]['timestamp']
            )
            del self.solution_cache[oldest_key]
    
    def get_performance_summary(self) -> Dict:
        """Get performance statistics."""
        if not self.performance_history:
            return {}
        
        times = [p['time'] for p in self.performance_history]
        energies = [p['best_energy'] for p in self.performance_history]
        
        return {
            'avg_time': np.mean(times),
            'std_time': np.std(times),
            'min_time': np.min(times),
            'max_time': np.max(times),
            'avg_energy': np.mean(energies),
            'cache_hit_rate': len([p for p in self.performance_history 
                                  if p['time'] < np.mean(times) * 0.5]) / len(self.performance_history)
        }
    
    def _solve_dwave(self,
                     qubo_matrix: np.ndarray,
                     num_reads: int,
                     annealing_time: float,
                     chain_strength: float,
                     initial_states: Optional[List[np.ndarray]]) -> Dict:
        """Solve using D-Wave with optimizations."""
        # Convert to QUBO dictionary format
        qubo_dict = {}
        n_vars = qubo_matrix.shape[0]
        
        for i in range(n_vars):
            for j in range(i, n_vars):
                if qubo_matrix[i, j] != 0:
                    qubo_dict[(i, j)] = qubo_matrix[i, j]
        
        # Prepare parameters
        params = {
            'num_reads': num_reads,
            'annealing_time': annealing_time,
            'chain_strength': chain_strength,
            'auto_scale': True
        }
        
        # Add initial states if provided
        if initial_states:
            params['initial_state'] = {
                i: int(initial_states[0][i]) for i in range(n_vars)
            }
        
        # Submit to D-Wave
        response = self.sampler.sample_qubo(qubo_dict, **params)
        
        # Process response
        samples = []
        energies = []
        
        for sample, energy in response.data(['sample', 'energy']):
            sample_array = np.array([sample[i] for i in range(n_vars)])
            samples.append(sample_array)
            energies.append(energy)
        
        samples = np.array(samples)
        energies = np.array(energies)
        
        # Sort by energy
        sorted_idx = np.argsort(energies)
        samples = samples[sorted_idx]
        energies = energies[sorted_idx]
        
        return {
            'samples': samples,
            'energies': energies,
            'unique_samples': samples,
            'unique_energies': energies,
            'best_sample': samples[0],
            'best_energy': energies[0],
            'num_unique': len(samples),
            'actual_reads': len(samples)
        }