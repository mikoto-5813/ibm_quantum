import numpy as np
import pandas as pd
import time
import os
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

class DWaveAnnealer:
    """
    D-Wave quantum annealer interface for portfolio optimization.
    
    This class provides methods to solve QUBO problems using D-Wave's
    quantum annealing hardware or hybrid solvers.
    """
    
    def __init__(self, 
                 token: str = None, 
                 solver_name: str = "Advantage_system4.1"):
        """
        Initialize D-Wave annealer interface.
        
        Args:
            token (str): D-Wave API token (if None, uses env variable)
            solver_name (str): Name of D-Wave solver to use
        """
        self.token = token
        self.solver_name = solver_name
        self.client = None
        self.solver = None
        self.is_hybrid = False
        self.is_simulated = False
        
        # Try to connect to D-Wave
        self._initialize_dwave()
        
        logger.info(f"Initialized DWaveAnnealer with solver {solver_name}")
        
    def _initialize_dwave(self):
        """
        Initialize connection to D-Wave system.
        """
        try:
            # Try to import D-Wave Ocean SDK
            from dwave.system import DWaveSampler, EmbeddingComposite, LeapHybridSampler
            from dimod import BinaryQuadraticModel
            
            # Set token from argument or environment variable
            if self.token:
                os.environ['DWAVE_API_TOKEN'] = self.token
            else:
                self.token = os.environ.get('DWAVE_API_TOKEN')
                if not self.token:
                    logger.warning("No D-Wave API token provided. Please set DWAVE_API_TOKEN environment variable.")
                    logger.warning("Using simulated annealing instead of D-Wave quantum annealer.")
                    
                    # Import simulated annealing modules as fallback
                    from dimod import SimulatedAnnealingSampler
                    self.client = SimulatedAnnealingSampler()
                    self.is_simulated = True
                    return
            
            # Connect to D-Wave
            if "hybrid" in self.solver_name.lower():
                # Use hybrid solver for large problems
                logger.info("Using D-Wave hybrid solver")
                self.client = LeapHybridSampler(token=self.token)
                self.is_hybrid = True
                self.is_simulated = False
            else:
                # Use QPU solver with embedding
                logger.info(f"Using D-Wave QPU solver: {self.solver_name}")
                self.client = EmbeddingComposite(DWaveSampler(token=self.token, solver=self.solver_name))
                self.is_hybrid = False
                self.is_simulated = False
            
            logger.info("Successfully connected to D-Wave system")
        except ImportError:
            logger.error("Could not import D-Wave Ocean SDK. Please install with 'pip install dwave-ocean-sdk'")
            logger.warning("Using simulated annealing instead of D-Wave quantum annealer.")
            
            try:
                # Try to import simulated annealing modules as fallback
                from dimod import SimulatedAnnealingSampler
                self.client = SimulatedAnnealingSampler()
                self.is_simulated = True
            except ImportError:
                logger.error("Could not import dimod. Please install with 'pip install dimod'")
                self.client = None
                self.is_simulated = True
        except Exception as e:
            logger.error(f"Error connecting to D-Wave system: {e}")
            logger.warning("Using simulated annealing instead of D-Wave quantum annealer.")
            
            try:
                # Try to import simulated annealing modules as fallback
                from dimod import SimulatedAnnealingSampler
                self.client = SimulatedAnnealingSampler()
                self.is_simulated = True
                self.is_hybrid = False
            except ImportError:
                logger.error("Could not import dimod. Please install with 'pip install dimod'")
                self.client = None
                self.is_simulated = True
                self.is_hybrid = False
    
    def prepare_problem(self, qubo_matrix: np.ndarray) -> Tuple:
        """
        Prepare QUBO problem and embedding.
        
        Args:
            qubo_matrix (np.ndarray): QUBO matrix
            
        Returns:
            Tuple: Prepared problem and metadata
        """
        try:
            from dimod import BinaryQuadraticModel
            
            # Convert QUBO matrix to dictionary format
            qubo_dict = {}
            n = qubo_matrix.shape[0]
            
            for i in range(n):
                for j in range(i, n):  # Include only upper triangular elements
                    if qubo_matrix[i, j] != 0:
                        qubo_dict[(i, j)] = qubo_matrix[i, j]
            
            # Create BinaryQuadraticModel
            bqm = BinaryQuadraticModel.from_qubo(qubo_dict)
            
            logger.info(f"Prepared QUBO problem with {n} variables and {len(qubo_dict)} non-zero terms")
            
            return (bqm, n, qubo_dict)
        except Exception as e:
            logger.error(f"Error preparing QUBO problem: {e}")
            return (None, qubo_matrix.shape[0], {})
    
    def solve(self, 
            qubo_matrix: np.ndarray, 
            num_reads: int = 1000, 
            annealing_time: float = 20.0, 
            chain_strength: float = 1.5,
            initial_states: Optional[List[np.ndarray]] = None) -> Dict:
        """
        Solve QUBO on D-Wave.
        
        Args:
            qubo_matrix (np.ndarray): QUBO matrix
            num_reads (int): Number of samples/reads
            annealing_time (float): Annealing time in microseconds
            chain_strength (float): Chain strength for embedding
            
        Returns:
            Dict: Results of quantum computation
        """
        if self.client is None:
            logger.error("No D-Wave client available")
            return {"success": False, "error": "No D-Wave client available"}
        
        # Prepare problem
        bqm, n, qubo_dict = self.prepare_problem(qubo_matrix)
        
        if bqm is None:
            logger.error("Failed to prepare QUBO problem")
            return {"success": False, "error": "Failed to prepare QUBO problem"}
        
        # Set parameters based on solver type
        try:
            start_time = time.time()
            
            if self.is_hybrid:
                # Hybrid solver uses different parameters
                logger.info("Solving with hybrid solver...")
                response = self.client.sample(bqm, time_limit=annealing_time)
            elif self.is_simulated:
                # Simulated annealing
                logger.info("Solving with simulated annealing...")
                if initial_states is not None and len(initial_states) > 0:
                    # Use initial states for better convergence
                    logger.info(f"Using {len(initial_states)} initial states")
                    response = self.client.sample(bqm, 
                                                num_reads=num_reads,
                                                initial_states=initial_states)
                else:
                    response = self.client.sample(bqm, num_reads=num_reads)
            else:
                # QPU solver with embedding
                logger.info("Solving with QPU...")
                response = self.client.sample(bqm, 
                                           num_reads=num_reads, 
                                           annealing_time=annealing_time,
                                           chain_strength=chain_strength)
            
            # Calculate computation time
            computation_time = time.time() - start_time
            
            # Get the results
            samples = []
            energies = []
            num_occurrences = []
            
            # Process all solutions
            for sample, energy, occurrence in zip(response.record.sample, 
                                               response.record.energy,
                                               response.record.num_occurrences):
                samples.append(sample)
                energies.append(energy)
                num_occurrences.append(occurrence)
            
            logger.info(f"Solved QUBO problem in {computation_time:.2f} seconds")
            logger.info(f"Got {len(samples)} unique solutions")
            
            # Return results
            return {
                "success": True,
                "samples": samples,
                "energies": energies,
                "num_occurrences": num_occurrences,
                "computation_time": computation_time,
                "problem_size": n,
                "is_simulated": self.is_simulated,
                "is_hybrid": self.is_hybrid
            }
        except Exception as e:
            logger.error(f"Error solving QUBO problem: {e}")
            return {"success": False, "error": str(e)}
    
    def process_results(self, raw_results: Dict, qubo_size: int) -> np.ndarray:
        """
        Process annealing results.
        
        Args:
            raw_results (Dict): Raw results from solver
            qubo_size (int): Size of QUBO problem
            
        Returns:
            np.ndarray: Processed binary solution
        """
        if not raw_results.get("success", False):
            logger.error(f"Processing failed results: {raw_results.get('error', 'Unknown error')}")
            return np.zeros(qubo_size)
        
        # Get best solution (lowest energy)
        samples = raw_results["samples"]
        energies = raw_results["energies"]
        
        # Find the sample with the lowest energy
        best_idx = np.argmin(energies)
        best_sample = samples[best_idx]
        best_energy = energies[best_idx]
        
        logger.info(f"Best solution has energy: {best_energy}")
        
        # Convert to numpy array
        solution = np.array(best_sample)
        
        return solution
    
    def get_solution_statistics(self, results: Dict) -> Dict:
        """
        Get solution statistics.
        
        Args:
            results (Dict): Results from solver
            
        Returns:
            Dict: Solution statistics
        """
        if not results.get("success", False):
            return {"success": False, "error": results.get("error", "Unknown error")}
        
        # Get all solutions
        samples = results["samples"]
        energies = results["energies"]
        num_occurrences = results["num_occurrences"]
        
        # Calculate statistics
        stats = {
            "num_solutions": len(samples),
            "min_energy": min(energies),
            "max_energy": max(energies),
            "mean_energy": np.mean(energies),
            "std_energy": np.std(energies),
            "total_occurrences": sum(num_occurrences),
            "computation_time": results["computation_time"],
            "problem_size": results["problem_size"],
            "solver_type": "simulated" if results["is_simulated"] else "hybrid" if results["is_hybrid"] else "qpu"
        }
        
        # Calculate energy histogram
        energy_counts = defaultdict(int)
        for energy, count in zip(energies, num_occurrences):
            energy_counts[energy] += count
        
        stats["energy_histogram"] = dict(energy_counts)
        
        # Calculate solution diversity (Hamming distance between solutions)
        if len(samples) > 1:
            hamming_distances = []
            for i in range(len(samples)):
                for j in range(i+1, len(samples)):
                    hamming_distances.append(np.sum(samples[i] != samples[j]))
            
            stats["min_hamming_distance"] = min(hamming_distances)
            stats["max_hamming_distance"] = max(hamming_distances)
            stats["mean_hamming_distance"] = np.mean(hamming_distances)
        
        return stats


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Test the DWave annealer
    np.random.seed(42)
    
    # Create a small QUBO problem for testing
    n = 10
    qubo_matrix = np.random.normal(0, 1, (n, n))
    qubo_matrix = (qubo_matrix + qubo_matrix.T) / 2  # Make symmetric
    
    # Initialize annealer
    # Note: You would need to provide your D-Wave token for actual quantum annealing
    # For testing, it will fall back to simulated annealing
    annealer = DWaveAnnealer()
    
    # Solve problem
    results = annealer.solve(qubo_matrix, num_reads=100, annealing_time=20.0)
    
    if results["success"]:
        # Process results
        solution = annealer.process_results(results, n)
        print(f"Solution: {solution}")
        
        # Get statistics
        stats = annealer.get_solution_statistics(results)
        print(f"Solution statistics:")
        for key, value in stats.items():
            if not isinstance(value, dict):  # Skip printing the histogram
                print(f"  {key}: {value}")
    else:
        print(f"Error: {results.get('error', 'Unknown error')}")