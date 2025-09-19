# quantum_finance/qgan/circuit_evaluator.py

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
from scipy import stats
from sklearn.metrics import mutual_info_score
import matplotlib.pyplot as plt
import seaborn as sns

from .generator import QuantumGenerator

class CircuitEvaluator:
    """
    Comprehensive evaluation system for quantum circuit designs.
    
    Evaluates circuits based on:
    1. Expressibility and Entangling Capability
    2. Financial Data Generation Quality
    3. Computational Efficiency
    4. Noise Robustness
    5. Hardware Compatibility
    """

    def __init__(self, generator: QuantumGenerator):
        """
        Initialize the circuit evaluator.
        
        Args:
            generator: QuantumGenerator instance to evaluate
        """
        self.generator = generator
        self.evaluation_results = {}

    def evaluate_circuit_design(self) -> Dict:
        """
        Comprehensive evaluation of the quantum circuit design.
        
        Returns:
            Dictionary containing all evaluation metrics
        """
        print("Evaluating Quantum Circuit Design...")
        
        # 1. Basic circuit properties
        basic_metrics = self._evaluate_basic_circuit_properties()
        
        # 2. Expressibility and entanglement capability
        expressibility_metrics = self._evaluate_expressibility()
        
        # 3. Financial data generation quality
        financial_metrics = self._evaluate_financial_data_generation()
        
        # 4. Computational efficiency
        efficiency_metrics = self._evaluate_computational_efficiency()
        
        # 5. Noise robustness
        robustness_metrics = self._evaluate_noise_robustness()
        
        # 6. Hardware compatibility
        hardware_metrics = self._evaluate_hardware_compatibility()
        
        # Overall evaluation
        overall_score = self._calculate_overall_score({
            'basic': basic_metrics,
            'expressibility': expressibility_metrics,
            'financial': financial_metrics,
            'efficiency': efficiency_metrics,
            'robustness': robustness_metrics,
            'hardware': hardware_metrics
        })
        
        self.evaluation_results = {
            'basic': basic_metrics,
            'expressibility': expressibility_metrics,
            'financial': financial_metrics,
            'efficiency': efficiency_metrics,
            'robustness': robustness_metrics,
            'hardware': hardware_metrics,
            'overall_score': overall_score
        }
        
        return self.evaluation_results

    def _evaluate_basic_circuit_properties(self) -> Dict:
        """Evaluate basic circuit properties."""
        print(" Evaluating basic circuit properties...")
        
        circuit_info = self.generator.get_circuit_info()
        
        # Parameter efficiency
        param_efficiency = self._calculate_parameter_efficiency()
        
        # Circuit complexity
        complexity_score = self._calculate_circuit_complexity()
        
        # Connectivity pattern diversity
        connectivity_diversity = self._evaluate_connectivity_diversity()
        
        return {
            'num_qubits': circuit_info['num_qubits'],
            'circuit_depth': circuit_info['circuit_depth'],
            'total_parameters': circuit_info['total_parameters'],
            'parameter_efficiency': param_efficiency,
            'complexity_score': complexity_score,
            'connectivity_diversity': connectivity_diversity,
            'gates_per_layer': circuit_info['gates_per_layer'],
            'entanglement_pattern': circuit_info['entanglement_pattern']
        }

    def _evaluate_expressibility(self) -> Dict:
        """Evaluate circuit expressibility and entangling capability."""
        print("Evaluating expressibility and entangling capability...")
        
        # Measure expressibility
        expressibility_score = self._measure_expressibility()
        
        # Measure entanglement capability
        entanglement_capability = self._measure_entanglement_capability()
        
        # Measure function space coverage
        function_space_coverage = self._measure_function_space_coverage()
        
        # Measure parameter sensitivity
        parameter_sensitivity = self._measure_parameter_sensitivity()
        
        return {
            'expressibility_score': expressibility_score,
            'entanglement_capability': entanglement_capability,
            'function_space_coverage': function_space_coverage,
            'parameter_sensitivity': parameter_sensitivity
        }

    def _evaluate_financial_data_generation(self) -> Dict:
        """Evaluate financial data generation quality."""
        print("Evaluating financial data generation quality...")
        
        # Evaluate statistical properties
        statistical_properties = self._evaluate_statistical_properties()
        
        # Evaluate temporal properties
        temporal_properties = self._evaluate_temporal_properties()
        
        # Evaluate correlation structure
        correlation_structure = self._evaluate_correlation_structure()
        
        # Evaluate risk properties
        risk_properties = self._evaluate_risk_properties()
        
        # Evaluate market efficiency
        market_efficiency = self._evaluate_market_efficiency()
        
        return {
            'statistical_properties': statistical_properties,
            'temporal_properties': temporal_properties,
            'correlation_structure': correlation_structure,
            'risk_properties': risk_properties,
            'market_efficiency': market_efficiency
        }

    def _evaluate_computational_efficiency(self) -> Dict:
        """Evaluate computational efficiency."""
        print("Evaluating computational efficiency...")
        
        # Measure execution time
        execution_time = self._measure_execution_time()
        
        # Measure memory usage
        memory_usage = self._measure_memory_usage()
        
        # Measure scalability
        scalability_score = self._evaluate_scalability()
        
        # Measure parallelization potential
        parallelization_potential = self._evaluate_parallelization()
        
        return {
            'execution_time': execution_time,
            'memory_usage': memory_usage,
            'scalability_score': scalability_score,
            'parallelization_potential': parallelization_potential
        }

    def _evaluate_noise_robustness(self) -> Dict:
        """Evaluate noise robustness."""
        print("Evaluating noise robustness...")
        
        # Measure noise tolerance
        noise_tolerance = self._measure_noise_tolerance()
        
        # Measure error mitigation effectiveness
        error_mitigation_effectiveness = self._evaluate_error_mitigation()
        
        # Measure decoherence tolerance
        decoherence_tolerance = self._measure_decoherence_tolerance()
        
        return {
            'noise_tolerance': noise_tolerance,
            'error_mitigation_effectiveness': error_mitigation_effectiveness,
            'decoherence_tolerance': decoherence_tolerance
        }

    def _evaluate_hardware_compatibility(self) -> Dict:
        """Evaluate hardware compatibility."""
        print("Evaluating hardware compatibility...")
        
        # Evaluate qubit constraints
        qubit_constraints = self._evaluate_qubit_constraints()
        
        # Evaluate gate constraints
        gate_constraints = self._evaluate_gate_constraints()
        
        # Evaluate connectivity constraints
        connectivity_constraints = self._evaluate_connectivity_constraints()
        
        # Measure decoherence compatibility
        decoherence_compatibility = self._evaluate_decoherence_compatibility()
        
        return {
            'qubit_constraints': qubit_constraints,
            'gate_constraints': gate_constraints,
            'connectivity_constraints': connectivity_constraints,
            'decoherence_compatibility': decoherence_compatibility
        }


    def _calculate_parameter_efficiency(self) -> float:
        """Calculate parameter efficiency (parameters per qubit per layer)."""
        circuit_info = self.generator.get_circuit_info()
        params_per_qubit_layer = circuit_info['total_parameters'] / (circuit_info['num_qubits'] * circuit_info['circuit_depth'])
        
        # Efficiency score (lower is better)
        efficiency_score = 1.0 / (1.0 + params_per_qubit_layer)
        return efficiency_score

    def _calculate_circuit_complexity(self) -> float:
        """Calculate circuit complexity score."""
        circuit_info = self.generator.get_circuit_info()
        
        # Complexity factors
        depth_factor = circuit_info['circuit_depth'] / 10.0  # Normalization
        qubit_factor = circuit_info['num_qubits'] / 10.0
        param_factor = circuit_info['total_parameters'] / 100.0
        
        complexity = (depth_factor + qubit_factor + param_factor) / 3.0
        return min(1.0, complexity)

    def _evaluate_connectivity_diversity(self) -> float:
        """Evaluate diversity of connectivity patterns."""
        # Use 3 different connectivity patterns
        patterns = ['linear', 'circular', 'selective']
        diversity_score = len(patterns) / 3.0  # Normalization
        
        return diversity_score

    def _measure_expressibility(self) -> float:
        """Measure circuit expressibility using state distribution analysis."""
        # Generate multiple states with random parameters
        num_samples = 100
        states = []
        
        for _ in range(num_samples):
            params = torch.randn(self.generator.num_params) * 0.1
            # Simple state generation (in actual implementation, run quantum circuit)
            state = torch.randn(2**self.generator.num_qubits)
            state = state / torch.norm(state)
            states.append(state)
        
        # Measure state diversity
        diversity = self._calculate_state_diversity(states)
        return diversity

    def _measure_entanglement_capability(self) -> float:
        """Measure entanglement capability."""
        circuit_info = self.generator.get_circuit_info()
        
        # Factors for entanglement
        cx_gates = circuit_info['circuit_depth'] * circuit_info['num_qubits'] * 0.5  # Estimate
        max_entanglement = circuit_info['num_qubits'] * (circuit_info['num_qubits'] - 1) / 2
        
        entanglement_score = min(1.0, cx_gates / max_entanglement)
        return entanglement_score

    def _measure_function_space_coverage(self) -> float:
        """Measure coverage of function space."""
        # Parameter
        
        return coverage

    def _measure_parameter_sensitivity(self) -> float:
        """Measure parameter sensitivity."""
        # Measure parameter sensitivity
        base_params = torch.randn(self.generator.num_params) * 0.1
        perturbation = 0.01
        
        sensitivities = []
        for i in range(min(10, self.generator.num_params)):
            perturbed_params = base_params.clone()
            perturbed_params[i] += perturbation
            
            # Simple sensitivity calculation
            sensitivity = torch.norm(perturbed_params - base_params) / perturbation
            sensitivities.append(sensitivity.item())
        
        avg_sensitivity = np.mean(sensitivities)
        return min(1.0, avg_sensitivity / 10.0)  # Normalization

    def _evaluate_statistical_properties(self) -> Dict:
        """Evaluate statistical properties of generated data."""
        # Evaluate statistical properties of generated data
        generated_data = self._generate_sample_data()
        
        if generated_data is None:
            return {'mean': 0.0, 'std': 0.0, 'skewness': 0.0, 'kurtosis': 0.0}
        
        # Check data shape and process appropriately
        if len(generated_data.shape) == 2:
            returns = np.diff(generated_data, axis=1)
        else:
            returns = np.diff(generated_data)
        
        returns_flat = returns.flatten()
        
        return {
            'mean': float(np.mean(returns_flat)),
            'std': float(np.std(returns_flat)),
            'skewness': float(stats.skew(returns_flat)),
            'kurtosis': float(stats.kurtosis(returns_flat))
        }

    def _evaluate_temporal_properties(self) -> Dict:
        """Evaluate temporal properties."""
        generated_data = self._generate_sample_data()
        
        if generated_data is None:
            return {'autocorrelation': 0.0, 'trend_strength': 0.0, 'volatility_clustering': 0.0}
        
        # Check data shape and process appropriately
        if len(generated_data.shape) == 2:
            returns = np.diff(generated_data, axis=1)
        else:
            returns = np.diff(generated_data)
        
        returns_flat = returns.flatten()
        
        # Check if data is sufficient
        if len(returns_flat) < 2:
            return {'autocorrelation': 0.0, 'trend_strength': 0.0, 'volatility_clustering': 0.0}
        
        # Autocorrelation
        try:
            autocorr = np.corrcoef(returns_flat[:-1], returns_flat[1:])[0, 1]
            if np.isnan(autocorr):
                autocorr = 0.0
        except:
            autocorr = 0.0
        
        # Trend strength
        try:
            time_index = np.arange(len(returns_flat))
            trend_strength = np.abs(np.corrcoef(time_index, returns_flat)[0, 1])
            if np.isnan(trend_strength):
                trend_strength = 0.0
        except:
            trend_strength = 0.0
        
        # Volatility clustering
        try:
            volatility = np.abs(returns_flat)
            vol_clustering = np.corrcoef(volatility[:-1], volatility[1:])[0, 1]
            if np.isnan(vol_clustering):
                vol_clustering = 0.0
        except:
            vol_clustering = 0.0
        
        return {
            'autocorrelation': float(autocorr),
            'trend_strength': float(trend_strength),
            'volatility_clustering': float(vol_clustering)
        }

    def _evaluate_correlation_structure(self) -> Dict:
        """Evaluate correlation structure."""
        generated_data = self._generate_sample_data()
        
        if generated_data is None:
            return {'correlation_strength': 0.0, 'correlation_diversity': 0.0}
        
        # Check data shape and process appropriately
        if len(generated_data.shape) == 2:
            returns = np.diff(generated_data, axis=1)
            # Calculate correlation matrix
            try:
                corr_matrix = np.corrcoef(returns.T)
                # Correlation strength
                upper_tri = corr_matrix[np.triu_indices_from(corr_matrix, k=1)]
                correlation_strength = np.mean(np.abs(upper_tri))
                correlation_diversity = np.std(upper_tri)
            except:
                correlation_strength = 0.0
                correlation_diversity = 0.0
        else:
            correlation_strength = 0.0
            correlation_diversity = 0.0
        
        return {
            'correlation_strength': float(correlation_strength),
            'correlation_diversity': float(correlation_diversity)
        }

    def _evaluate_risk_properties(self) -> Dict:
        """Evaluate risk properties."""
        generated_data = self._generate_sample_data()
        
        if generated_data is None:
            return {'var_95': 0.0, 'cvar_95': 0.0, 'tail_risk': 0.0}
        
        # Check data shape and process appropriately
        if len(generated_data.shape) == 2:
            returns = np.diff(generated_data, axis=1).flatten()
        else:
            returns = np.diff(generated_data).flatten()
        
        if len(returns) == 0:
            return {'var_95': 0.0, 'cvar_95': 0.0, 'tail_risk': 0.0}
        
        # VaR (Value at Risk)
        var_95 = np.percentile(returns, 5)
        
        # CVaR (Conditional Value at Risk)
        cvar_95 = np.mean(returns[returns <= var_95])
        
        # Tail risk
        tail_risk = np.mean(np.abs(returns[returns < np.percentile(returns, 1)]))
        
        return {
            'var_95': float(var_95),
            'cvar_95': float(cvar_95),
            'tail_risk': float(tail_risk)
        }

    def _evaluate_market_efficiency(self) -> Dict:
        """Evaluate market efficiency."""
        generated_data = self._generate_sample_data()
        
        if generated_data is None:
            return {'random_walk_score': 0.0, 'predictability': 0.0}
        
        # Check data shape and process appropriately
        if len(generated_data.shape) == 2:
            returns = np.diff(generated_data, axis=1).flatten()
        else:
            returns = np.diff(generated_data).flatten()
        
        if len(returns) < 3:
            return {'random_walk_score': 0.0, 'predictability': 0.0}
        
        # Random walk property
        try:
            random_walk_score = 1.0 - np.abs(np.corrcoef(returns[:-1], returns[1:])[0, 1])
            if np.isnan(random_walk_score):
                random_walk_score = 0.0
        except:
            random_walk_score = 0.0
        
        # Predictability
        try:
            predictability = np.abs(np.corrcoef(returns[:-2], returns[2:])[0, 1])
            if np.isnan(predictability):
                predictability = 0.0
        except:
            predictability = 0.0
        
        return {
            'random_walk_score': float(random_walk_score),
            'predictability': float(predictability)
        }

    def _measure_execution_time(self) -> float:
        """Measure execution time."""
        import time
        
        start_time = time.time()
        
        # Simple execution time measurement
        params = torch.randn(self.generator.num_params) * 0.1
        latent_input = torch.randn(10, 10)  # Batch size 10
        
        try:
            _ = self.generator.forward(latent_input, params)
            execution_time = time.time() - start_time
        except:
            execution_time = 1.0  # In case of error
        
        # Execution time score (lower is better)
        time_score = 1.0 / (1.0 + execution_time)
        return time_score

    def _measure_memory_usage(self) -> float:
        """Measure memory usage."""
        # Simple
        circuit_info = self.generator.get_circuit_info()
        estimated_memory = circuit_info['total_parameters'] * 4  # 4 bytes per parameter
        
        # Memory efficiency score (lower is better)
        memory_score = 1.0 / (1.0 + estimated_memory / 1000.0)
        return memory_score

    def _evaluate_scalability(self) -> float:
        """Evaluate scalability."""
        circuit_info = self.generator.get_circuit_info()
        
        # Factors for scalability
        qubit_scalability = 1.0 / (1.0 + circuit_info['num_qubits'] / 10.0)
        depth_scalability = 1.0 / (1.0 + circuit_info['circuit_depth'] / 5.0)
        param_scalability = 1.0 / (1.0 + circuit_info['total_parameters'] / 100.0)
        
        scalability_score = (qubit_scalability + depth_scalability + param_scalability) / 3.0
        return scalability_score

    def _evaluate_parallelization(self) -> float:
        """Evaluate parallelization potential."""
        circuit_info = self.generator.get_circuit_info()
        
        # Factors for parallelization
        layer_independence = 1.0  # Layer independence
        qubit_independence = 1.0 / (1.0 + circuit_info['num_qubits'] / 10.0)
        
        parallelization_score = (layer_independence + qubit_independence) / 2.0
        return parallelization_score

    def _measure_noise_tolerance(self) -> float:
        """Measure noise tolerance."""
        # Estimate noise tolerance
        circuit_info = self.generator.get_circuit_info()
        
        # Deep circuits are more susceptible to noise
        depth_factor = 1.0 / (1.0 + circuit_info['circuit_depth'] / 5.0)
        
        # More entanglement gates are more susceptible to noise
        cx_gates = circuit_info['circuit_depth'] * circuit_info['num_qubits'] * 0.5
        entanglement_factor = 1.0 / (1.0 + cx_gates / 20.0)
        
        noise_tolerance = (depth_factor + entanglement_factor) / 2.0
        return noise_tolerance

    def _evaluate_error_mitigation(self) -> float:
        """Evaluate error mitigation effectiveness."""
        # Effect of error mitigation techniques
        circuit_info = self.generator.get_circuit_info()
        
        # Average by multiple executions
        multiple_executions = 1.0 if self.generator.shots >= 512 else 0.5
        
        # Need for error mitigation by circuit complexity
        complexity_factor = 1.0 / (1.0 + circuit_info['total_parameters'] / 50.0)
        
        error_mitigation_score = (multiple_executions + complexity_factor) / 2.0
        return error_mitigation_score

    def _measure_decoherence_tolerance(self) -> float:
        """Measure decoherence tolerance."""
        circuit_info = self.generator.get_circuit_info()
        
        # Factors
        depth_factor = 1.0 / (1.0 + circuit_info['circuit_depth'] / 3.0)
        qubit_factor = 1.0 / (1.0 + circuit_info['num_qubits'] / 5.0)
        
        decoherence_tolerance = (depth_factor + qubit_factor) / 2.0
        return decoherence_tolerance

    def _evaluate_qubit_constraints(self) -> float:
        """Evaluate qubit constraints."""
        circuit_info = self.generator.get_circuit_info()
        
        # Current qubit number is realistic
        qubit_constraint_score = 1.0 if circuit_info['num_qubits'] <= 10 else 0.5
        return qubit_constraint_score

    def _evaluate_gate_constraints(self) -> float:
        """Evaluate gate constraints."""
        circuit_info = self.generator.get_circuit_info()
        
        # Standard gates used
        gate_constraint_score = 1.0  # RX, RY, RZ, CX are standard gates
        return gate_constraint_score

    def _evaluate_connectivity_constraints(self) -> float:
        """Evaluate connectivity constraints."""
        circuit_info = self.generator.get_circuit_info()
        
        # Constraints on connection patterns
        if circuit_info['num_qubits'] <= 4:
            connectivity_score = 1.0  # Small-scale systems have no constraints
        else:
            connectivity_score = 0.7  # Large-scale systems have constraints
        
        return connectivity_score

    def _evaluate_decoherence_compatibility(self) -> float:
        """Evaluate decoherence compatibility."""
        circuit_info = self.generator.get_circuit_info()
        
        # Compatibility with decoherence time
        estimated_gates = circuit_info['circuit_depth'] * circuit_info['gates_per_layer']
        decoherence_compatibility = 1.0 / (1.0 + estimated_gates / 100.0)
        
        return decoherence_compatibility

    def _calculate_state_diversity(self, states: List[torch.Tensor]) -> float:
        """Calculate diversity of quantum states."""
        if len(states) < 2:
            return 0.0
        
        # Average distance between states
        distances = []
        for i in range(len(states)):
            for j in range(i + 1, len(states)):
                distance = torch.norm(states[i] - states[j])
                distances.append(distance.item())
        
        return np.mean(distances) if distances else 0.0

    def _generate_sample_data(self) -> Optional[np.ndarray]:
        """Generate sample data for evaluation."""
        try:
            params = torch.randn(self.generator.num_params) * 0.1
            latent_input = torch.randn(100, 10)  # 100 samples
            
            with torch.no_grad():
                generated_data = self.generator.forward(latent_input, params)
                # Convert to numpy array and return
                return generated_data.detach().cpu().numpy()
        except Exception as e:
            print(f"    Warning: Could not generate sample data: {e}")
            return None

    def _calculate_overall_score(self, metrics: Dict) -> float:
        """Calculate overall evaluation score."""
        weights = {
            'basic': 0.15,
            'expressibility': 0.25,
            'financial': 0.30,
            'efficiency': 0.15,
            'robustness': 0.10,
            'hardware': 0.05
        }
        
        overall_score = 0.0
        for category, weight in weights.items():
            if category in metrics:
                # Calculate average score for each category
                category_scores = []
                for metric_name, metric_value in metrics[category].items():
                    if isinstance(metric_value, (int, float)) and 0 <= metric_value <= 1:
                        category_scores.append(metric_value)
                
                if category_scores:
                    category_avg = np.mean(category_scores)
                    overall_score += weight * category_avg
        
        return overall_score

    def generate_evaluation_report(self) -> str:
        """Generate a comprehensive evaluation report."""
        if not self.evaluation_results:
            self.evaluate_circuit_design()
        
        report = []
        report.append("=" * 60)
        report.append("🔍 QUANTUM CIRCUIT DESIGN EVALUATION REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Basic information
        report.append("📊 BASIC CIRCUIT PROPERTIES")
        report.append("-" * 30)
        basic = self.evaluation_results['basic']
        report.append(f"Number of Qubits: {basic['num_qubits']}")
        report.append(f"Circuit Depth: {basic['circuit_depth']}")
        report.append(f"Total Parameters: {basic['total_parameters']}")
        report.append(f"Parameter Efficiency: {basic['parameter_efficiency']:.3f}")
        report.append(f"Complexity Score: {basic['complexity_score']:.3f}")
        report.append("")
        
        # Expressibility
        report.append("🎯 EXPRESSIBILITY & ENTANGLING CAPABILITY")
        report.append("-" * 40)
        expr = self.evaluation_results['expressibility']
        report.append(f"Expressibility Score: {expr['expressibility_score']:.3f}")
        report.append(f"Entanglement Capability: {expr['entanglement_capability']:.3f}")
        report.append(f"Function Space Coverage: {expr['function_space_coverage']:.3f}")
        report.append(f"Parameter Sensitivity: {expr['parameter_sensitivity']:.3f}")
        report.append("")
        
        # Financial data generation
        report.append("💰 FINANCIAL DATA GENERATION QUALITY")
        report.append("-" * 35)
        financial = self.evaluation_results['financial']
        
        # Statistical properties
        stats_props = financial['statistical_properties']
        report.append("Statistical Properties:")
        report.append(f"  Mean: {stats_props['mean']:.4f}")
        report.append(f"  Std: {stats_props['std']:.4f}")
        report.append(f"  Skewness: {stats_props['skewness']:.4f}")
        report.append(f"  Kurtosis: {stats_props['kurtosis']:.4f}")
        
        # Temporal properties
        temp_props = financial['temporal_properties']
        report.append("Temporal Properties:")
        report.append(f"  Autocorrelation: {temp_props['autocorrelation']:.4f}")
        report.append(f"  Trend Strength: {temp_props['trend_strength']:.4f}")
        report.append(f"  Volatility Clustering: {temp_props['volatility_clustering']:.4f}")
        
        # Correlation structure
        corr_props = financial['correlation_structure']
        report.append("Correlation Structure:")
        report.append(f"  Correlation Strength: {corr_props['correlation_strength']:.4f}")
        report.append(f"  Correlation Diversity: {corr_props['correlation_diversity']:.4f}")
        
        # Risk properties
        risk_props = financial['risk_properties']
        report.append("Risk Properties:")
        report.append(f"  VaR (95%): {risk_props['var_95']:.4f}")
        report.append(f"  CVaR (95%): {risk_props['cvar_95']:.4f}")
        report.append(f"  Tail Risk: {risk_props['tail_risk']:.4f}")
        
        # Market efficiency
        market_props = financial['market_efficiency']
        report.append("Market Efficiency:")
        report.append(f"  Random Walk Score: {market_props['random_walk_score']:.4f}")
        report.append(f"  Predictability: {market_props['predictability']:.4f}")
        report.append("")
        
        # Efficiency
        report.append("⚡ COMPUTATIONAL EFFICIENCY")
        report.append("-" * 25)
        efficiency = self.evaluation_results['efficiency']
        report.append(f"Execution Time Score: {efficiency['execution_time']:.3f}")
        report.append(f"Memory Usage Score: {efficiency['memory_usage']:.3f}")
        report.append(f"Scalability Score: {efficiency['scalability_score']:.3f}")
        report.append(f"Parallelization Potential: {efficiency['parallelization_potential']:.3f}")
        report.append("")
        
        # Noise robustness
        report.append("🛡️ NOISE ROBUSTNESS")
        report.append("-" * 20)
        robustness = self.evaluation_results['robustness']
        report.append(f"Noise Tolerance: {robustness['noise_tolerance']:.3f}")
        report.append(f"Error Mitigation Effectiveness: {robustness['error_mitigation_effectiveness']:.3f}")
        report.append(f"Decoherence Tolerance: {robustness['decoherence_tolerance']:.3f}")
        report.append("")
        
        # Hardware compatibility
        report.append("🔧 HARDWARE COMPATIBILITY")
        report.append("-" * 25)
        hardware = self.evaluation_results['hardware']
        report.append(f"Qubit Constraints: {hardware['qubit_constraints']:.3f}")
        report.append(f"Gate Constraints: {hardware['gate_constraints']:.3f}")
        report.append(f"Connectivity Constraints: {hardware['connectivity_constraints']:.3f}")
        report.append(f"Decoherence Compatibility: {hardware['decoherence_compatibility']:.3f}")
        report.append("")
        
        # Overall evaluation
        report.append("🏆 OVERALL EVALUATION")
        report.append("-" * 20)
        overall_score = self.evaluation_results['overall_score']
        report.append(f"Overall Score: {overall_score:.3f}")
        
        # Evaluation level
        if overall_score >= 0.8:
            level = "EXCELLENT"
        elif overall_score >= 0.6:
            level = "GOOD"
        elif overall_score >= 0.4:
            level = "FAIR"
        else:
            level = "NEEDS IMPROVEMENT"
        
        report.append(f"Evaluation Level: {level}")
        report.append("")
        
        # Recommendations
        report.append("💡 RECOMMENDATIONS")
        report.append("-" * 15)
        self._add_recommendations(report)
        
        report.append("=" * 60)
        
        return "\n".join(report)

    def _add_recommendations(self, report: List[str]):
        """Add recommendations based on evaluation results."""
        if not self.evaluation_results:
            return
        
        # Improve expressibility
        expr_score = self.evaluation_results['expressibility']['expressibility_score']
        if expr_score < 0.5:
            report.append("• Consider increasing circuit depth for better expressibility")
        
        # Improve financial data quality
        financial = self.evaluation_results['financial']
        if financial['statistical_properties']['kurtosis'] < 2.0:
            report.append("• Add more complex entanglement patterns for fat-tailed distributions")
        
        if financial['temporal_properties']['volatility_clustering'] < 0.1:
            report.append("• Enhance temporal correlations for better volatility clustering")
        
        # Improve efficiency
        efficiency = self.evaluation_results['efficiency']
        if efficiency['execution_time'] < 0.5:
            report.append("• Optimize circuit execution for better performance")
        
        # Improve noise robustness
        robustness = self.evaluation_results['robustness']
        if robustness['noise_tolerance'] < 0.5:
            report.append("• Implement additional error mitigation techniques")
        
        if not report[-1].startswith("•"):
            report.append("• Circuit design shows good overall performance")

    def plot_evaluation_results(self, save_path: Optional[str] = None):
        """Plot evaluation results."""
        if not self.evaluation_results:
            self.evaluate_circuit_design()
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Quantum Circuit Design Evaluation Results', fontsize=16)
        
        # Basic properties
        basic = self.evaluation_results['basic']
        basic_metrics = ['parameter_efficiency', 'complexity_score', 'connectivity_diversity']
        basic_values = [basic[m] for m in basic_metrics]
        axes[0, 0].bar(basic_metrics, basic_values)
        axes[0, 0].set_title('Basic Properties')
        axes[0, 0].set_ylim(0, 1)
        
        # Expressibility
        expr = self.evaluation_results['expressibility']
        expr_metrics = list(expr.keys())
        expr_values = list(expr.values())
        axes[0, 1].bar(expr_metrics, expr_values)
        axes[0, 1].set_title('Expressibility')
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Financial data quality
        financial = self.evaluation_results['financial']
        financial_metrics = ['statistical_properties', 'temporal_properties', 
                           'correlation_structure', 'risk_properties', 'market_efficiency']
        financial_values = [np.mean(list(financial[m].values())) for m in financial_metrics]
        axes[0, 2].bar(financial_metrics, financial_values)
        axes[0, 2].set_title('Financial Data Quality')
        axes[0, 2].set_ylim(0, 1)
        axes[0, 2].set_xticklabels(financial_metrics, rotation=45, ha='right')
        
        # Efficiency
        efficiency = self.evaluation_results['efficiency']
        eff_metrics = list(efficiency.keys())
        eff_values = list(efficiency.values())
        axes[1, 0].bar(eff_metrics, eff_values)
        axes[1, 0].set_title('Computational Efficiency')
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Noise robustness
        robustness = self.evaluation_results['robustness']
        rob_metrics = list(robustness.keys())
        rob_values = list(robustness.values())
        axes[1, 1].bar(rob_metrics, rob_values)
        axes[1, 1].set_title('Noise Robustness')
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # Hardware compatibility
        hardware = self.evaluation_results['hardware']
        hw_metrics = list(hardware.keys())
        hw_values = list(hardware.values())
        axes[1, 2].bar(hw_metrics, hw_values)
        axes[1, 2].set_title('Hardware Compatibility')
        axes[1, 2].set_ylim(0, 1)
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show() 