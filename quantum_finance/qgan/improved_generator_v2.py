"""
Improved Quantum Generator v2 with Financial-Specific Features

This module implements an enhanced quantum generator specifically designed for
financial time series generation with improved tail risk modeling.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, List, Dict, Tuple
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, ParameterVector
from qiskit.quantum_info import Statevector
import logging

from .advanced_generator import AdvancedQuantumGenerator

logger = logging.getLogger(__name__)


class ImprovedQuantumGeneratorV2(AdvancedQuantumGenerator):
    """Quantum Generator with financial-specific circuit features and adaptive depth"""
    
    def __init__(self, num_qubits: int = 8, circuit_depth: int = 5,
                 backend: str = "aer_simulator", shots: int = 2048,
                 latent_dim: int = 8, output_dim: int = 12,
                 adaptive_depth: bool = True,
                 financial_encoding: bool = True):
        """
        Initialize improved generator with financial-specific features
        
        Args:
            num_qubits: Number of qubits
            circuit_depth: Base circuit depth
            backend: Backend to use
            shots: Number of measurement shots
            latent_dim: Dimension of latent space
            output_dim: Output dimension
            adaptive_depth: Whether to use adaptive circuit depth
            financial_encoding: Whether to use financial-specific encoding
        """
        self.adaptive_depth = adaptive_depth
        self.financial_encoding = financial_encoding
        
        # Calculate effective depth based on qubit count
        if adaptive_depth:
            depth_multiplier = 1 + (num_qubits // 4)
            effective_depth = circuit_depth * depth_multiplier
            logger.info(f"Using adaptive depth: {circuit_depth} -> {effective_depth}")
        else:
            effective_depth = circuit_depth
            
        # Initialize parent class
        super().__init__(num_qubits, effective_depth, backend, shots, latent_dim, output_dim)
        
        # Override circuit creation with financial-specific features
        self.template_circuit = self._create_financial_circuit(self.theta)
        
        # Enhanced feature extraction for financial data
        self._build_financial_post_processor()
        
        logger.info(f"Initialized Improved Quantum Generator v2")
        logger.info(f"  Financial encoding: {financial_encoding}")
        logger.info(f"  Adaptive depth: {adaptive_depth}")
        
    def _create_financial_circuit(self, params: ParameterVector) -> QuantumCircuit:
        """
        Create quantum circuit with financial-specific features
        
        Args:
            params: Parameter vector for the circuit
            
        Returns:
            Quantum circuit optimized for financial data generation
        """
        qc = QuantumCircuit(self.num_qubits, self.num_qubits)
        param_idx = 0
        
        if self.financial_encoding:
            # Amplitude encoding for better data representation
            for i in range(self.num_qubits):
                # Use RY for amplitude and RZ for phase encoding
                qc.ry(params[param_idx], i)
                param_idx += 1
                qc.rz(params[param_idx], i)
                param_idx += 1
            
            # Add controlled rotations for correlation encoding
            for i in range(self.num_qubits - 1):
                qc.crz(params[param_idx], i, i + 1)
                param_idx += 1
        else:
            # Standard encoding
            for i in range(self.num_qubits):
                qc.ry(params[param_idx], i)
                param_idx += 1
                qc.rz(params[param_idx], i)
                param_idx += 1
        
        for layer in range(self.circuit_depth):
            # Single-qubit layer with full parameterization
            for i in range(self.num_qubits):
                qc.ry(params[param_idx], i)
                param_idx += 1
                qc.rz(params[param_idx], i)
                param_idx += 1
            
            # Entangling layer with financial-specific patterns
            if layer < self.circuit_depth - 1:
                if layer == 0:
                    # Global correlations with RXX (market-wide effects)
                    self._add_global_correlation_layer(qc, params, param_idx)
                    param_idx += self._count_global_correlation_params()
                    
                elif layer == 1:
                    # Local correlations with RZZ (sector effects)
                    self._add_local_correlation_layer(qc, params, param_idx)
                    param_idx += self._count_local_correlation_params()
                    
                elif layer == 2:
                    # Tail risk modeling with controlled phases
                    self._add_tail_risk_layer(qc, params, param_idx)
                    param_idx += self._count_tail_risk_params()
                    
                elif layer == 3:
                    # Volatility clustering with RYY
                    self._add_volatility_layer(qc, params, param_idx)
                    param_idx += self._count_volatility_params()
                    
                else:
                    # Mixed entanglement for complex patterns
                    self._add_mixed_entanglement_layer(qc, params, param_idx, layer)
                    param_idx += self._count_mixed_entanglement_params()
        
        for i in range(self.num_qubits):
            qc.ry(params[param_idx], i)
            param_idx += 1
        
        # Add measurements
        qc.measure_all()
        
        return qc
    
    def _add_global_correlation_layer(self, qc: QuantumCircuit, params: ParameterVector, start_idx: int):
        """Add layer for global market correlations"""
        idx = start_idx
        # All-to-all RXX gates with distance-based strength
        for i in range(self.num_qubits):
            for j in range(i + 1, self.num_qubits):
                if self.num_qubits <= 6 or abs(i - j) <= 3:
                    # Strength decreases with distance
                    strength_factor = 1.0 / (1 + abs(i - j))
                    scaled_param = params[idx] * strength_factor
                    qc.rxx(scaled_param, i, j)
                    idx += 1
    
    def _add_local_correlation_layer(self, qc: QuantumCircuit, params: ParameterVector, start_idx: int):
        """Add layer for local/sector correlations"""
        idx = start_idx
        # Nearest and next-nearest neighbor RZZ
        for i in range(self.num_qubits):
            # Nearest neighbor
            j = (i + 1) % self.num_qubits
            qc.rzz(params[idx], i, j)
            idx += 1
            
            # Next-nearest neighbor for medium-range correlations
            if self.num_qubits > 3:
                k = (i + 2) % self.num_qubits
                qc.rzz(params[idx] * 0.5, i, k)  # Weaker correlation
                idx += 1
    
    def _add_tail_risk_layer(self, qc: QuantumCircuit, params: ParameterVector, start_idx: int):
        """Add layer specifically for tail risk modeling"""
        idx = start_idx
        # Use controlled phase gates for asymmetric effects
        center = self.num_qubits // 2
        
        # Star pattern with controlled phases
        for i in range(self.num_qubits):
            if i != center:
                qc.cp(params[idx], center, i)
                idx += 1
        
        # Additional CRZ gates for tail dependencies
        for i in range(0, self.num_qubits - 1, 2):
            qc.crz(params[idx], i, i + 1)
            idx += 1
    
    def _add_volatility_layer(self, qc: QuantumCircuit, params: ParameterVector, start_idx: int):
        """Add layer for volatility clustering effects"""
        idx = start_idx
        # Ring pattern with RYY gates
        for i in range(self.num_qubits):
            j = (i + 2) % self.num_qubits
            qc.ryy(params[idx], i, j)
            idx += 1
        
        # Additional gates for volatility persistence
        for i in range(0, self.num_qubits - 2, 2):
            qc.ryy(params[idx] * 0.7, i, i + 2)
            idx += 1
    
    def _add_mixed_entanglement_layer(self, qc: QuantumCircuit, params: ParameterVector, 
                                     start_idx: int, layer: int):
        """Add mixed entanglement for complex patterns"""
        idx = start_idx
        gate_count = 0
        
        for i in range(self.num_qubits):
            for j in range(i + 1, min(i + 4, self.num_qubits)):
                gate_type = (gate_count + layer) % 4
                if gate_type == 0:
                    qc.rxx(params[idx], i, j)
                elif gate_type == 1:
                    qc.rzz(params[idx], i, j)
                elif gate_type == 2:
                    qc.ryy(params[idx], i, j)
                else:
                    # Parameterized controlled rotation
                    qc.crx(params[idx], i, j)
                idx += 1
                gate_count += 1
    
    def _count_global_correlation_params(self) -> int:
        """Count parameters for global correlation layer"""
        if self.num_qubits <= 6:
            return self.num_qubits * (self.num_qubits - 1) // 2
        else:
            count = 0
            for i in range(self.num_qubits):
                for j in range(i + 1, self.num_qubits):
                    if abs(i - j) <= 3:
                        count += 1
            return count
    
    def _count_local_correlation_params(self) -> int:
        """Count parameters for local correlation layer"""
        if self.num_qubits > 3:
            return 2 * self.num_qubits  # Nearest + next-nearest
        else:
            return self.num_qubits  # Only nearest
    
    def _count_tail_risk_params(self) -> int:
        """Count parameters for tail risk layer"""
        star_params = self.num_qubits - 1
        crz_params = self.num_qubits // 2
        return star_params + crz_params
    
    def _count_volatility_params(self) -> int:
        """Count parameters for volatility layer"""
        ring_params = self.num_qubits
        persistence_params = max(0, (self.num_qubits - 2) // 2)
        return ring_params + persistence_params
    
    def _count_mixed_entanglement_params(self) -> int:
        """Count parameters for mixed entanglement layer"""
        count = 0
        for i in range(self.num_qubits):
            count += min(3, self.num_qubits - i - 1)
        return count
    
    def _calculate_parameters(self) -> int:
        """Calculate total parameters for financial circuit"""
        # Initial encoding
        if self.financial_encoding:
            initial_params = 2 * self.num_qubits + (self.num_qubits - 1)  # RY, RZ + CRZ
        else:
            initial_params = 2 * self.num_qubits
        
        # Single-qubit rotations
        single_qubit_params = 2 * self.num_qubits * self.circuit_depth
        
        # Two-qubit gates
        two_qubit_params = 0
        for layer in range(self.circuit_depth - 1):
            if layer == 0:
                two_qubit_params += self._count_global_correlation_params()
            elif layer == 1:
                two_qubit_params += self._count_local_correlation_params()
            elif layer == 2:
                two_qubit_params += self._count_tail_risk_params()
            elif layer == 3:
                two_qubit_params += self._count_volatility_params()
            else:
                two_qubit_params += self._count_mixed_entanglement_params()
        
        # Final layer
        final_params = self.num_qubits
        
        return initial_params + single_qubit_params + two_qubit_params + final_params
    
    def _build_financial_post_processor(self):
        """Build post-processor optimized for financial data"""
        quantum_feature_dim = self._calculate_quantum_feature_dim()
        
        # Enhanced architecture for financial time series
        self.post_processor = nn.Sequential(
            # Input processing
            nn.Linear(quantum_feature_dim, 256),
            nn.GELU(),  # Better for financial data than ReLU
            nn.BatchNorm1d(256),
            nn.Dropout(0.1),
            
            # Feature extraction layers
            nn.Linear(256, 512),
            nn.GELU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.1),
            
            # Bottleneck for regularization
            nn.Linear(512, 128),
            nn.GELU(),
            nn.BatchNorm1d(128),
            
            # Expansion for output
            nn.Linear(128, 256),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.05),
            
            # Output layer
            nn.Linear(256, self.output_dim),
            nn.Tanh()  # Returns in [-1, 1]
        )
        
        # Initialize with careful scaling for financial data
        for module in self.post_processor.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def get_circuit_info(self) -> Dict:
        """Get detailed information about the financial quantum circuit"""
        info = super().get_circuit_info()
        info.update({
            "circuit_type": "Financial-Specific HEA",
            "adaptive_depth": self.adaptive_depth,
            "financial_encoding": self.financial_encoding,
            "layer_types": [
                "Global Correlations (RXX)",
                "Local Correlations (RZZ)",
                "Tail Risk (CP, CRZ)",
                "Volatility (RYY)",
                "Mixed Patterns"
            ],
            "optimization": "Designed for financial time series generation"
        })
        return info
    
    def analyze_circuit_expressivity(self) -> Dict:
        """Analyze the expressivity of the quantum circuit"""
        # Create a sample circuit for analysis
        sample_params = np.random.uniform(-np.pi, np.pi, self._calculate_parameters())
        circuit = self.template_circuit.assign_parameters(sample_params, inplace=False)
        
        # Remove measurements for state vector analysis
        circuit_no_meas = circuit.remove_final_measurements(inplace=False)
        
        # Analyze circuit properties
        analysis = {
            "num_parameters": self._calculate_parameters(),
            "circuit_depth": circuit.depth(),
            "num_gates": len(circuit.data),
            "num_cnot_equiv": sum(1 for inst in circuit.data if inst[0].name in ['cx', 'cz', 'cy']),
            "num_parameterized_gates": sum(1 for inst in circuit.data if len(inst[0].params) > 0),
        }
        
        # Count gate types
        gate_counts = {}
        for inst in circuit.data:
            gate_name = inst[0].name
            if gate_name not in ['measure', 'barrier']:
                gate_counts[gate_name] = gate_counts.get(gate_name, 0) + 1
        
        analysis["gate_distribution"] = gate_counts
        
        return analysis
    
    def parameters(self):
        """Return all trainable parameters (for PyTorch optimizer compatibility)"""
        # Return post-processor parameters
        if hasattr(self, 'post_processor'):
            for param in self.post_processor.parameters():
                yield param
        
        # Also return quantum parameters if they exist as nn.Parameter
        if hasattr(self, 'quantum_params') and isinstance(self.quantum_params, torch.nn.Parameter):
            yield self.quantum_params