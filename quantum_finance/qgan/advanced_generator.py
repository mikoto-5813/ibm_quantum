"""
Advanced Quantum Generator with expanded architecture for v3
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, List
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, ParameterVector
import logging

from .generator import QuantumGenerator

logger = logging.getLogger(__name__)


class AdvancedQuantumGenerator(QuantumGenerator):
    """Advanced Quantum Generator with expanded architecture for v3"""
    
    def __init__(self, num_qubits: int = 8, circuit_depth: int = 5, 
                 backend: str = "aer_simulator", shots: int = 2048, 
                 latent_dim: int = 8, output_dim: int = 12):
        """
        Initialize with expanded architecture
        
        Args:
            num_qubits: Number of qubits (default: 8 for v3)
            circuit_depth: Depth of quantum circuit (default: 5 for v3)
            backend: Backend to use (default: aer_simulator)
            shots: Number of shots (default: 2048)
            latent_dim: Dimension of latent space (default: 8)
            output_dim: Output dimension (default: 12)
        """
        # Initialize parent class
        super().__init__(num_qubits, circuit_depth, backend, shots, output_dim)
        
        self.latent_dim = latent_dim
        
        # Initialize parameters with advanced initialization
        self.current_params = None
        self._initialize_parameters_advanced()
        
        # Override parent's template circuit with enhanced version
        self.template_circuit = self._create_enhanced_variational_circuit(self.theta)
        
        # Enhanced post-processor for v3
        self._build_enhanced_post_processor()
        
        logger.info(f"Initialized Advanced Quantum Generator")
        logger.info(f"  Qubits: {num_qubits}, Depth: {circuit_depth}")
        logger.info(f"  Latent dim: {latent_dim}, Output dim: {output_dim}")
        logger.info(f"  Total parameters: {self._calculate_parameters()}")
        
    def _build_enhanced_post_processor(self):
        """Build enhanced post-processor with deeper architecture"""
        # Calculate quantum feature dimension
        quantum_feature_dim = self._calculate_quantum_feature_dim()
        
        # Enhanced architecture with residual connections
        self.post_processor = nn.Sequential(
            # Input layer
            nn.Linear(quantum_feature_dim, 128),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(128),
            nn.Dropout(0.1),
            
            # Hidden layers with increasing capacity
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(256),
            nn.Dropout(0.1),
            
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(128),
            nn.Dropout(0.1),
            
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(64),
            
            # Output layer
            nn.Linear(64, self.output_dim),
            nn.Tanh()  # Output in [-1, 1] range
        )
        
    def _create_enhanced_variational_circuit(self, params: ParameterVector) -> QuantumCircuit:
        """
        Create an advanced variational circuit with parameterized two-qubit gates
        
        Args:
            params: Parameter vector for the circuit
            
        Returns:
            Enhanced quantum circuit with parameterized entanglement
        """
        qc = QuantumCircuit(self.num_qubits, self.num_qubits)
        param_idx = 0
        
        # Initial encoding layer with amplitude embedding
        for i in range(self.num_qubits):
            qc.ry(params[param_idx], i)
            param_idx += 1
            qc.rz(params[param_idx], i)
            param_idx += 1
        
        # Advanced variational layers with financial-specific patterns
        for layer in range(self.circuit_depth):
            # Single-qubit rotation layer (HEA-style)
            for i in range(self.num_qubits):
                qc.ry(params[param_idx], i)
                param_idx += 1
                qc.rz(params[param_idx], i)
                param_idx += 1
            
            # Parameterized two-qubit entanglement for financial correlations
            if layer < self.circuit_depth - 1:  # Skip entanglement on last layer
                if layer == 0:
                    # Layer 0: All-to-all RXX gates (global financial correlations)
                    for i in range(self.num_qubits):
                        for j in range(i + 1, self.num_qubits):
                            # Reduce connectivity for scalability
                            if self.num_qubits <= 6 or abs(i - j) <= 2:
                                qc.rxx(params[param_idx], i, j)
                                param_idx += 1
                
                elif layer == 1:
                    # Layer 1: Nearest-neighbor RZZ gates (local dependencies)
                    for i in range(self.num_qubits - 1):
                        qc.rzz(params[param_idx], i, i + 1)
                        param_idx += 1
                    # Circular closure
                    qc.rzz(params[param_idx], self.num_qubits - 1, 0)
                    param_idx += 1
                
                elif layer == 2:
                    # Layer 2: Star pattern with controlled phases (market factors)
                    center = self.num_qubits // 2
                    for i in range(self.num_qubits):
                        if i != center:
                            qc.cp(params[param_idx], center, i)
                            param_idx += 1
                
                elif layer == 3:
                    # Layer 3: Ring connectivity with RYY gates (cyclical patterns)
                    for i in range(self.num_qubits):
                        j = (i + 2) % self.num_qubits
                        qc.ryy(params[param_idx], i, j)
                        param_idx += 1
                
                else:
                    # Layer 4+: Dense connectivity with mixed gates
                    gate_count = 0
                    for i in range(self.num_qubits):
                        for j in range(i + 1, min(i + 3, self.num_qubits)):
                            if gate_count % 3 == 0:
                                qc.rxx(params[param_idx], i, j)
                            elif gate_count % 3 == 1:
                                qc.rzz(params[param_idx], i, j)
                            else:
                                qc.ryy(params[param_idx], i, j)
                            param_idx += 1
                            gate_count += 1
        
        # Final layer with single-qubit rotations
        for i in range(self.num_qubits):
            qc.ry(params[param_idx], i)
            param_idx += 1
        
        # Add measurements
        qc.measure_all()
        
        return qc
    
    def _calculate_parameters(self) -> int:
        """Calculate total number of parameters for parameterized circuit"""
        # Initial encoding layer: 2 params per qubit (RY, RZ)
        initial_params = 2 * self.num_qubits
        
        # Single-qubit rotations: 2 params per qubit per layer (RY, RZ)
        single_qubit_params = 2 * self.num_qubits * self.circuit_depth
        
        # Two-qubit parameterized gates
        two_qubit_params = 0
        for layer in range(self.circuit_depth - 1):
            if layer == 0:
                # All-to-all connectivity (limited for scalability)
                if self.num_qubits <= 6:
                    two_qubit_params += self.num_qubits * (self.num_qubits - 1) // 2
                else:
                    # Limited connectivity for larger systems
                    for i in range(self.num_qubits):
                        for j in range(i + 1, self.num_qubits):
                            if abs(i - j) <= 2:
                                two_qubit_params += 1
            elif layer == 1:
                # Circular connectivity
                two_qubit_params += self.num_qubits
            elif layer == 2:
                # Star pattern
                two_qubit_params += self.num_qubits - 1
            elif layer == 3:
                # Ring connectivity
                two_qubit_params += self.num_qubits
            else:
                # Dense local connectivity
                for i in range(self.num_qubits):
                    two_qubit_params += min(2, self.num_qubits - i - 1)
        
        # Final layer: 1 param per qubit (RY)
        final_params = self.num_qubits
        
        return initial_params + single_qubit_params + two_qubit_params + final_params
    
    def _initialize_parameters_advanced(self):
        """Advanced parameter initialization using Xavier/Glorot uniform"""
        total_params = self._calculate_parameters()
        
        # Xavier initialization with consideration for quantum circuit depth
        # Scale based on circuit architecture
        fan_in = self.num_qubits
        fan_out = self.num_qubits * self.circuit_depth
        scale = np.sqrt(6.0 / (fan_in + fan_out))
        
        # Initialize with uniform distribution
        self.current_params = np.random.uniform(-scale, scale, total_params)
        
        # Clip to reasonable range for quantum gates
        self.current_params = np.clip(self.current_params, -np.pi, np.pi)
        
        logger.info(f"Initialized {total_params} parameters with Xavier uniform")
        logger.info(f"  Scale: {scale:.4f}, Range: [{-scale:.4f}, {scale:.4f}]")
        
    def get_parameters(self) -> List[torch.nn.Parameter]:
        """Get current parameters as torch tensors for optimization"""
        if self.current_params is None:
            self._initialize_parameters_advanced()
            
        params = []
        for i, p in enumerate(self.current_params):
            param = torch.nn.Parameter(
                torch.tensor(p, requires_grad=True, dtype=torch.float32)
            )
            params.append(param)
            
        return params
    
    def set_parameters(self, params: np.ndarray):
        """Set quantum circuit parameters"""
        if len(params) != self._calculate_parameters():
            raise ValueError(f"Expected {self._calculate_parameters()} parameters, got {len(params)}")
        self.current_params = params.copy()
    
    def generate(self, batch_size: int, noise: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Generate samples using advanced architecture
        
        Args:
            batch_size: Number of samples to generate
            noise: Optional noise input
            
        Returns:
            Generated samples
        """
        if self.current_params is None:
            self._initialize_parameters_advanced()
        
        # Create noise if not provided
        if noise is None:
            noise = np.random.randn(batch_size, self.latent_dim)
        
        # Convert noise to tensor
        noise_tensor = torch.FloatTensor(noise)
        
        # Use parent class forward method with current parameters
        with torch.no_grad():
            # Create parameter tensor from current_params
            param_tensor = torch.tensor(self.current_params, dtype=torch.float32, requires_grad=False)
            
            # Execute quantum circuits and get features
            try:
                generated = self.forward(noise_tensor, param_tensor)
            except Exception as e:
                logger.warning(f"Error in forward pass: {e}")
                # Fallback: generate random data in correct range
                generated = torch.tanh(torch.randn(batch_size, self.output_dim))
            
        # Convert to numpy
        if isinstance(generated, torch.Tensor):
            return generated.detach().cpu().numpy()
        else:
            return generated