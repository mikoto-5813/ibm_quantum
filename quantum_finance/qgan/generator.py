# quantum_finance/qgan/generator.py

import os
import warnings
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Union, Dict, List

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import (
    QiskitRuntimeService,
    Session,
    Sampler,
)

class QuantumGenerator:
    """
    Enhanced Quantum Generator for qGAN with improved feature extraction.
    
    * Uses ParameterVector for efficient template circuit creation
    * Automatic backend switching between local/cloud based on backend name
    * Enhanced quantum feature extraction for better financial data representation
    * Noise mitigation techniques for robust training
    """

    def __init__(
        self,
        num_qubits: int = 4,
        circuit_depth: int = 3,  # Increased depth for better expressivity
        backend: str = "local",
        shots: int = 512,  # Increased shots for better statistics
        output_dim: int = 21,
    ):
        """
        Initialize the Quantum Generator.
        
        Args:
            num_qubits: Number of qubits in the quantum circuit
            circuit_depth: Depth of the variational quantum circuit
            backend: Backend to use ('local', 'qasm_simulator', or IBM backend name)
            shots: Number of measurement shots
            output_dim: Dimension of the output (number of financial assets)
        """
        self.num_qubits = num_qubits
        self.circuit_depth = circuit_depth
        self.backend_name = backend
        self.shots = shots
        self.output_dim = output_dim
        self.num_params = self._calculate_parameters()

        # ──────────────────────────────────────────────
        # 1. Create variational circuit template
        # ──────────────────────────────────────────────
        self.theta = ParameterVector("θ", self.num_params)
        self.template_circuit = self._create_enhanced_variational_circuit(self.theta)

        # ──────────────────────────────────────────────
        # 2. Automatic backend detection and setup
        # ──────────────────────────────────────────────
        backend_lc = (backend or "local").lower()
        self.session: Optional[Session] = None
        self.sampler: Optional[Sampler] = None

        LOCAL_KEYS = {
            "local",
            "qasm_simulator",
            "aer_simulator",
            "statevector_simulator",
            "aer_statevector",
        }

        if backend_lc in LOCAL_KEYS or backend_lc.startswith(("local", "aer")):
            # Local Aer simulator (automatically uses GPU if available)
            self.backend = AerSimulator(method="statevector")
            print(f"✅ Using local AerSimulator")
        else:
            # Try IBM Runtime, fallback to local if unavailable
            try:
                service = QiskitRuntimeService(
                    token=os.getenv("IBM_QUANTUM_TOKEN"),
                    channel="ibm_quantum",
                )
                self.session = Session(
                    service=service,
                    backend=service.backend(backend),
                )
                self.sampler = Sampler(
                    session=self.session,
                    options={"shots": shots},
                )
                self.backend = self.session.backend
                print(f"✅ Connected to IBM Quantum: {backend}")
            except Exception as err:
                warnings.warn(
                    f"Runtime backend '{backend}' unavailable ({err}). "
                    f"Fallback to local AerSimulator.",
                    RuntimeWarning,
                )
                self.backend = AerSimulator(method="statevector")

        # ──────────────────────────────────────────────
        # 3. Enhanced classical post-processor
        # ──────────────────────────────────────────────
        # Calculate enhanced feature dimension
        quantum_feature_dim = self._calculate_quantum_feature_dim()
        
        self.post_processor = nn.Sequential(
            nn.Linear(quantum_feature_dim, 64),
            nn.LeakyReLU(0.2),  # Better gradient flow than ReLU
            nn.BatchNorm1d(64),
            nn.Linear(64, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),  # Reduced dropout for better training
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, self.output_dim),
            nn.Tanh(),  # Output in [-1, 1] range for financial returns
        )

    def _calculate_parameters(self) -> int:
        """
        Calculate the total number of quantum parameters for parameterized gates.
        
        Returns:
            Total number of parameters needed for the quantum circuit
        """
        # Single-qubit gates: 2 params per qubit per layer (RY, RZ)
        single_qubit_params = 2 * self.num_qubits * self.circuit_depth
        
        # Two-qubit gates: varies by layer pattern
        two_qubit_params = 0
        for layer in range(self.circuit_depth - 1):  # No entanglement on last layer
            if layer % 3 == 0:
                # Linear connectivity
                two_qubit_params += self.num_qubits - 1
            elif layer % 3 == 1:
                # Circular connectivity
                two_qubit_params += self.num_qubits
            else:
                # All-to-all or structured
                if self.num_qubits <= 4:
                    # All pairs
                    two_qubit_params += self.num_qubits * (self.num_qubits - 1) // 2
                else:
                    # Nearest + next-nearest
                    two_qubit_params += (self.num_qubits - 1) // 2 + 1  # Nearest
                    two_qubit_params += self.num_qubits  # Next-nearest
        
        return single_qubit_params + two_qubit_params

    def _calculate_quantum_feature_dim(self) -> int:
        """
        Calculate dimension of quantum features extracted from measurement.
        
        Returns:
            Dimension of quantum feature vector
        """
        # Enhanced feature extraction:
        # - Individual qubit probabilities: num_qubits
        # - Pairwise correlations: num_qubits * (num_qubits - 1) // 2
        # - Parity measurements: 2 (even/odd)
        # - Entanglement features: num_qubits - 1
        
        individual_probs = self.num_qubits
        pairwise_corr = self.num_qubits * (self.num_qubits - 1) // 2
        parity_features = 2
        entanglement_features = max(1, self.num_qubits - 1)
        
        return individual_probs + pairwise_corr + parity_features + entanglement_features

    def _create_enhanced_variational_circuit(
        self, params: Union[torch.Tensor, ParameterVector]
    ) -> QuantumCircuit:
        """
        Create an enhanced variational quantum circuit with parameterized gates.
        
        Args:
            params: Quantum circuit parameters
            
        Returns:
            Parameterized quantum circuit with improved expressivity
        """
        qc = QuantumCircuit(self.num_qubits, self.num_qubits)
        param_idx = 0
        
        for layer in range(self.circuit_depth):
            # ──────────────────────────────────────────────
            # 1. Single-qubit rotation layer
            # ──────────────────────────────────────────────
            for q in range(self.num_qubits):
                qc.ry(params[param_idx], q)
                param_idx += 1
                qc.rz(params[param_idx], q)
                param_idx += 1
            
            # ──────────────────────────────────────────────
            # 2. Parameterized two-qubit gates for entanglement
            # ──────────────────────────────────────────────
            if layer < self.circuit_depth - 1:  # Skip entanglement on last layer
                if layer % 3 == 0:
                    # Parameterized XX rotation (Ising-type interaction)
                    for q in range(self.num_qubits - 1):
                        qc.rxx(params[param_idx], q, q + 1)
                        param_idx += 1
                elif layer % 3 == 1:
                    # Parameterized ZZ rotation (phase correlation)
                    for q in range(self.num_qubits):
                        next_q = (q + 1) % self.num_qubits
                        qc.rzz(params[param_idx], q, next_q)
                        param_idx += 1
                else:
                    # Mixed parameterized gates for complex correlations
                    if self.num_qubits <= 4:
                        # All-to-all with alternating RXX/RZZ
                        gate_count = 0
                        for q1 in range(self.num_qubits):
                            for q2 in range(q1 + 1, self.num_qubits):
                                if gate_count % 2 == 0:
                                    qc.rxx(params[param_idx], q1, q2)
                                else:
                                    qc.rzz(params[param_idx], q1, q2)
                                param_idx += 1
                                gate_count += 1
                    else:
                        # For larger systems, use nearest and next-nearest neighbor
                        # Nearest neighbor RXX
                        for q in range(0, self.num_qubits - 1, 2):
                            if q + 1 < self.num_qubits:
                                qc.rxx(params[param_idx], q, q + 1)
                                param_idx += 1
                        # Next-nearest neighbor RZZ
                        for q in range(self.num_qubits):
                            next_q = (q + 2) % self.num_qubits
                            if next_q != q:  # Avoid self-loops
                                qc.rzz(params[param_idx], q, next_q)
                                param_idx += 1
        
        qc.measure_all()
        return qc

    def _extract_enhanced_quantum_features(self, counts: Dict, shots: int) -> np.ndarray:
        """
        Extract comprehensive quantum features from measurement results.
        
        Args:
            counts: Dictionary of measurement outcomes
            shots: Total number of shots
            
        Returns:
            Enhanced feature vector capturing quantum correlations
        """
        feature_dim = self._calculate_quantum_feature_dim()
        features = np.zeros(feature_dim)
        idx = 0
        
        # ──────────────────────────────────────────────
        # 1. Individual qubit probabilities
        # ──────────────────────────────────────────────
        qubit_probs = np.zeros(self.num_qubits)
        for bitstring, count in counts.items():
            prob = count / shots
            bits = [int(b) for b in reversed(bitstring[:self.num_qubits])]
            for i, bit in enumerate(bits):
                if bit == 1:
                    qubit_probs[i] += prob
        
        features[idx:idx + self.num_qubits] = qubit_probs
        idx += self.num_qubits
        
        # ──────────────────────────────────────────────
        # 2. Pairwise correlations
        # ──────────────────────────────────────────────
        correlations = []
        for i in range(self.num_qubits):
            for j in range(i + 1, self.num_qubits):
                corr_ij = 0.0
                for bitstring, count in counts.items():
                    prob = count / shots
                    bits = [int(b) for b in reversed(bitstring[:self.num_qubits])]
                    if bits[i] == bits[j]:  # Same state
                        corr_ij += prob
                correlations.append(corr_ij)
        
        corr_len = len(correlations)
        features[idx:idx + corr_len] = correlations
        idx += corr_len
        
        # ──────────────────────────────────────────────
        # 3. Parity measurements
        # ──────────────────────────────────────────────
        even_parity = 0.0
        odd_parity = 0.0
        
        for bitstring, count in counts.items():
            prob = count / shots
            bits = [int(b) for b in reversed(bitstring[:self.num_qubits])]
            parity = sum(bits) % 2
            if parity == 0:
                even_parity += prob
            else:
                odd_parity += prob
        
        features[idx] = even_parity
        features[idx + 1] = odd_parity
        idx += 2
        
        # ──────────────────────────────────────────────
        # 4. Entanglement features (adjacent qubit correlations)
        # ──────────────────────────────────────────────
        entanglement_features = []
        for i in range(self.num_qubits - 1):
            ent_measure = 0.0
            for bitstring, count in counts.items():
                prob = count / shots
                bits = [int(b) for b in reversed(bitstring[:self.num_qubits])]
                # Measure correlation between adjacent qubits
                if bits[i] != bits[i + 1]:  # Different states indicate entanglement
                    ent_measure += prob
            entanglement_features.append(ent_measure)
        
        # Pad with zeros if needed
        while len(entanglement_features) < max(1, self.num_qubits - 1):
            entanglement_features.append(0.0)
        
        ent_len = len(entanglement_features)
        features[idx:idx + ent_len] = entanglement_features
        
        return features

    def _execute_batch_with_noise_mitigation(self, param_batch: np.ndarray) -> torch.FloatTensor:
        """
        Execute quantum circuits with noise mitigation techniques.
        
        Args:
            param_batch: Batch of parameter arrays
            
        Returns:
            Tensor of quantum features for each parameter set
        """
        if self.sampler is not None:
            # IBM Runtime: High-performance batch execution
            job = self.sampler.run(
                self.template_circuit,
                parameter_values=list(param_batch),
            )
            qpd_list = job.result().quasi_dists
            
            features_list = []
            for qpd in qpd_list:
                # Convert quasi-probability distribution to counts
                counts = {}
                total_shots = sum(qpd.values())
                for basis, prob in qpd.items():
                    bitstr = format(basis, f"0{self.num_qubits}b")
                    counts[bitstr] = int(prob * self.shots)
                
                features = self._extract_enhanced_quantum_features(counts, self.shots)
                features_list.append(features)
            
            features_array = np.array(features_list, dtype=np.float32)
            return torch.from_numpy(features_array)

        # Local execution with noise mitigation
        features_list = []
        for params in param_batch:
            # Multiple executions for noise averaging
            all_counts = []
            num_executions = 3 if self.shots >= 512 else 1  # Noise mitigation for high shot counts
            
            for _ in range(num_executions):
                bound_circuit = self.template_circuit.assign_parameters(params, inplace=False)
                result = self.backend.run(bound_circuit, shots=self.shots // num_executions).result()
                counts = result.get_counts()
                all_counts.append(counts)
            
            # Average the counts
            averaged_counts = self._average_counts(all_counts)
            features = self._extract_enhanced_quantum_features(averaged_counts, self.shots)
            features_list.append(features)
        
        features_array = np.array(features_list, dtype=np.float32)
        return torch.from_numpy(features_array)

    def _average_counts(self, counts_list: List[Dict]) -> Dict:
        """
        Average multiple count dictionaries for noise mitigation.
        
        Args:
            counts_list: List of count dictionaries
            
        Returns:
            Averaged count dictionary
        """
        averaged_counts = {}
        total_weight = len(counts_list)
        
        for counts in counts_list:
            for bitstring, count in counts.items():
                if bitstring not in averaged_counts:
                    averaged_counts[bitstring] = 0
                averaged_counts[bitstring] += count / total_weight
        
        # Convert back to integers
        averaged_counts = {k: int(v) for k, v in averaged_counts.items()}
        
        return averaged_counts

    def forward(self, latent_input: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the quantum generator.
        
        Args:
            latent_input: Latent space input (batch_size, latent_dim)
            params: Quantum circuit parameters
            
        Returns:
            Generated financial time series data
        """
        batch_size = latent_input.size(0)
        
        # Expand parameters for batch processing
        param_batch = params.unsqueeze(0).repeat(batch_size, 1).detach().cpu().numpy()
        
        # Execute quantum circuits with enhanced feature extraction
        quantum_features = self._execute_batch_with_noise_mitigation(param_batch)
        
        # Classical post-processing
        output = self.post_processor(quantum_features)
        
        return output

    def get_parameter_count(self) -> int:
        """
        Get total number of trainable parameters.
        
        Returns:
            Total parameter count (quantum + classical)
        """
        quantum_params = len(self.theta)
        classical_params = sum(p.numel() for p in self.post_processor.parameters())
        return quantum_params + classical_params

    def draw_circuit(self) -> str:
        """
        Draw the quantum circuit structure.
        
        Returns:
            ASCII representation of the quantum circuit
        """
        sample_params = np.random.normal(0, 0.1, len(self.theta))
        circuit = self.template_circuit.assign_parameters(sample_params, inplace=False)
        return circuit.draw(output="text", fold=-1).single_string()

    def get_circuit_info(self) -> Dict:
        """
        Get detailed information about the quantum circuit.
        
        Returns:
            Dictionary containing circuit information
        """
        return {
            "num_qubits": self.num_qubits,
            "circuit_depth": self.circuit_depth,
            "total_parameters": self.num_params,
            "quantum_feature_dim": self._calculate_quantum_feature_dim(),
            "backend": str(self.backend),
            "shots": self.shots,
            "gates_per_layer": f"Single: {2 * self.num_qubits}, Two-qubit: varies",
            "entanglement_pattern": "Parameterized (RXX/RZZ with learnable angles)",
        }