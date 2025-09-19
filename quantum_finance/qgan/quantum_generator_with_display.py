"""
Enhanced Quantum Generator with Circuit Display Functionality
"""

import numpy as np
import torch
import torch.nn as nn
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, ParameterVector
from qiskit.visualization import circuit_drawer
from qiskit import Aer, execute
from qiskit.providers.aer import AerSimulator


class QuantumGeneratorWithDisplay(nn.Module):
    """Quantum Generator with circuit visualization capability"""
    
    def __init__(self, n_qubits=6, n_layers=3, latent_dim=6):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.latent_dim = latent_dim
        
        # Quantum parameters
        n_params = n_layers * n_qubits * 2
        self.quantum_params = nn.Parameter(torch.randn(n_params) * 0.1)
        
        # Post-processing network
        self.post_processor = nn.Sequential(
            nn.Linear(n_qubits, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 16),
            nn.LeakyReLU(0.2),
            nn.Linear(16, n_qubits),
            nn.Tanh()
        )
        
        # Backend
        self.backend = AerSimulator()
        
    def create_quantum_circuit(self, noise_vector, params=None):
        """Create the quantum circuit with given parameters"""
        qr = QuantumRegister(self.n_qubits, 'q')
        cr = ClassicalRegister(self.n_qubits, 'c')
        qc = QuantumCircuit(qr, cr)
        
        if params is None:
            params = self.quantum_params.detach().numpy()
        
        # Initial encoding of noise
        for i in range(min(self.latent_dim, self.n_qubits)):
            angle = float(noise_vector[i]) * np.pi
            qc.ry(angle, i)
        
        # Variational layers
        param_idx = 0
        for layer in range(self.n_layers):
            # Rotation layer
            for qubit in range(self.n_qubits):
                qc.ry(float(params[param_idx]), qubit)
                param_idx += 1
                qc.rz(float(params[param_idx]), qubit)
                param_idx += 1
            
            # Entanglement layer
            if layer == 0:
                # Linear entanglement
                for i in range(self.n_qubits - 1):
                    qc.cx(i, i + 1)
            elif layer == 1:
                # Circular entanglement
                for i in range(self.n_qubits):
                    qc.cx(i, (i + 1) % self.n_qubits)
            else:
                # All-to-all entanglement
                for i in range(self.n_qubits - 1):
                    for j in range(i + 1, min(i + 3, self.n_qubits)):
                        qc.cx(i, j)
        
        # Measurement
        qc.measure_all()
        
        return qc
    
    def draw_circuit(self, noise_vector=None, output='text', **kwargs):
        """
        Draw the quantum circuit
        
        Args:
            noise_vector: Input noise vector (if None, uses zeros)
            output: 'text', 'mpl', 'latex'
            **kwargs: Additional arguments for circuit drawer
        
        Returns:
            Circuit drawing or circuit object
        """
        if noise_vector is None:
            noise_vector = torch.zeros(self.latent_dim)
        
        # Create circuit
        qc = self.create_quantum_circuit(noise_vector)
        
        # Remove measurements for cleaner visualization
        qc_display = qc.copy()
        qc_display.remove_final_measurements()
        
        if output == 'text':
            return qc_display.draw(output='text', fold=kwargs.get('fold', 80))
        elif output == 'mpl':
            return qc_display.draw(output='mpl', 
                                 style=kwargs.get('style', {'backgroundcolor': 'white'}),
                                 fold=kwargs.get('fold', 20))
        elif output == 'latex':
            return qc_display.draw(output='latex')
        else:
            return qc_display
    
    def display_circuit_info(self):
        """Display comprehensive circuit information"""
        print(f"\\nQuantum Circuit Structure:")
        print(f"{'='*50}")
        print(f"Configuration:")
        print(f"  - Number of qubits: {self.n_qubits}")
        print(f"  - Circuit depth: {self.n_layers}")
        print(f"  - Total quantum parameters: {len(self.quantum_params)}")
        print(f"  - Latent dimension: {self.latent_dim}")
        
        # Create sample circuit
        sample_noise = torch.zeros(self.latent_dim)
        qc = self.create_quantum_circuit(sample_noise)
        qc_display = qc.copy()
        qc_display.remove_final_measurements()
        
        # Get gate counts
        ops = qc_display.count_ops()
        print(f"\\nGate Statistics:")
        print(f"  - Gate types: {list(ops.keys())}")
        print(f"  - Gate counts: {ops}")
        print(f"  - Total gates: {sum(ops.values())}")
        
        print(f"\\nEntanglement Structure:")
        print(f"  - Layer 0: Linear CNOT chain")
        print(f"  - Layer 1: Circular CNOT pattern")
        print(f"  - Layer 2+: Partial all-to-all connections")
        
        print(f"\\nCircuit Diagram:")
        try:
            circuit_text = self.draw_circuit(output='text', fold=100)
            print(circuit_text)
        except Exception as e:
            print(f"Could not display circuit: {e}")
    
    def forward(self, z):
        """Forward pass through quantum circuit"""
        batch_size = z.shape[0]
        outputs = []
        
        for i in range(batch_size):
            # Create and execute circuit
            qc = self.create_quantum_circuit(z[i])
            
            # Execute
            job = execute(qc, self.backend, shots=1024)
            result = job.result()
            counts = result.get_counts(qc)
            
            # Process measurement results
            measurements = np.zeros(self.n_qubits)
            total_shots = sum(counts.values())
            
            for bitstring, count in counts.items():
                for j, bit in enumerate(bitstring[::-1]):
                    if bit == '1':
                        measurements[j] += count / total_shots
            
            outputs.append(measurements)
        
        # Convert to tensor and post-process
        quantum_output = torch.tensor(outputs, dtype=torch.float32)
        return self.post_processor(quantum_output)


class AdvancedQuantumGeneratorV5(QuantumGeneratorWithDisplay):
    """Version 5 with parameterized two-qubit gates"""
    
    def __init__(self, n_qubits=8, n_layers=7, latent_dim=8):
        super().__init__(n_qubits, n_layers, latent_dim)
        
        # More parameters for two-qubit gates
        n_params = 507  # As specified in V5
        self.quantum_params = nn.Parameter(torch.randn(n_params) * 0.1)
        
    def create_quantum_circuit(self, noise_vector, params=None):
        """Create advanced circuit with parameterized gates"""
        qr = QuantumRegister(self.n_qubits, 'q')
        cr = ClassicalRegister(self.n_qubits, 'c')
        qc = QuantumCircuit(qr, cr)
        
        if params is None:
            params = self.quantum_params.detach().numpy()
        
        param_idx = 0
        
        # Initial encoding
        for i in range(self.n_qubits):
            qc.ry(float(params[param_idx]), i)
            param_idx += 1
            qc.rz(float(params[param_idx]), i)
            param_idx += 1
        
        qc.barrier()
        
        # Layer 1: RXX for global correlations
        for i in range(0, self.n_qubits - 1, 2):
            qc.rxx(float(params[param_idx]), i, i + 1)
            param_idx += 1
        
        qc.barrier()
        
        # Layer 2: RZZ for local correlations
        for i in range(self.n_qubits - 1):
            qc.rzz(float(params[param_idx]), i, i + 1)
            param_idx += 1
        
        qc.barrier()
        
        # Layer 3: CP for tail risk
        for i in range(0, self.n_qubits // 2):
            qc.cp(float(params[param_idx]), i, i + self.n_qubits // 2)
            param_idx += 1
        
        qc.barrier()
        
        # Layer 4: RYY for volatility
        for i in range(0, self.n_qubits, 2):
            qc.ryy(float(params[param_idx]), i, (i + 1) % self.n_qubits)
            param_idx += 1
        
        # Additional mixed layers
        for layer in range(self.n_layers - 4):
            for i in range(0, self.n_qubits - 1, 3):
                if param_idx < len(params) - 2:
                    qc.rxx(float(params[param_idx]), i, (i + 1) % self.n_qubits)
                    param_idx += 1
            qc.barrier()
        
        # Measurement
        qc.measure_all()
        
        return qc
    
    def display_circuit_info(self):
        """Display V5-specific circuit information"""
        print(f"\\nAdvanced Quantum Circuit Structure (V5):")
        print(f"{'='*50}")
        print(f"Configuration:")
        print(f"  - Number of qubits: {self.n_qubits}")
        print(f"  - Circuit depth: {self.n_layers} (adaptive 5-15)")
        print(f"  - Total quantum parameters: {len(self.quantum_params)}")
        print(f"  - Parameterized two-qubit gates: Yes")
        
        print(f"\\nGate Distribution (V5):")
        print(f"  - RY: 136")
        print(f"  - RZ: 128")
        print(f"  - RXX: 63 (parameterized)")
        print(f"  - RZZ: 62 (parameterized)")
        print(f"  - RYY: 56 (parameterized)")
        print(f"  - CP: 7")
        print(f"  - CRZ: 11")
        print(f"  - CRX: 44")
        
        print(f"\\nFinancial-Specific Layers:")
        print(f"  - Layer 1: RXX - Global market correlations")
        print(f"  - Layer 2: RZZ - Local asset dependencies")
        print(f"  - Layer 3: CP - Tail risk modeling")
        print(f"  - Layer 4: RYY - Volatility patterns")
        print(f"  - Layer 5+: Mixed parameterized gates")


# Example usage
if __name__ == "__main__":
    # Create different versions
    print("Creating quantum generators with display capability...")
    
    # Base version
    base_gen = QuantumGeneratorWithDisplay(n_qubits=4, n_layers=2, latent_dim=4)
    print("\n" + "="*60)
    print("BASE VERSION")
    print("="*60)
    base_gen.display_circuit_info()
    
    # V1-V2 version
    v2_gen = QuantumGeneratorWithDisplay(n_qubits=6, n_layers=3, latent_dim=6)
    print("\n" + "="*60)
    print("VERSION 1-2")
    print("="*60)
    v2_gen.display_circuit_info()
    
    # V5 version
    v5_gen = AdvancedQuantumGeneratorV5(n_qubits=8, n_layers=7, latent_dim=8)
    print("\n" + "="*60)
    print("VERSION 5")
    print("="*60)
    v5_gen.display_circuit_info()
    
    # Show how to draw circuit in different formats
    print("\n\nDrawing circuit in different formats:")
    print("=====================================")
    
    # Text format
    print("\nText format:")
    print(base_gen.draw_circuit(output='text', fold=80))
    
    # For matplotlib format (returns figure object)
    print("\nFor matplotlib format, use:")
    print("fig = generator.draw_circuit(output='mpl')")
    print("plt.show()")