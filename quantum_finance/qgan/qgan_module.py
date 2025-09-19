import os
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_aer.primitives import Sampler
from qiskit_ibm_runtime import QiskitRuntimeService, Session
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import SamplerQNN


LATENT_DIM = 4        # size of the classical latent vector z
N_STOCKS = 10         # number of target stocks (after any PCA inverse)
PCA_DIM = 4           # compressed dimension; must be ≤ num_qubits
NUM_QUBITS = 4        # optimal here = PCA_DIM (1 qubit ↔ 1 dimension)
DEPTH = 3             # circuit repetitions (expressivity)
SHOTS = 256           # used only when Sampler backend is shot‑based


class QuantumGenerator(nn.Module):
    """Differentiable quantum generator using SamplerQNN + TorchConnector."""

    def __init__(
        self,
        num_qubits: int = NUM_QUBITS,
        circuit_depth: int = DEPTH,
        backend_name: str = "local_statevector",
        shots: int = SHOTS,
        pca_dim: int = PCA_DIM,
        out_dim: int = N_STOCKS,
    ) -> None:
        super().__init__()
        self.num_qubits = num_qubits
        self.out_dim = out_dim
        self.pca_dim = pca_dim

        # parameterised circuit
        self.theta = ParameterVector("θ", 2 * num_qubits * circuit_depth)
        self.latent_params = ParameterVector("z", num_qubits)  # latent mapped to RY angles

        qc = QuantumCircuit(num_qubits)
        # encode latent vector in first layer of RY rotations
        for q in range(num_qubits):
            qc.ry(self.latent_params[q], q)

        # variational layers
        off = 0
        for _ in range(circuit_depth):
            for q in range(num_qubits):
                qc.ry(self.theta[off], q)
                off += 1
            for q in range(num_qubits):
                qc.rz(self.theta[off], q)
                off += 1
            for q in range(num_qubits):
                qc.cx(q, (q + 1) % num_qubits)

        # sampler backend
        if backend_name.startswith("ibm_"):
            service = QiskitRuntimeService()
            session = Session(service=service, backend=service.backend(backend_name))
            sampler = Sampler(session=session, options={"shots": shots})
        else:
            sampler = Sampler(options={"shots": shots, "method": "statevector"})

        qnn = SamplerQNN(
            sampler=sampler,
            circuit=qc,
            input_params=self.latent_params,
            weight_params=self.theta,
            interpret=lambda b: np.array([int(bit) for bit in f"{b:0{num_qubits}b}"], dtype=float),
            output_shape=(num_qubits,),
        )
        # TorchConnector makes the QNN a torch layer with autograd
        self.q_layer = TorchConnector(qnn)

        # classical post‑processing
        self.post_net = nn.Sequential(
            nn.Linear(num_qubits, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Ensure latent size matches qubits; pad or truncate
        if z.shape[1] != self.num_qubits:
            if z.shape[1] < self.num_qubits:
                pad = torch.zeros((z.size(0), self.num_qubits - z.size(1)), device=z.device)
                z = torch.cat([z, pad], dim=1)
            else:
                z = z[:, : self.num_qubits]
        q_out = self.q_layer(z)
        return self.post_net(q_out)

    @property
    def num_params(self) -> int:  # for logging
        return sum(p.numel() for p in self.parameters())


class TimeSeriesDiscriminator(nn.Module):
    def __init__(self, in_dim: int = N_STOCKS, seq_len: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(in_dim, 32, kernel_size=1)
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, features) → treat each feature as channel, seq_len=1
        x = x.unsqueeze(2)  # (B, F, 1)
        x = self.conv(x).transpose(1, 2)  # (B, 1, 32)
        _, h = self.gru(x)
        return self.fc(h.squeeze(0))


class Evaluator:
    @staticmethod
    def kl_div(p: np.ndarray, q: np.ndarray) -> float:
        eps = 1e-10
        p, q = p + eps, q + eps
        return float(np.sum(p * np.log(p / q)))

    @staticmethod
    def tail_index(series: np.ndarray, quantile: float = 0.95) -> float:
        cut = np.quantile(series, quantile)
        tail = series[series > cut]
        return float(-1 / np.mean(np.log(tail / cut))) if len(tail) else 0.0

    @staticmethod
    def leverage_effect(returns: np.ndarray) -> float:
        vol = (returns ** 2)
        return float(np.corrcoef(vol[1:], returns[:-1])[0, 1])


class QGANTrainer:
    def __init__(
        self,
        generator: QuantumGenerator,
        discriminator: TimeSeriesDiscriminator,
        lr: float = 1e-3,
        latent_dim: int = LATENT_DIM,
        device: Optional[str] = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.G = generator.to(self.device)
        self.D = discriminator.to(self.device)
        self.latent_dim = latent_dim
        self.opt_G = optim.Adam(self.G.parameters(), lr=lr * 0.5)
        self.opt_D = optim.Adam(self.D.parameters(), lr=lr)
        self.bce = nn.BCELoss()

    def _sample_z(self, n: int) -> torch.Tensor:
        return torch.randn(n, self.latent_dim, device=self.device)

    def train(self, real: torch.Tensor, epochs: int = 100, batch: int = 32):
        real = real.to(self.device)
        n = real.size(0)
        for epoch in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch):
                idx = perm[i : i + batch]
                x_real = real[idx]
                b = x_real.size(0)

                # ----------------- Train D -----------------
                self.opt_D.zero_grad()
                y_real = torch.ones(b, 1, device=self.device)
                d_real = self.D(x_real)
                loss_d_real = self.bce(d_real, y_real)

                z = self._sample_z(b)
                x_fake = self.G(z).detach()
                y_fake = torch.zeros(b, 1, device=self.device)
                d_fake = self.D(x_fake)
                loss_d_fake = self.bce(d_fake, y_fake)

                loss_D = (loss_d_real + loss_d_fake) / 2
                loss_D.backward()
                self.opt_D.step()

                # ----------------- Train G -----------------
                self.opt_G.zero_grad()
                z = self._sample_z(b)
                x_fake = self.G(z)
                d_fake = self.D(x_fake)
                loss_G = self.bce(d_fake, y_real)
                loss_G.backward()
                self.opt_G.step()

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}: D={loss_D.item():.4f} G={loss_G.item():.4f}")

    def generate(self, n: int) -> np.ndarray:
        self.G.eval()
        with torch.no_grad():
            return self.G(self._sample_z(n)).cpu().numpy()
