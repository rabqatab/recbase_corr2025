from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List


try:  # Optional heavy dependency
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as e:  # pragma: no cover - import-time guard
    torch = None  # type: ignore
    nn = object  # type: ignore
    F = None  # type: ignore
    _IMPORT_ERROR = e
else:
    _IMPORT_ERROR = None


@dataclass
class QuantizationOutput:
    quantized: "torch.Tensor"
    indices: "torch.Tensor"
    commitment_loss: "torch.Tensor"
    codebook_loss: "torch.Tensor"
    perplexity: "torch.Tensor"


class VectorQuantizer(nn.Module):  # type: ignore[misc]
    def __init__(self, codebook_size: int, embedding_dim: int, commitment_weight: float = 0.25):
        if _IMPORT_ERROR is not None:
            raise ImportError(
                "torch is required for VectorQuantizer but could not be imported"
            ) from _IMPORT_ERROR
        super().__init__()
        self.codebook_size = codebook_size
        self.embedding_dim = embedding_dim
        self.commitment_weight = commitment_weight
        self.codebook = nn.Embedding(codebook_size, embedding_dim)
        self.codebook.weight.data.uniform_(-1 / codebook_size, 1 / codebook_size)

    def forward(self, x: "torch.Tensor") -> QuantizationOutput:
        flat_x = x.view(-1, self.embedding_dim)
        distances = torch.cdist(flat_x, self.codebook.weight)
        indices = torch.argmin(distances, dim=1)
        quantized_flat = self.codebook(indices)
        quantized = quantized_flat.view_as(x)

        codebook_loss = F.mse_loss(quantized.detach(), x)
        commitment_loss = F.mse_loss(quantized, x.detach())
        quantized = x + (quantized - x).detach()

        counts = torch.bincount(indices, minlength=self.codebook_size).float()
        probs = counts / counts.sum().clamp(min=1.0)
        perplexity = torch.exp(-(probs * torch.log(probs.clamp_min(1e-10))).sum())

        return QuantizationOutput(
            quantized=quantized,
            indices=indices.view(x.shape[:-1]),
            commitment_loss=commitment_loss,
            codebook_loss=codebook_loss,
            perplexity=perplexity,
        )

    def get_codebook_usage(self) -> "torch.Tensor":
        return torch.ones(self.codebook_size, device=self.codebook.weight.device)


class ResidualVectorQuantizer(nn.Module):  # type: ignore[misc]
    def __init__(self, num_levels: int, codebook_size: int, embedding_dim: int):
        if _IMPORT_ERROR is not None:
            raise ImportError(
                "torch is required for ResidualVectorQuantizer but could not be imported"
            ) from _IMPORT_ERROR
        super().__init__()
        self.num_levels = num_levels
        self.quantizers = nn.ModuleList(
            [VectorQuantizer(codebook_size, embedding_dim) for _ in range(num_levels)]
        )

    def forward(
        self, x: "torch.Tensor", num_active_levels: int | None = None
    ) -> Tuple[List[QuantizationOutput], "torch.Tensor"]:
        if num_active_levels is None:
            num_active_levels = self.num_levels

        residual = x
        quantized_levels: List[QuantizationOutput] = []
        total_quantized = torch.zeros_like(x)
        for level in range(min(num_active_levels, self.num_levels)):
            qout = self.quantizers[level](residual)
            quantized_levels.append(qout)
            total_quantized = total_quantized + qout.quantized
            residual = residual - qout.quantized.detach()
        return quantized_levels, total_quantized

    def encode(self, x: "torch.Tensor", num_active_levels: int | None = None) -> "torch.Tensor":
        levels, _ = self.forward(x, num_active_levels)
        indices = torch.stack([q.indices for q in levels], dim=-1)
        return indices

