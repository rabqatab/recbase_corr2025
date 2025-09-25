from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as e:  # pragma: no cover - import guard
    torch = None  # type: ignore
    nn = object  # type: ignore
    F = None  # type: ignore
    _IMPORT_ERROR = e
else:
    _IMPORT_ERROR = None

from recbase.tokenizer.rq_vae_ops import ResidualVectorQuantizer, QuantizationOutput
from recbase.tokenizer.text_encoder import TextEncoder
from recbase.tokenizer.curriculum import CurriculumScheduler


@dataclass
class CLVAEOutput:
    concept_ids: "torch.Tensor"
    reconstructed: "torch.Tensor"
    losses: Dict[str, "torch.Tensor"]
    quantization_info: List[QuantizationOutput]


class CLVAE(nn.Module):  # type: ignore[misc]
    def __init__(
        self,
        embedding_dim: int = 384,
        num_levels: int = 4,
        codebook_size: int = 2048,
        text_encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        commitment_weight: float = 0.25,
        entropy_weight: float = 0.1,
        text_backend: str = "hf",
    ) -> None:
        if _IMPORT_ERROR is not None:
            raise ImportError(
                "torch is required for CLVAE but could not be imported"
            ) from _IMPORT_ERROR
        super().__init__()
        self.text_encoder = TextEncoder(text_encoder_name, embedding_dim, backend=text_backend)
        self.rq_vae = ResidualVectorQuantizer(num_levels, codebook_size, embedding_dim)

        self.encoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim * 2),
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.curriculum = CurriculumScheduler(max_levels=num_levels)
        self.commitment_weight = commitment_weight
        self.entropy_weight = entropy_weight

    def encode(self, text_embeddings: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
        encoded = self.encoder(text_embeddings)
        mu, logvar = torch.chunk(encoded, 2, dim=-1)
        return mu, logvar

    def reparameterize(self, mu: "torch.Tensor", logvar: "torch.Tensor") -> "torch.Tensor":
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def forward(self, texts: List[str]) -> CLVAEOutput:
        text_embeddings = self.text_encoder(texts)  # (batch, dim)
        if not isinstance(text_embeddings, torch.Tensor):
            # For dummy backend without torch installed
            raise RuntimeError("CLVAE requires torch tensors from TextEncoder")

        mu, logvar = self.encode(text_embeddings)
        z = self.reparameterize(mu, logvar)

        active_levels = self.curriculum.get_active_levels()
        quantization_outputs, quantized = self.rq_vae(z, num_active_levels=active_levels)
        reconstructed = self.decoder(quantized)

        losses = self._compute_losses(text_embeddings, reconstructed, mu, logvar, quantization_outputs)

        concept_ids = torch.stack([q.indices for q in quantization_outputs], dim=-1)
        return CLVAEOutput(
            concept_ids=concept_ids,
            reconstructed=reconstructed,
            losses=losses,
            quantization_info=quantization_outputs,
        )

    def _compute_losses(
        self,
        original: "torch.Tensor",
        reconstructed: "torch.Tensor",
        mu: "torch.Tensor",
        logvar: "torch.Tensor",
        quantization_outputs: List[QuantizationOutput],
    ) -> Dict[str, "torch.Tensor"]:
        reconstruction_loss = F.mse_loss(reconstructed, original, reduction="mean")
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl = kl / original.size(0)
        commit = torch.stack([q.commitment_loss for q in quantization_outputs]).mean()
        codebook = torch.stack([q.codebook_loss for q in quantization_outputs]).mean()
        perplexities = torch.stack([q.perplexity for q in quantization_outputs])
        entropy = -torch.log(perplexities.mean().clamp_min(1e-10))
        total = reconstruction_loss + kl + self.commitment_weight * commit + codebook + self.entropy_weight * entropy
        return {
            "total": total,
            "reconstruction": reconstruction_loss,
            "kl": kl,
            "commitment": commit,
            "codebook": codebook,
            "entropy": entropy,
        }

    def update_curriculum(self, current_loss: float) -> bool:
        if self.curriculum.should_advance_level(float(current_loss)):
            self.curriculum.advance_level()
            return True
        return False

    def tokenize(self, texts: List[str]) -> "torch.Tensor":
        self.eval()
        with torch.no_grad():
            out = self.forward(texts)
            return out.concept_ids

    def get_vocab_size(self) -> int:
        # codebook size of the first level (others identical by design here)
        return self.rq_vae.quantizers[0].codebook_size  # type: ignore[attr-defined]

    def get_num_levels(self) -> int:
        return len(self.rq_vae.quantizers)  # type: ignore[arg-type]

