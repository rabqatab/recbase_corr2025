from __future__ import annotations

from typing import Optional

try:
    import torch
    import torch.nn as nn
except Exception as e:  # pragma: no cover - import guard
    torch = None  # type: ignore
    nn = object  # type: ignore
    _IMPORT_ERROR = e
else:
    _IMPORT_ERROR = None

from .config import RecBaseConfig


class HierarchicalEmbedding(nn.Module):  # type: ignore[misc]
    def __init__(self, config: RecBaseConfig) -> None:
        if _IMPORT_ERROR is not None:
            raise ImportError(
                "torch is required for HierarchicalEmbedding but could not be imported"
            ) from _IMPORT_ERROR
        super().__init__()
        self.config = config
        self.num_levels = config.num_levels
        self.hidden_size = config.hidden_size

        level_dim = config.hidden_size // config.num_levels
        self.level_embeddings = nn.ModuleList(
            [nn.Embedding(config.vocab_size, level_dim) for _ in range(config.num_levels)]
        )
        self.position_embeddings = nn.Embedding(config.max_sequence_length, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout_prob)

        self._init_embeddings()

    def _init_embeddings(self) -> None:
        for emb in self.level_embeddings:
            nn.init.normal_(emb.weight, mean=0.0, std=self.config.initializer_range)
        nn.init.normal_(self.position_embeddings.weight, mean=0.0, std=self.config.initializer_range)

    def forward(self, concept_ids: "torch.Tensor", position_ids: Optional["torch.Tensor"] = None) -> "torch.Tensor":
        batch_size, seq_len, num_levels = concept_ids.shape
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=concept_ids.device).unsqueeze(0).expand(batch_size, -1)

        level_embs = []
        for level in range(num_levels):
            ids = concept_ids[:, :, level]
            level_embs.append(self.level_embeddings[level](ids))
        concept_embeddings = torch.cat(level_embs, dim=-1)
        pos = self.position_embeddings(position_ids)
        emb = self.layer_norm(concept_embeddings + pos)
        emb = self.dropout(emb)
        return emb

    def get_input_embeddings(self):
        return self.level_embeddings

