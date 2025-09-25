"""Models module: autoregressive transformer and configuration."""

from recbase.models.config import RecBaseConfig
from recbase.models.ar_transformer import RecBaseModel

# Advanced attention mechanisms
from recbase.models.attention import (
    RecBaseAttention,
    FlashAttention,
    RotaryPositionalEmbedding,
    SparseAttention,
    MultiScaleAttention
)

# HF Hub integration
from recbase.models.hf_hub_integration import (
    RecBaseHFConfig,
    RecBaseHFModel,
    RecBaseHubManager
)

__all__ = [
    "RecBaseConfig",
    "RecBaseModel",
    # Advanced attention components
    "RecBaseAttention",
    "FlashAttention", 
    "RotaryPositionalEmbedding",
    "SparseAttention",
    "MultiScaleAttention",
    # HF Hub components
    "RecBaseHFConfig",
    "RecBaseHFModel", 
    "RecBaseHubManager"
]

