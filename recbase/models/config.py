from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class RecBaseConfig:
    vocab_size: int = 2048
    num_levels: int = 4
    hidden_size: int = 768
    num_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    max_sequence_length: int = 512
    dropout_prob: float = 0.1
    attention_dropout_prob: float = 0.1
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-12
    use_cache: bool = True
    
    # 고급 어텐션 메커니즘 설정 (논문 구현)
    max_seq_len: int = 2048  # RoPE 최대 시퀀스 길이
    use_flash_attention: bool = True  # Flash Attention 사용
    use_rope: bool = True  # Rotary Position Embedding 사용
    use_sparse_attention: bool = False  # Sparse Attention 사용 (선택적)
    use_multiscale_attention: bool = False  # Multi-Scale Attention 사용 (선택적)
    local_window: int = 64  # Sparse Attention 로컬 윈도우 크기
    stride: int = 32  # Sparse Attention 스트라이드
    attention_scales: list = None  # Multi-Scale Attention 스케일들
    
    def __post_init__(self):
        """기본값 설정"""
        if self.attention_scales is None:
            self.attention_scales = [1, 2, 4]

    @classmethod
    def small_config(cls) -> "RecBaseConfig":
        return cls(
            hidden_size=512,
            num_layers=8,
            num_attention_heads=8,
            intermediate_size=2048,
        )

    @classmethod
    def large_config(cls) -> "RecBaseConfig":
        return cls(
            hidden_size=1024,
            num_layers=24,
            num_attention_heads=16,
            intermediate_size=4096,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "RecBaseConfig":
        return cls(**config_dict)

