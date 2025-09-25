from __future__ import annotations

from typing import Optional, Tuple, Dict, Any
import math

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

from recbase.models.config import RecBaseConfig
from recbase.models.embeddings import HierarchicalEmbedding
from recbase.models.attention import RecBaseAttention


class RecBaseModel(nn.Module):  # type: ignore[misc]
    def __init__(self, config: RecBaseConfig) -> None:
        if _IMPORT_ERROR is not None:
            raise ImportError(
                "torch is required for RecBaseModel but could not be imported"
            ) from _IMPORT_ERROR
        super().__init__()
        self.config = config
        self.embeddings = HierarchicalEmbedding(config)
        self.layers = nn.ModuleList([TransformerDecoderLayer(config) for _ in range(config.num_layers)])
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.output_projections = nn.ModuleList(
            [nn.Linear(config.hidden_size, config.vocab_size, bias=False) for _ in range(config.num_levels)]
        )
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(
        self,
        concept_ids: "torch.Tensor",
        attention_mask: Optional["torch.Tensor"] = None,
        position_ids: Optional["torch.Tensor"] = None,
        past_key_values: Optional[Tuple] = None,
        use_cache: Optional[bool] = None,
    ) -> Dict[str, "torch.Tensor"]:
        batch_size, seq_len, num_levels = concept_ids.shape
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, seq_len, device=concept_ids.device)

        hidden_states = self.embeddings(concept_ids, position_ids)
        causal_mask = self._create_causal_mask(seq_len, hidden_states.device)

        if attention_mask is not None:
            extended = attention_mask[:, None, None, :].to(dtype=hidden_states.dtype)
            extended = (1.0 - extended) * -10000.0
            causal_mask = causal_mask + extended

        present_key_values = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            layer_past = past_key_values[i] if past_key_values is not None else None
            layer_outputs = layer(hidden_states, attention_mask=causal_mask, layer_past=layer_past, use_cache=use_cache)
            hidden_states = layer_outputs[0]
            if use_cache:
                present_key_values.append(layer_outputs[1])

        hidden_states = self.layer_norm(hidden_states)

        logits = []
        for level in range(num_levels):
            logits.append(self.output_projections[level](hidden_states))
        logits = torch.stack(logits, dim=-2)

        outputs: Dict[str, Any] = {"logits": logits, "hidden_states": hidden_states}
        if use_cache:
            outputs["past_key_values"] = present_key_values  # type: ignore[assignment]
        return outputs  # type: ignore[return-value]

    def _create_causal_mask(self, seq_len: int, device: "torch.device") -> "torch.Tensor":
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        mask = mask.view(1, 1, seq_len, seq_len)
        return (1.0 - mask) * -10000.0

    def compute_loss(
        self,
        logits: "torch.Tensor",
        target_ids: "torch.Tensor",
        attention_mask: Optional["torch.Tensor"] = None,
    ) -> "torch.Tensor":
        batch_size, seq_len, num_levels, vocab_size = logits.shape
        logits_flat = logits.view(-1, vocab_size)
        targets_flat = target_ids.view(-1)
        loss = F.cross_entropy(logits_flat, targets_flat, reduction="none")
        loss = loss.view(batch_size, seq_len, num_levels)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).expand(-1, -1, num_levels)
            loss = loss * mask
            return loss.sum() / mask.sum().clamp_min(1.0)
        return loss.mean()

    def generate(
        self,
        input_ids: "torch.Tensor",
        max_length: int = 50,
        temperature: float = 1.0,
        top_k: int = 50,
        attention_mask: Optional["torch.Tensor"] = None,
    ) -> "torch.Tensor":
        batch_size = input_ids.shape[0]
        device = input_ids.device
        generated = input_ids.clone()
        past_key_values = None
        for _ in range(max_length):
            outputs = self.forward(generated, attention_mask=attention_mask, past_key_values=past_key_values, use_cache=True)
            next_token_logits = outputs["logits"][:, -1, :, :]
            past_key_values = outputs["past_key_values"]
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature
            if top_k > 0:
                next_token_logits = self._top_k_filtering(next_token_logits, top_k)
            probs = F.softmax(next_token_logits, dim=-1)
            next_tokens = torch.multinomial(probs.view(-1, probs.shape[-1]), num_samples=1)
            next_tokens = next_tokens.view(batch_size, self.config.num_levels)
            generated = torch.cat([generated, next_tokens.unsqueeze(1)], dim=1)
            if attention_mask is not None:
                attention_mask = torch.cat([attention_mask, torch.ones(batch_size, 1, device=device)], dim=1)
        return generated

    def _top_k_filtering(self, logits: "torch.Tensor", top_k: int) -> "torch.Tensor":
        top_k = min(top_k, logits.size(-1))
        values, _ = torch.topk(logits, top_k, dim=-1)
        min_values = values[:, :, -1].unsqueeze(-1).expand_as(logits)
        return torch.where(logits < min_values, torch.full_like(logits, -float("inf")), logits)


class TransformerDecoderLayer(nn.Module):  # type: ignore[misc]
    def __init__(self, config: RecBaseConfig) -> None:
        if _IMPORT_ERROR is not None:
            raise ImportError(
                "torch is required for TransformerDecoderLayer but could not be imported"
            ) from _IMPORT_ERROR
        super().__init__()
        # 논문에서 제안한 고급 어텐션 메커니즘 사용
        self.self_attention = RecBaseAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_attention_heads,
            dropout=config.attention_dropout_prob,
            max_seq_len=getattr(config, 'max_seq_len', 2048),
            use_flash=getattr(config, 'use_flash_attention', True),
            use_rope=getattr(config, 'use_rope', True),
            use_sparse=getattr(config, 'use_sparse_attention', False),
            use_multiscale=getattr(config, 'use_multiscale_attention', False),
            local_window=getattr(config, 'local_window', 64),
            stride=getattr(config, 'stride', 32),
            scales=getattr(config, 'attention_scales', [1, 2, 4])
        )
        self.feed_forward = FeedForward(config)
        self.attention_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ffn_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout_prob)

    def forward(
        self,
        hidden_states: "torch.Tensor",
        attention_mask: Optional["torch.Tensor"] = None,
        layer_past: Optional[Tuple] = None,
        use_cache: bool = False,
    ) -> Tuple["torch.Tensor", Optional[Tuple]]:
        # RecBaseAttention은 다른 인터페이스를 사용
        # 2D 마스크 변환 (4D -> 2D)
        attn_mask_2d = None
        if attention_mask is not None and attention_mask.dim() == 4:
            # [B, 1, L, L] -> [L, L] 변환
            attn_mask_2d = (attention_mask[0, 0] == 0)  # True는 마스킹할 위치
        
        attention_output = self.self_attention(
            hidden_states, 
            attn_mask=attn_mask_2d,
            return_attention=False
        )
        
        # KV 캐싱은 현재 RecBaseAttention에서 지원하지 않음
        # TODO: 향후 Flash Attention에 KV 캐싱 추가
        present_kv = None
        attention_output = self.dropout(attention_output)
        hidden_states = self.attention_layer_norm(hidden_states + attention_output)

        ffn_output = self.feed_forward(hidden_states)
        ffn_output = self.dropout(ffn_output)
        hidden_states = self.ffn_layer_norm(hidden_states + ffn_output)

        outputs: Tuple = (hidden_states,)
        if use_cache:
            outputs = outputs + (present_kv,)
        return outputs


class MultiHeadAttention(nn.Module):  # type: ignore[misc]
    """
    Custom multi-head self-attention used by RecBase.

    Note: You can replace this with PyTorch's built-in `nn.MultiheadAttention`
    if you prefer a standard implementation. See the `TorchMultiHeadAttention`
    wrapper below for a drop-in alternative. The main trade-offs:
    - Built-in MHA does not provide KV caching by default; generation remains
      functional but may be slower (no incremental cache).
    - Mask shapes differ: this implementation takes a 4D additive mask
      (B, 1, L, L). `nn.MultiheadAttention` expects a 2D/3D `attn_mask`
      (L, L) or (B*H, L, L) and a separate boolean `key_padding_mask` (B, L).
    - To fully leverage `key_padding_mask`, pass the raw (B, L) attention mask
      directly into the attention layer rather than the fused 4D mask.
    """

    def __init__(self, config: RecBaseConfig) -> None:
        if _IMPORT_ERROR is not None:
            raise ImportError(
                "torch is required for MultiHeadAttention but could not be imported"
            ) from _IMPORT_ERROR
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = self.hidden_size // self.num_attention_heads
        self.query = nn.Linear(self.hidden_size, self.hidden_size)
        self.key = nn.Linear(self.hidden_size, self.hidden_size)
        self.value = nn.Linear(self.hidden_size, self.hidden_size)
        self.output = nn.Linear(self.hidden_size, self.hidden_size)
        self.dropout = nn.Dropout(config.attention_dropout_prob)

    def forward(
        self,
        hidden_states: "torch.Tensor",
        attention_mask: Optional["torch.Tensor"] = None,
        past_key_value: Optional[Tuple] = None,
        use_cache: bool = False,
    ) -> Tuple["torch.Tensor", Optional[Tuple]]:
        bsz, seq_len, hidden_size = hidden_states.shape
        query_layer = self.query(hidden_states)
        key_layer = self.key(hidden_states)
        value_layer = self.value(hidden_states)

        def shape(x: "torch.Tensor") -> "torch.Tensor":
            return x.view(bsz, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)

        query_layer = shape(query_layer)
        key_layer = shape(key_layer)
        value_layer = shape(value_layer)

        if past_key_value is not None:
            past_key, past_value = past_key_value
            key_layer = torch.cat([past_key, key_layer], dim=-2)
            value_layer = torch.cat([past_value, value_layer], dim=-2)

        present_key_value = (key_layer, value_layer) if use_cache else None

        attn_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attn_scores = attn_scores / math.sqrt(self.attention_head_size)
        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        context = torch.matmul(attn_probs, value_layer)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, hidden_size)
        output = self.output(context)
        return output, present_key_value


# --- Optional alternative using torch.nn.MultiheadAttention -----------------
#
# You can use this wrapper to swap the custom attention with PyTorch's
# built-in implementation. To enable it, change the line in
# `TransformerDecoderLayer.__init__` from:
#     self.self_attention = MultiHeadAttention(config)
# to:
#     self.self_attention = TorchMultiHeadAttention(config)
#
# Notes:
# - This wrapper ignores KV caching (`present_key_value` is None). Generation
#   still works, but without incremental decoding cache it will be slower.
# - It converts the 4D additive mask (B, 1, L, L) into a 2D (L, L) attn_mask
#   by taking the first batch. For per-batch padding, prefer providing the
#   original (B, L) key-padding mask directly to the attention layer.
# - For full parity, refactor `RecBaseModel.forward` to pass both:
#     - `attn_mask` (L, L) causal lower-triangular mask
#     - `key_padding_mask` (B, L) derived from the input attention mask
#
class TorchMultiHeadAttention(nn.Module):  # type: ignore[misc]
    def __init__(self, config: RecBaseConfig) -> None:
        if _IMPORT_ERROR is not None:
            raise ImportError(
                "torch is required for TorchMultiHeadAttention but could not be imported"
            ) from _IMPORT_ERROR
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_attention_heads,
            dropout=config.attention_dropout_prob,
            batch_first=True,  # expects (B, L, E)
        )

    def forward(
        self,
        hidden_states: "torch.Tensor",
        attention_mask: Optional["torch.Tensor"] = None,
        past_key_value: Optional[Tuple] = None,
        use_cache: bool = False,
    ) -> Tuple["torch.Tensor", Optional[Tuple]]:
        attn_mask_2d = None
        key_padding_mask = None

        if attention_mask is not None:
            # Convert 4D additive mask (B, 1, L, L) to 2D (L, L)
            if attention_mask.dim() == 4:
                attn_mask_2d = attention_mask[0, 0]
            elif attention_mask.dim() == 2:
                # Treat as key-padding mask (B, L) where 0 means pad
                key_padding_mask = attention_mask == 0

        output, _ = self.mha(
            hidden_states,  # query (B, L, E)
            hidden_states,  # key
            hidden_states,  # value
            attn_mask=attn_mask_2d,  # (L, L) float/bool mask
            key_padding_mask=key_padding_mask,  # (B, L) bool mask
            need_weights=False,
        )

        # No KV cache support in nn.MultiheadAttention
        return output, None


class FeedForward(nn.Module):  # type: ignore[misc]
    def __init__(self, config: RecBaseConfig) -> None:
        if _IMPORT_ERROR is not None:
            raise ImportError(
                "torch is required for FeedForward but could not be imported"
            ) from _IMPORT_ERROR
        super().__init__()
        self.dense_1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.dense_2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout_prob)

    def forward(self, hidden_states: "torch.Tensor") -> "torch.Tensor":
        hidden_states = self.dense_1(hidden_states)
        hidden_states = F.gelu(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.dense_2(hidden_states)
        return hidden_states
