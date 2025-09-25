# Models Module Implementation Guide

**Paper Section**: Section 3.3 (Autoregressive Modeling), Figure 1(c)  
**YAGNI Focus**: Decoder-only transformer for concept ID sequences, minimal complexity initially

## 1. Module Overview

```
recbase/models/
├── __init__.py
├── ar_transformer.py    # Paper Section 3.3: Main autoregressive model
├── embeddings.py        # Hierarchical concept ID embeddings
├── attention.py         # Causal attention mechanisms
├── layers.py            # Transformer building blocks
└── config.py            # Model configuration classes
```

## 2. Core Components

### 2.1 Model Configuration (`config.py`)

**Paper Section**: Model Architecture Overview  
**YAGNI**: Simple configuration class, no complex validation initially

```python
# Paper Section: Model Architecture Configuration
from dataclasses import dataclass
from typing import Optional, Dict, Any

@dataclass
class RecBaseConfig:
    """
    Configuration for RecBase autoregressive model
    
    Paper Reference: Model variants RecBase-0.3B and RecBase-1.5B
    YAGNI: Essential parameters only, add advanced options later
    """
    
    # Model architecture
    vocab_size: int = 2048              # Codebook size from tokenizer
    num_levels: int = 4                 # Hierarchical concept ID levels
    hidden_size: int = 768              # Transformer hidden dimension
    num_layers: int = 12                # Transformer layers
    num_attention_heads: int = 12       # Attention heads
    intermediate_size: int = 3072       # FFN intermediate size
    
    # Sequence modeling
    max_sequence_length: int = 512      # Maximum input sequence length
    
    # Regularization
    dropout_prob: float = 0.1           # Dropout probability
    attention_dropout_prob: float = 0.1 # Attention dropout
    
    # Training
    initializer_range: float = 0.02     # Parameter initialization range
    layer_norm_eps: float = 1e-12       # Layer norm epsilon
    
    # YAGNI: Add advanced options only when needed
    use_cache: bool = True              # Cache for generation
    
    @classmethod
    def small_config(cls) -> 'RecBaseConfig':
        """RecBase-0.3B configuration for development/testing"""
        return cls(
            hidden_size=512,
            num_layers=8,
            num_attention_heads=8,
            intermediate_size=2048
        )
    
    @classmethod  
    def large_config(cls) -> 'RecBaseConfig':
        """RecBase-1.5B configuration for full experiments"""
        return cls(
            hidden_size=1024,
            num_layers=24,
            num_attention_heads=16,
            intermediate_size=4096
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization"""
        return {k: v for k, v in self.__dict__.items()}
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'RecBaseConfig':
        """Load config from dictionary"""
        return cls(**config_dict)
```

**I/O Specification**:
- **Input**: Configuration parameters or preset names
- **Output**: `RecBaseConfig` object with model hyperparameters
- **Paper Mapping**: Defines architecture for RecBase-0.3B and RecBase-1.5B variants

### 2.2 Hierarchical Embeddings (`embeddings.py`)

**Paper Section**: Section 3.3 (Concept ID Embeddings)  
**YAGNI**: Basic hierarchical embedding, no advanced fusion initially

```python
# Paper Section: 3.3 Autoregressive Modeling (Concept ID Embeddings)
import torch
import torch.nn as nn
from typing import Optional
from .config import RecBaseConfig

class HierarchicalEmbedding(nn.Module):
    """
    Embedding layer for hierarchical concept IDs
    
    Paper Reference: "Each item is tokenized into multi-level concept IDs"
    
    Input: Concept ID sequences (batch_size, seq_len, num_levels)
    Output: Embedded representations (batch_size, seq_len, hidden_size)
    
    YAGNI: Simple level-wise embeddings, add advanced fusion later
    """
    
    def __init__(self, config: RecBaseConfig):
        super().__init__()
        self.config = config
        self.num_levels = config.num_levels
        self.hidden_size = config.hidden_size
        
        # Separate embedding tables for each level
        # Paper: "hierarchical concept identifiers"
        self.level_embeddings = nn.ModuleList([
            nn.Embedding(config.vocab_size, config.hidden_size // config.num_levels)
            for _ in range(config.num_levels)
        ])
        
        # Position embeddings for sequence modeling
        self.position_embeddings = nn.Embedding(config.max_sequence_length, config.hidden_size)
        
        # Layer normalization and dropout
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout_prob)
        
        # Initialize embeddings
        self._init_embeddings()
        
    def _init_embeddings(self):
        """Initialize embedding weights"""
        for embedding in self.level_embeddings:
            nn.init.normal_(embedding.weight, mean=0.0, std=self.config.initializer_range)
        nn.init.normal_(self.position_embeddings.weight, mean=0.0, std=self.config.initializer_range)
        
    def forward(self, concept_ids: torch.Tensor, position_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass for hierarchical concept ID embedding
        
        Input: concept_ids (batch_size, seq_len, num_levels)
        Input: position_ids (batch_size, seq_len) - optional
        Output: embeddings (batch_size, seq_len, hidden_size)
        
        Paper Reference: Hierarchical concept ID processing
        """
        batch_size, seq_len, num_levels = concept_ids.shape
        
        # Generate position IDs if not provided
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=concept_ids.device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        
        # Embed each level separately
        level_embeddings = []
        for level in range(num_levels):
            level_ids = concept_ids[:, :, level]  # (batch_size, seq_len)
            level_emb = self.level_embeddings[level](level_ids)  # (batch_size, seq_len, hidden_size // num_levels)
            level_embeddings.append(level_emb)
        
        # Concatenate level embeddings
        # YAGNI: Simple concatenation, add advanced fusion (attention, etc.) later
        concept_embeddings = torch.cat(level_embeddings, dim=-1)  # (batch_size, seq_len, hidden_size)
        
        # Add position embeddings
        position_embeddings = self.position_embeddings(position_ids)
        embeddings = concept_embeddings + position_embeddings
        
        # Apply layer norm and dropout
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings
    
    def get_input_embeddings(self) -> nn.ModuleList:
        """Get embedding layers for parameter access"""
        return self.level_embeddings
```

**I/O Specification**:
- **Input**: Concept IDs `(batch_size, seq_len, num_levels)`, optional position IDs
- **Output**: Embedded representations `(batch_size, seq_len, hidden_size)`
- **Paper Mapping**: Processes hierarchical concept IDs from tokenizer (Section 3.2)

### 2.3 Autoregressive Transformer (`ar_transformer.py`)

**Paper Section**: Section 3.3 (Autoregressive Modeling), Figure 1(c)  
**YAGNI**: Standard decoder-only transformer, no custom architectures initially

```python
# Paper Section: 3.3 Autoregressive Modeling
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import math

from .config import RecBaseConfig
from .embeddings import HierarchicalEmbedding

class RecBaseModel(nn.Module):
    """
    Autoregressive transformer for concept ID sequence modeling
    
    Paper Section 3.3: Autoregressive Modeling
    Equation 4: P(s_t | S_<t) = ∏_{j=1}^m P(s_t^j | s_{<j}^t, S_<t)
    
    Input: User interaction sequences as concept IDs
    Output: Next item predictions (logits over concept IDs)
    
    YAGNI: Standard transformer decoder, add optimizations later
    """
    
    def __init__(self, config: RecBaseConfig):
        super().__init__()
        self.config = config
        
        # Hierarchical concept ID embeddings
        self.embeddings = HierarchicalEmbedding(config)
        
        # Transformer decoder layers
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(config) for _ in range(config.num_layers)
        ])
        
        # Final layer norm
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        
        # Output projection to vocabulary
        # Paper: Predict next concept ID at each level
        self.output_projections = nn.ModuleList([
            nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            for _ in range(config.num_levels)
        ])
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Tie embeddings and output projections (optional optimization)
        # YAGNI: Skip weight tying initially, add if memory becomes issue
        
    def _init_weights(self, module):
        """Initialize model weights"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
            
    def forward(self, 
                concept_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None,
                past_key_values: Optional[Tuple] = None,
                use_cache: Optional[bool] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass for autoregressive modeling
        
        Input: concept_ids (batch_size, seq_len, num_levels)
        Input: attention_mask (batch_size, seq_len) - optional
        Output: Dictionary with logits and optional cache
        
        Paper Reference: Equation 4 implementation
        """
        batch_size, seq_len, num_levels = concept_ids.shape
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        
        # Generate attention mask if not provided
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, seq_len, device=concept_ids.device)
        
        # Embed concept IDs
        hidden_states = self.embeddings(concept_ids, position_ids)
        
        # Create causal mask for autoregressive generation
        causal_mask = self._create_causal_mask(seq_len, hidden_states.device)
        
        # Combine attention mask with causal mask
        if attention_mask is not None:
            # Expand attention mask to match causal mask dimensions
            extended_attention_mask = attention_mask[:, None, None, :]
            extended_attention_mask = extended_attention_mask.to(dtype=hidden_states.dtype)
            extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
            causal_mask = causal_mask + extended_attention_mask
        
        # Pass through transformer layers
        present_key_values = [] if use_cache else None
        
        for i, layer in enumerate(self.layers):
            layer_past = past_key_values[i] if past_key_values is not None else None
            
            layer_outputs = layer(
                hidden_states,
                attention_mask=causal_mask,
                layer_past=layer_past,
                use_cache=use_cache
            )
            
            hidden_states = layer_outputs[0]
            
            if use_cache:
                present_key_values.append(layer_outputs[1])
        
        # Final layer norm
        hidden_states = self.layer_norm(hidden_states)
        
        # Generate logits for each concept level
        # Paper: Predict each level of hierarchical concept ID
        logits = []
        for level in range(num_levels):
            level_logits = self.output_projections[level](hidden_states)  # (batch_size, seq_len, vocab_size)
            logits.append(level_logits)
        
        logits = torch.stack(logits, dim=-2)  # (batch_size, seq_len, num_levels, vocab_size)
        
        outputs = {
            'logits': logits,
            'hidden_states': hidden_states
        }
        
        if use_cache:
            outputs['past_key_values'] = present_key_values
            
        return outputs
    
    def _create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Create causal attention mask for autoregressive generation
        
        Output: Lower triangular mask (1, 1, seq_len, seq_len)
        """
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        mask = mask.view(1, 1, seq_len, seq_len)
        mask = (1.0 - mask) * -10000.0
        return mask
    
    def compute_loss(self, logits: torch.Tensor, target_ids: torch.Tensor, 
                    attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute autoregressive training loss
        
        Paper Reference: Equation 5
        L = -∑∑∑ log P(s_t*^j | s_<j*^t, S_<t)
        
        Input: logits (batch_size, seq_len, num_levels, vocab_size)
        Input: target_ids (batch_size, seq_len, num_levels)
        Output: Cross-entropy loss
        """
        batch_size, seq_len, num_levels, vocab_size = logits.shape
        
        # Reshape for cross-entropy computation
        logits_flat = logits.view(-1, vocab_size)  # (batch_size * seq_len * num_levels, vocab_size)
        targets_flat = target_ids.view(-1)         # (batch_size * seq_len * num_levels,)
        
        # Compute cross-entropy loss
        loss = F.cross_entropy(logits_flat, targets_flat, reduction='none')
        loss = loss.view(batch_size, seq_len, num_levels)
        
        # Apply attention mask if provided
        if attention_mask is not None:
            # Expand mask to cover all levels
            mask = attention_mask.unsqueeze(-1).expand(-1, -1, num_levels)
            loss = loss * mask
            
        # Average over non-masked tokens
        if attention_mask is not None:
            loss = loss.sum() / mask.sum()
        else:
            loss = loss.mean()
            
        return loss
    
    def generate(self, 
                input_ids: torch.Tensor,
                max_length: int = 50,
                temperature: float = 1.0,
                top_k: int = 50,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Generate concept ID sequences autoregressively
        
        Input: input_ids (batch_size, seq_len, num_levels) - context
        Output: generated_ids (batch_size, max_length, num_levels)
        
        YAGNI: Basic generation, add advanced strategies (beam search, etc.) later
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device
        
        # Initialize generation
        generated = input_ids.clone()
        past_key_values = None
        
        for step in range(max_length):
            # Forward pass
            outputs = self.forward(
                generated,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True
            )
            
            # Get next token logits
            next_token_logits = outputs['logits'][:, -1, :, :]  # (batch_size, num_levels, vocab_size)
            past_key_values = outputs['past_key_values']
            
            # Apply temperature
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature
            
            # Apply top-k filtering
            if top_k > 0:
                next_token_logits = self._top_k_filtering(next_token_logits, top_k)
            
            # Sample next tokens
            probs = F.softmax(next_token_logits, dim=-1)
            next_tokens = torch.multinomial(probs.view(-1, probs.shape[-1]), num_samples=1)
            next_tokens = next_tokens.view(batch_size, self.config.num_levels)
            
            # Append to sequence
            next_tokens = next_tokens.unsqueeze(1)  # (batch_size, 1, num_levels)
            generated = torch.cat([generated, next_tokens], dim=1)
            
            # Update attention mask
            if attention_mask is not None:
                attention_mask = torch.cat([
                    attention_mask,
                    torch.ones(batch_size, 1, device=device)
                ], dim=1)
        
        return generated
    
    def _top_k_filtering(self, logits: torch.Tensor, top_k: int) -> torch.Tensor:
        """Apply top-k filtering to logits"""
        if top_k <= 0:
            return logits
            
        top_k = min(top_k, logits.size(-1))
        values, _ = torch.topk(logits, top_k, dim=-1)
        min_values = values[:, :, -1].unsqueeze(-1).expand_as(logits)
        return torch.where(logits < min_values, torch.full_like(logits, -float('inf')), logits)

class TransformerDecoderLayer(nn.Module):
    """
    Single transformer decoder layer
    
    YAGNI: Standard implementation, no custom modifications initially
    """
    
    def __init__(self, config: RecBaseConfig):
        super().__init__()
        self.config = config
        
        # Multi-head self-attention
        self.self_attention = MultiHeadAttention(config)
        
        # Feed-forward network
        self.feed_forward = FeedForward(config)
        
        # Layer normalization
        self.attention_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ffn_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout_prob)
        
    def forward(self, 
                hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                layer_past: Optional[Tuple] = None,
                use_cache: bool = False) -> Tuple[torch.Tensor, Optional[Tuple]]:
        """
        Transformer decoder layer forward pass
        
        Input: hidden_states (batch_size, seq_len, hidden_size)
        Output: (output_states, present_key_value)
        """
        # Self-attention with residual connection
        attention_output, present_key_value = self.self_attention(
            hidden_states,
            attention_mask=attention_mask,
            past_key_value=layer_past,
            use_cache=use_cache
        )
        
        attention_output = self.dropout(attention_output)
        hidden_states = self.attention_layer_norm(hidden_states + attention_output)
        
        # Feed-forward with residual connection
        ffn_output = self.feed_forward(hidden_states)
        ffn_output = self.dropout(ffn_output)
        hidden_states = self.ffn_layer_norm(hidden_states + ffn_output)
        
        outputs = (hidden_states,)
        if use_cache:
            outputs += (present_key_value,)
            
        return outputs

class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism"""
    
    def __init__(self, config: RecBaseConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = self.hidden_size // self.num_attention_heads
        
        # Query, Key, Value projections
        self.query = nn.Linear(self.hidden_size, self.hidden_size)
        self.key = nn.Linear(self.hidden_size, self.hidden_size)
        self.value = nn.Linear(self.hidden_size, self.hidden_size)
        
        # Output projection
        self.output = nn.Linear(self.hidden_size, self.hidden_size)
        self.dropout = nn.Dropout(config.attention_dropout_prob)
        
    def forward(self, 
                hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                past_key_value: Optional[Tuple] = None,
                use_cache: bool = False) -> Tuple[torch.Tensor, Optional[Tuple]]:
        """Multi-head attention forward pass"""
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # Compute Q, K, V
        query_layer = self.query(hidden_states)
        key_layer = self.key(hidden_states)
        value_layer = self.value(hidden_states)
        
        # Reshape for multi-head attention
        query_layer = query_layer.view(batch_size, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        key_layer = key_layer.view(batch_size, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        value_layer = value_layer.view(batch_size, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        
        # Use cached keys/values if available
        if past_key_value is not None:
            past_key, past_value = past_key_value
            key_layer = torch.cat([past_key, key_layer], dim=-2)
            value_layer = torch.cat([past_value, value_layer], dim=-2)
        
        present_key_value = (key_layer, value_layer) if use_cache else None
        
        # Compute attention
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        
        # Apply attention mask
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask
        
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        
        # Apply attention to values
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.transpose(1, 2).contiguous()
        context_layer = context_layer.view(batch_size, seq_len, hidden_size)
        
        # Output projection
        attention_output = self.output(context_layer)
        
        return attention_output, present_key_value

class FeedForward(nn.Module):
    """Feed-forward network"""
    
    def __init__(self, config: RecBaseConfig):
        super().__init__()
        self.dense_1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.dense_2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout_prob)
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense_1(hidden_states)
        hidden_states = F.gelu(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.dense_2(hidden_states)
        return hidden_states
```

**I/O Specification**:
- **Input**: Concept ID sequences `(batch_size, seq_len, num_levels)`
- **Output**: Logits `(batch_size, seq_len, num_levels, vocab_size)` for next token prediction
- **Paper Mapping**: Implements Equation 4-5 from Section 3.3

## 3. Usage Examples

```python
# Initialize model
from recbase.models import RecBaseConfig, RecBaseModel

config = RecBaseConfig.small_config()  # For development
model = RecBaseModel(config)

# Training forward pass
concept_ids = torch.randint(0, config.vocab_size, (2, 10, config.num_levels))
outputs = model(concept_ids)

print(f"Logits shape: {outputs['logits'].shape}")  # (2, 10, 4, 2048)

# Compute training loss
target_ids = concept_ids[:, 1:, :]  # Shift targets
input_ids = concept_ids[:, :-1, :] # Shift inputs
loss = model.compute_loss(outputs['logits'][:, :-1, :, :], target_ids)
print(f"Training loss: {loss.item():.4f}")

# Generation
generated = model.generate(
    input_ids=concept_ids[:, :5, :],  # Use first 5 tokens as context
    max_length=20,
    temperature=0.8
)
print(f"Generated shape: {generated.shape}")  # (2, 25, 4)
```

## 4. YAGNI Compliance

### What's Included (MVP):
- ✅ Decoder-only transformer architecture
- ✅ Hierarchical concept ID embeddings
- ✅ Causal attention for autoregressive modeling
- ✅ Multi-level output prediction (Equation 4)
- ✅ Basic generation capabilities
- ✅ Training loss computation (Equation 5)

### What's Excluded (Add Later):
- ❌ Advanced generation strategies (beam search, nucleus sampling)
- ❌ Model parallelism and distributed training
- ❌ Gradient checkpointing for memory efficiency
- ❌ Dynamic batching and sequence packing
- ❌ Advanced attention mechanisms (sparse, local, etc.)
- ❌ Model compression and quantization

### Extension Points:
- Replace basic generation with advanced sampling strategies
- Add memory-efficient attention implementations
- Implement model parallelism for larger variants
- Add advanced regularization techniques
- Extend to different transformer architectures (T5, GPT variants)

This models module provides the core autoregressive transformer required for RecBase sequence modeling while maintaining direct alignment with the paper's methodology and YAGNI principles.

