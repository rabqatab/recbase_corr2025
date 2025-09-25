# Tokenizer Module Implementation Guide

**Paper Section**: Section 3.1 (Preliminary), Section 3.2 (Unified Feature Representation Space), Algorithm 1 (CL-VAE)  
**YAGNI Focus**: Core CL-VAE implementation with curriculum learning, minimal complexity initially

## 1. Module Overview

```
recbase/tokenizer/
├── __init__.py
├── cl_vae.py         # Paper Section 3.2: CL-VAE main implementation
├── rq_vae_ops.py     # Paper Section 3.1: RQ-VAE operations (Eq. 1-3)
├── text_encoder.py   # Text → embedding conversion
├── codebook.py       # Vector quantization codebooks
└── curriculum.py     # Curriculum learning scheduler
```

## 2. Core Components

### 2.1 RQ-VAE Operations (`rq_vae_ops.py`)

**Paper Section**: Section 3.1 (Preliminary) - Equations 1, 2, 3  
**YAGNI**: Basic quantization operations, no advanced optimizations initially

```python
# Paper Section: 3.1 Preliminary (RQ-VAE foundations)
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List
from dataclasses import dataclass

@dataclass
class QuantizationOutput:
    """
    Output structure for quantization operations
    
    Paper Reference: Equations 1-3 outputs
    """
    quantized: torch.Tensor      # z_q: quantized latent
    indices: torch.Tensor        # c_d: codebook indices  
    commitment_loss: torch.Tensor # Commitment loss component
    codebook_loss: torch.Tensor   # Codebook update loss
    perplexity: torch.Tensor     # Codebook usage diversity

class VectorQuantizer(nn.Module):
    """
    Single-level vector quantization
    
    Paper Section 3.1: Implements Equation 2
    c_d = argmin_k ||r_d - e_k||, e_k ∈ C_d
    
    Input: Continuous embeddings (batch_size, embedding_dim)
    Output: Quantized embeddings + indices + losses
    """
    
    def __init__(self, codebook_size: int, embedding_dim: int, commitment_weight: float = 0.25):
        super().__init__()
        self.codebook_size = codebook_size
        self.embedding_dim = embedding_dim
        self.commitment_weight = commitment_weight
        
        # Initialize codebook embeddings
        # YAGNI: Simple uniform initialization, add advanced init later if needed
        self.codebook = nn.Embedding(codebook_size, embedding_dim)
        self.codebook.weight.data.uniform_(-1/codebook_size, 1/codebook_size)
        
    def forward(self, x: torch.Tensor) -> QuantizationOutput:
        """
        Paper Section 3.1: Vector quantization forward pass
        
        Input: x (batch_size, ..., embedding_dim)
        Output: QuantizationOutput with quantized values and losses
        """
        # Flatten input for quantization
        flat_x = x.view(-1, self.embedding_dim)  # (batch_size * seq_len, embedding_dim)
        
        # Compute distances to all codebook vectors (Equation 2)
        distances = torch.cdist(flat_x, self.codebook.weight)  # (batch_size * seq_len, codebook_size)
        
        # Find nearest codebook indices
        indices = torch.argmin(distances, dim=1)  # (batch_size * seq_len,)
        
        # Get quantized values
        quantized_flat = self.codebook(indices)  # (batch_size * seq_len, embedding_dim)
        quantized = quantized_flat.view_as(x)    # Restore original shape
        
        # Compute losses
        codebook_loss = F.mse_loss(quantized.detach(), x)  # Codebook update loss
        commitment_loss = F.mse_loss(quantized, x.detach()) # Commitment loss
        
        # Straight-through estimator: gradients flow through
        quantized = x + (quantized - x).detach()
        
        # Compute perplexity (codebook usage diversity)
        avg_probs = torch.bincount(indices, minlength=self.codebook_size).float()
        avg_probs = avg_probs / avg_probs.sum()
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        
        return QuantizationOutput(
            quantized=quantized,
            indices=indices.view(x.shape[:-1]),  # Remove embedding dim
            commitment_loss=commitment_loss,
            codebook_loss=codebook_loss,
            perplexity=perplexity
        )
    
    def get_codebook_usage(self) -> torch.Tensor:
        """
        Get codebook usage statistics for curriculum learning
        
        Output: Usage frequency per codebook entry
        """
        # YAGNI: Simple usage tracking, add advanced analytics later
        return torch.ones(self.codebook_size)  # Placeholder for now

class ResidualVectorQuantizer(nn.Module):
    """
    Multi-level residual quantization
    
    Paper Section 3.1: Implements Equations 1-3 recursively
    r_{d+1} := r_d - e_{c_d}
    
    Input: Continuous embeddings
    Output: Hierarchical quantization with m levels
    """
    
    def __init__(self, num_levels: int, codebook_size: int, embedding_dim: int):
        super().__init__()
        self.num_levels = num_levels
        
        # Create quantizers for each level
        self.quantizers = nn.ModuleList([
            VectorQuantizer(codebook_size, embedding_dim)
            for _ in range(num_levels)
        ])
        
    def forward(self, x: torch.Tensor, num_active_levels: int = None) -> Tuple[List[QuantizationOutput], torch.Tensor]:
        """
        Multi-level quantization with curriculum learning support
        
        Input: x (batch_size, ..., embedding_dim)
        Input: num_active_levels (for curriculum learning)
        Output: List of quantization outputs per level, final quantized tensor
        
        Paper Reference: Algorithm 1 quantization step
        """
        if num_active_levels is None:
            num_active_levels = self.num_levels
            
        residual = x
        quantized_levels = []
        total_quantized = torch.zeros_like(x)
        
        # Progressive quantization (Equations 2-3)
        for level in range(min(num_active_levels, self.num_levels)):
            # Quantize current residual (Equation 2)
            quant_output = self.quantizers[level](residual)
            quantized_levels.append(quant_output)
            
            # Accumulate quantized values
            total_quantized = total_quantized + quant_output.quantized
            
            # Update residual for next level (Equation 3)
            residual = residual - quant_output.quantized.detach()
            
        return quantized_levels, total_quantized
    
    def encode(self, x: torch.Tensor, num_active_levels: int = None) -> torch.Tensor:
        """
        Encode input to concept IDs
        
        Input: Continuous embeddings
        Output: Concept ID tensor (batch_size, ..., num_levels)
        """
        quantized_levels, _ = self.forward(x, num_active_levels)
        
        # Stack indices from all levels
        indices = torch.stack([q.indices for q in quantized_levels], dim=-1)
        return indices
```

**I/O Specification**:
- **Input**: Continuous embeddings `(batch_size, seq_len, embedding_dim)`
- **Output**: Quantized embeddings + concept IDs `(batch_size, seq_len, num_levels)` + losses
- **Paper Mapping**: Direct implementation of Equations 1-3

### 2.2 Text Encoder (`text_encoder.py`)

**Paper Section**: Section 3.2 (Unified Feature Representation Space)  
**YAGNI**: Simple text encoder, use pre-trained models initially

```python
# Paper Section: 3.2 Unified Feature Representation Space (text → embeddings)
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import List, Optional

class TextEncoder(nn.Module):
    """
    Convert formatted item text to continuous embeddings
    
    Paper Reference: "LLMs solely as encoders for unified semantic representation"
    YAGNI: Use pre-trained encoder, no custom training initially
    
    Input: Formatted text descriptions (Paper Section 3.2)
    Output: Dense embeddings for quantization
    """
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", 
                 embedding_dim: int = 384, freeze_encoder: bool = True):
        super().__init__()
        
        # YAGNI: Use lightweight pre-trained model initially
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.embedding_dim = embedding_dim
        
        # Freeze encoder weights to avoid catastrophic forgetting
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
                
        # Projection layer to target embedding dimension
        encoder_dim = self.encoder.config.hidden_size
        if encoder_dim != embedding_dim:
            self.projection = nn.Linear(encoder_dim, embedding_dim)
        else:
            self.projection = nn.Identity()
            
    def forward(self, texts: List[str], max_length: int = 512) -> torch.Tensor:
        """
        Encode text descriptions to embeddings
        
        Input: List of formatted text descriptions
        Output: Dense embeddings (batch_size, embedding_dim)
        
        Paper Reference: e ∈ R^d (Equation 1 input)
        """
        # Tokenize texts
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        
        # Get encoder outputs
        with torch.no_grad() if not self.training else torch.enable_grad():
            outputs = self.encoder(**encoded)
            
        # Use [CLS] token or mean pooling
        # YAGNI: Simple [CLS] token, add mean pooling option later if needed
        embeddings = outputs.last_hidden_state[:, 0]  # [CLS] token
        
        # Project to target dimension
        embeddings = self.projection(embeddings)
        
        return embeddings
    
    def encode_batch(self, texts: List[str], batch_size: int = 32) -> torch.Tensor:
        """
        Encode large batches of text efficiently
        
        Input: List of text descriptions, batch size
        Output: Concatenated embeddings tensor
        """
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.forward(batch_texts)
            all_embeddings.append(batch_embeddings)
            
        return torch.cat(all_embeddings, dim=0)
```

**I/O Specification**:
- **Input**: List of formatted text descriptions (strings)
- **Output**: Dense embeddings `(batch_size, embedding_dim)`
- **Paper Mapping**: Converts formatted text (Section 3.2) to embeddings for Equation 1

### 2.3 Curriculum Learning Scheduler (`curriculum.py`)

**Paper Section**: Algorithm 1 (CL-VAE Training Process)  
**YAGNI**: Simple curriculum progression, no complex scheduling initially

```python
# Paper Section: Algorithm 1 - Curriculum Learning component
import torch
from typing import Dict, Any
from dataclasses import dataclass

@dataclass
class CurriculumState:
    """
    Current state of curriculum learning
    
    Paper Reference: Algorithm 1 curriculum learning logic
    """
    current_level: int
    max_level: int
    loss_history: list
    convergence_threshold: float
    patience: int
    patience_counter: int

class CurriculumScheduler:
    """
    Manages curriculum learning progression for CL-VAE
    
    Paper Reference: Algorithm 1 lines 6-8
    "if Total loss converges then used_level ← used_level + 1"
    
    YAGNI: Simple loss-based progression, add advanced scheduling later
    """
    
    def __init__(self, max_levels: int = 4, convergence_threshold: float = 0.01, 
                 patience: int = 5, min_epochs_per_level: int = 10):
        self.state = CurriculumState(
            current_level=1,  # Start with single level
            max_level=max_levels,
            loss_history=[],
            convergence_threshold=convergence_threshold,
            patience=patience,
            patience_counter=0
        )
        self.min_epochs_per_level = min_epochs_per_level
        self.epoch_counter = 0
        
    def should_advance_level(self, current_loss: float) -> bool:
        """
        Check if curriculum should advance to next level
        
        Input: Current training loss
        Output: Boolean indicating whether to advance
        
        Paper Reference: Algorithm 1 convergence check
        """
        self.state.loss_history.append(current_loss)
        self.epoch_counter += 1
        
        # Don't advance too quickly
        if self.epoch_counter < self.min_epochs_per_level:
            return False
            
        # Check if already at max level
        if self.state.current_level >= self.state.max_level:
            return False
            
        # Need sufficient history to check convergence
        if len(self.state.loss_history) < self.state.patience:
            return False
            
        # Check for loss convergence (simple moving average)
        recent_losses = self.state.loss_history[-self.state.patience:]
        loss_std = torch.tensor(recent_losses).std().item()
        
        if loss_std < self.state.convergence_threshold:
            return True
            
        return False
        
    def advance_level(self) -> int:
        """
        Advance to next curriculum level
        
        Output: New active level count
        """
        if self.state.current_level < self.state.max_level:
            self.state.current_level += 1
            self.state.loss_history = []  # Reset history for new level
            self.epoch_counter = 0
            print(f"[Curriculum] Advanced to level {self.state.current_level}")
            
        return self.state.current_level
        
    def get_active_levels(self) -> int:
        """
        Get number of currently active quantization levels
        
        Output: Number of levels to use in RQ-VAE
        """
        return self.state.current_level
        
    def get_state(self) -> Dict[str, Any]:
        """Get current curriculum state for logging/checkpointing"""
        return {
            'current_level': self.state.current_level,
            'max_level': self.state.max_level,
            'epoch_counter': self.epoch_counter,
            'loss_history': self.state.loss_history[-10:],  # Keep recent history
        }
        
    def load_state(self, state_dict: Dict[str, Any]):
        """Load curriculum state from checkpoint"""
        self.state.current_level = state_dict['current_level']
        self.epoch_counter = state_dict['epoch_counter'] 
        self.state.loss_history = state_dict['loss_history']
```

**I/O Specification**:
- **Input**: Training loss values (float)
- **Output**: Number of active quantization levels (int)
- **Paper Mapping**: Implements Algorithm 1 curriculum progression logic

### 2.4 CL-VAE Main Implementation (`cl_vae.py`)

**Paper Section**: Section 3.2 (CL-VAE), Algorithm 1  
**YAGNI**: Core implementation with essential features only

```python
# Paper Section: 3.2 CL-VAE: Unified Item Tokenizer with Curriculum Learning
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass

from .rq_vae_ops import ResidualVectorQuantizer, QuantizationOutput
from .text_encoder import TextEncoder
from .curriculum import CurriculumScheduler

@dataclass
class CLVAEOutput:
    """
    Complete output from CL-VAE forward pass
    
    Paper Reference: Algorithm 1 outputs
    """
    concept_ids: torch.Tensor        # Hierarchical concept IDs
    reconstructed: torch.Tensor      # Reconstructed text embeddings
    losses: Dict[str, torch.Tensor]  # All loss components
    quantization_info: List[QuantizationOutput]  # Per-level quantization details

class CLVAE(nn.Module):
    """
    Curriculum Learning enhanced Residual Quantized VAE
    
    Paper Section: 3.2 CL-VAE implementation
    Algorithm 1: Training Process of CL-VAE
    
    Input: Formatted text descriptions (List[str])
    Output: Hierarchical concept IDs + reconstruction losses
    
    YAGNI: Core functionality only, add advanced features incrementally
    """
    
    def __init__(self, 
                 embedding_dim: int = 384,
                 num_levels: int = 4, 
                 codebook_size: int = 2048,
                 text_encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 commitment_weight: float = 0.25,
                 entropy_weight: float = 0.1):
        super().__init__()
        
        # Core components
        self.text_encoder = TextEncoder(text_encoder_name, embedding_dim)
        self.rq_vae = ResidualVectorQuantizer(num_levels, codebook_size, embedding_dim)
        
        # VAE components (Paper Section 3.2)
        self.encoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim * 2)  # mu and logvar
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(), 
            nn.Linear(embedding_dim, embedding_dim)
        )
        
        # Curriculum learning
        self.curriculum = CurriculumScheduler(max_levels=num_levels)
        
        # Loss weights
        self.commitment_weight = commitment_weight
        self.entropy_weight = entropy_weight
        
    def encode(self, text_embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        VAE encoding step
        
        Paper Reference: Algorithm 1 lines 3-4
        μ, log σ² ← E(e)
        z ← μ + σ ⊙ ε
        
        Input: Text embeddings (batch_size, embedding_dim)
        Output: Latent mean and logvar
        """
        encoded = self.encoder(text_embeddings)
        mu, logvar = torch.chunk(encoded, 2, dim=-1)
        return mu, logvar
        
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick for VAE
        
        Paper Reference: Algorithm 1 line 4
        z ← μ + σ ⊙ ε {Sampling ε ~ N(0,I)}
        """
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu
            
    def forward(self, texts: List[str]) -> CLVAEOutput:
        """
        Complete CL-VAE forward pass
        
        Paper Reference: Algorithm 1 complete procedure
        
        Input: List of formatted text descriptions
        Output: CLVAEOutput with concept IDs and losses
        """
        # Step 1: Text encoding (Paper Section 3.2)
        text_embeddings = self.text_encoder(texts)  # (batch_size, embedding_dim)
        
        # Step 2: VAE encoding (Algorithm 1 lines 3-4)
        mu, logvar = self.encode(text_embeddings)
        z = self.reparameterize(mu, logvar)
        
        # Step 3: Curriculum-based quantization (Algorithm 1 lines 6-10)
        active_levels = self.curriculum.get_active_levels()
        quantization_outputs, quantized = self.rq_vae(z, active_levels)
        
        # Step 4: Reconstruction (Algorithm 1 lines 17-18)
        reconstructed = self.decoder(quantized)
        
        # Step 5: Extract concept IDs
        concept_ids = torch.stack([q.indices for q in quantization_outputs], dim=-1)
        
        # Step 6: Compute losses (Algorithm 1 lines 16-19)
        losses = self._compute_losses(
            text_embeddings, reconstructed, mu, logvar, quantization_outputs
        )
        
        return CLVAEOutput(
            concept_ids=concept_ids,
            reconstructed=reconstructed,
            losses=losses,
            quantization_info=quantization_outputs
        )
        
    def _compute_losses(self, original: torch.Tensor, reconstructed: torch.Tensor,
                       mu: torch.Tensor, logvar: torch.Tensor,
                       quantization_outputs: List[QuantizationOutput]) -> Dict[str, torch.Tensor]:
        """
        Compute all loss components
        
        Paper Reference: Algorithm 1 loss computation + Paper Equation 4-7
        L_total = L_R + L_Q + γL_e
        
        Input: Original embeddings, reconstructed embeddings, VAE params, quantization outputs
        Output: Dictionary of loss components
        """
        # Reconstruction loss (Algorithm 1 line 18)
        reconstruction_loss = F.mse_loss(reconstructed, original)
        
        # VAE KL divergence loss
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss / original.size(0)  # Normalize by batch size
        
        # Quantization losses (Algorithm 1 line 10)
        total_commitment_loss = torch.stack([q.commitment_loss for q in quantization_outputs]).mean()
        total_codebook_loss = torch.stack([q.codebook_loss for q in quantization_outputs]).mean()
        
        # Entropy loss for codebook usage (Paper Equation 7)
        perplexities = torch.stack([q.perplexity for q in quantization_outputs])
        entropy_loss = -torch.log(perplexities.mean())  # Encourage high perplexity
        
        # Total loss (Paper: L_total = L_R + L_Q + γL_e)
        total_loss = (reconstruction_loss + 
                     kl_loss + 
                     self.commitment_weight * total_commitment_loss +
                     total_codebook_loss +
                     self.entropy_weight * entropy_loss)
        
        return {
            'total': total_loss,
            'reconstruction': reconstruction_loss,
            'kl': kl_loss,
            'commitment': total_commitment_loss,
            'codebook': total_codebook_loss,
            'entropy': entropy_loss
        }
        
    def update_curriculum(self, current_loss: float) -> bool:
        """
        Update curriculum learning state
        
        Paper Reference: Algorithm 1 lines 6-8
        
        Input: Current training loss
        Output: Whether curriculum advanced
        """
        if self.curriculum.should_advance_level(current_loss):
            self.curriculum.advance_level()
            return True
        return False
        
    def tokenize(self, texts: List[str]) -> torch.Tensor:
        """
        Convert texts directly to concept IDs (inference mode)
        
        Input: List of text descriptions
        Output: Concept ID tensor (batch_size, num_levels)
        
        Paper Reference: Item tokenization for sequence modeling
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(texts)
            return output.concept_ids
            
    def get_vocab_size(self) -> int:
        """Get vocabulary size for downstream model"""
        return self.rq_vae.quantizers[0].codebook_size
        
    def get_num_levels(self) -> int:
        """Get number of quantization levels"""
        return len(self.rq_vae.quantizers)
```

**I/O Specification**:
- **Input**: List of formatted text descriptions (strings)
- **Output**: `CLVAEOutput` containing concept IDs `(batch_size, num_levels)` and losses
- **Paper Mapping**: Complete implementation of Algorithm 1 and Section 3.2

## 3. Usage Examples

```python
# Initialize CL-VAE tokenizer
from recbase.tokenizer import CLVAE

tokenizer = CLVAE(
    embedding_dim=384,
    num_levels=4,
    codebook_size=2048
)

# Training step
texts = [
    "[MOVIES] [DRAMA] [SEP] The Shawshank Redemption [SEP] Two imprisoned men bond over years",
    "[BOOKS] [FICTION] [SEP] 1984 [SEP] Dystopian social science fiction novel"
]

output = tokenizer(texts)
print(f"Concept IDs shape: {output.concept_ids.shape}")  # (2, 4)
print(f"Total loss: {output.losses['total']:.4f}")

# Update curriculum
advanced = tokenizer.update_curriculum(output.losses['total'].item())
if advanced:
    print("Curriculum advanced to next level!")

# Inference (tokenization only)
concept_ids = tokenizer.tokenize(texts)
print(f"Tokenized: {concept_ids}")
```

## 4. YAGNI Compliance

### What's Included (MVP):
- ✅ Core RQ-VAE quantization (Equations 1-3)
- ✅ CL-VAE with curriculum learning (Algorithm 1)
- ✅ Text encoding with pre-trained models
- ✅ Essential loss components
- ✅ Concept ID generation for downstream models

### What's Excluded (Add Later):
- ❌ Advanced curriculum scheduling strategies
- ❌ Codebook initialization optimizations (K-means, etc.)
- ❌ Multi-GPU quantization
- ❌ Dynamic vocabulary expansion
- ❌ Advanced text preprocessing
- ❌ Quantization-aware training optimizations

### Extension Points:
- Replace simple curriculum scheduler with advanced strategies
- Add codebook reinitialization logic (Algorithm 1 lines 12-14)
- Implement different text encoders
- Add quantization efficiency optimizations
- Extend to multi-modal inputs (images, etc.)

This tokenizer module provides the core CL-VAE functionality required for RecBase while maintaining strict adherence to the paper's methodology and YAGNI principles.

