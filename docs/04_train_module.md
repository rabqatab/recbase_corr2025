# Training Module Implementation Guide

**Paper Section**: Section 3.2 (CL-VAE Training), Section 3.3 (AR Training), Algorithm 1  
**YAGNI Focus**: Two-stage training pipeline - tokenizer pretraining then autoregressive training

## 1. Module Overview

```
recbase/train/
├── __init__.py
├── train_tokenizer.py    # Paper Section 3.2 + Algorithm 1: CL-VAE training
├── train_ar.py           # Paper Section 3.3: Autoregressive model training  
├── trainer_base.py       # Common training utilities
├── optimizers.py         # Optimizer configurations
└── schedulers.py         # Learning rate scheduling
```

## 2. Core Components

### 2.1 Base Trainer (`trainer_base.py`)

**Paper Section**: General Training Infrastructure  
**YAGNI**: Basic training loop with essential features only

```python
# Paper Section: Training Infrastructure (not explicitly covered but necessary)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Any, Optional, Callable
import logging
from dataclasses import dataclass
import json
import time

@dataclass
class TrainingConfig:
    """
    Base training configuration
    
    YAGNI: Essential parameters only, add advanced options later
    """
    # Training hyperparameters
    batch_size: int = 32
    learning_rate: float = 1e-4
    num_epochs: int = 10
    gradient_clip_norm: float = 1.0
    
    # Optimization
    optimizer: str = "adamw"
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    
    # Checkpointing
    save_every_n_epochs: int = 1
    checkpoint_dir: str = "./checkpoints"
    
    # Logging
    log_every_n_steps: int = 100
    eval_every_n_epochs: int = 1
    
    # Device and precision
    device: str = "auto"  # auto, cpu, cuda
    mixed_precision: bool = False  # Add AMP later if needed
    
    # YAGNI: Add distributed training options later
    
    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}

class BaseTrainer:
    """
    Base trainer class with common functionality
    
    YAGNI: Essential training loop, add advanced features incrementally
    """
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = self._setup_device()
        self.logger = self._setup_logging()
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = float('inf')
        
        # Setup checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
    def _setup_device(self) -> torch.device:
        """Setup training device"""
        if self.config.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(self.config.device)
            
        self.logger.info(f"Using device: {device}")
        return device
        
    def _setup_logging(self) -> logging.Logger:
        """Setup training logger"""
        logger = logging.getLogger(f"{self.__class__.__name__}")
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            
        return logger
        
    def save_checkpoint(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                       epoch: int, metrics: Dict[str, float], 
                       filename: Optional[str] = None) -> Path:
        """
        Save training checkpoint
        
        Input: Model, optimizer, epoch, metrics
        Output: Path to saved checkpoint
        
        YAGNI: Basic checkpointing, add advanced features later
        """
        if filename is None:
            filename = f"checkpoint_epoch_{epoch}.pt"
            
        checkpoint_path = self.checkpoint_dir / filename
        
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config.to_dict(),
            'timestamp': time.time()
        }
        
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Checkpoint saved to {checkpoint_path}")
        
        return checkpoint_path
        
    def load_checkpoint(self, checkpoint_path: Path, model: nn.Module, 
                       optimizer: torch.optim.Optimizer) -> Dict[str, Any]:
        """
        Load training checkpoint
        
        Input: Checkpoint path, model, optimizer
        Output: Checkpoint metadata
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        
        self.logger.info(f"Checkpoint loaded from {checkpoint_path}")
        return checkpoint
        
    def log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = "train"):
        """
        Log training metrics
        
        YAGNI: Simple console logging, add W&B/tensorboard later if needed
        """
        metric_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        self.logger.info(f"[{prefix}] Step {step} | {metric_str}")
        
        # YAGNI: Add advanced logging backends later
        # if self.wandb_run:
        #     wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()}, step=step)
```

**I/O Specification**:
- **Input**: Training configuration, model, optimizer
- **Output**: Training checkpoints, logged metrics
- **Paper Mapping**: Provides infrastructure for Algorithm 1 and Section 3.3 training

### 2.2 Tokenizer Training (`train_tokenizer.py`)

**Paper Section**: Section 3.2 (CL-VAE), Algorithm 1  
**YAGNI**: Focus on core CL-VAE training with curriculum learning

```python
# Paper Section: 3.2 CL-VAE + Algorithm 1 Training Process
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import Dict, List, Any
from pathlib import Path
import pandas as pd

from .trainer_base import BaseTrainer, TrainingConfig
from ..tokenizer import CLVAE
from ..data.schema import ItemRecord

@dataclass
class TokenizerTrainingConfig(TrainingConfig):
    """
    Configuration for tokenizer training
    
    Paper Reference: Algorithm 1 hyperparameters
    """
    # CL-VAE specific parameters
    embedding_dim: int = 384
    num_levels: int = 4
    codebook_size: int = 2048
    commitment_weight: float = 0.25
    entropy_weight: float = 0.1
    
    # Curriculum learning
    curriculum_patience: int = 5
    curriculum_threshold: float = 0.01
    min_epochs_per_level: int = 10
    
    # Text processing
    text_encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_text_length: int = 512

class ItemTextDataset(Dataset):
    """
    Dataset for tokenizer training
    
    Input: Formatted item text descriptions
    Output: Text strings for CL-VAE training
    
    Paper Reference: "uniformly extract textual representations of items"
    """
    
    def __init__(self, items_file: Path, max_items: Optional[int] = None):
        """
        Load item dataset for tokenizer training
        
        Input: Path to preprocessed items parquet file
        """
        # Load preprocessed items
        df = pd.read_parquet(items_file)
        
        if max_items:
            df = df.head(max_items)
            
        # Extract formatted text
        self.texts = df['formatted_text'].tolist()
        
        # Filter out empty texts
        self.texts = [text for text in self.texts if text and text.strip()]
        
        print(f"Loaded {len(self.texts)} items for tokenizer training")
        
    def __len__(self) -> int:
        return len(self.texts)
        
    def __getitem__(self, idx: int) -> str:
        return self.texts[idx]

class TokenizerTrainer(BaseTrainer):
    """
    Trainer for CL-VAE tokenizer
    
    Paper Section: 3.2 CL-VAE training + Algorithm 1
    
    Input: Formatted item texts
    Output: Trained CL-VAE tokenizer
    """
    
    def __init__(self, config: TokenizerTrainingConfig):
        super().__init__(config)
        self.config = config
        
        # Initialize CL-VAE model
        self.model = CLVAE(
            embedding_dim=config.embedding_dim,
            num_levels=config.num_levels,
            codebook_size=config.codebook_size,
            text_encoder_name=config.text_encoder_name,
            commitment_weight=config.commitment_weight,
            entropy_weight=config.entropy_weight
        ).to(self.device)
        
        # Setup optimizer
        self.optimizer = self._setup_optimizer()
        
        # Training metrics
        self.training_history = []
        
    def _setup_optimizer(self) -> torch.optim.Optimizer:
        """Setup optimizer for tokenizer training"""
        if self.config.optimizer.lower() == "adamw":
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
        else:
            raise NotImplementedError(f"Optimizer {self.config.optimizer} not implemented")
            
    def train(self, train_dataset: ItemTextDataset, 
             val_dataset: Optional[ItemTextDataset] = None) -> Dict[str, Any]:
        """
        Main training loop for CL-VAE tokenizer
        
        Paper Reference: Algorithm 1 complete training procedure
        
        Input: Training dataset, optional validation dataset
        Output: Training history and final metrics
        """
        self.logger.info("Starting tokenizer training...")
        self.logger.info(f"Training samples: {len(train_dataset)}")
        
        # Setup data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0  # YAGNI: Single process initially
        )
        
        val_loader = None
        if val_dataset:
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=0
            )
        
        # Training loop
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            
            # Training phase
            train_metrics = self._train_epoch(train_loader)
            
            # Validation phase
            val_metrics = {}
            if val_loader:
                val_metrics = self._validate_epoch(val_loader)
            
            # Update curriculum learning
            # Paper Reference: Algorithm 1 lines 6-8
            curriculum_advanced = self.model.update_curriculum(train_metrics['total_loss'])
            if curriculum_advanced:
                self.logger.info(f"Curriculum advanced to level {self.model.curriculum.get_active_levels()}")
            
            # Log metrics
            all_metrics = {**train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}}
            all_metrics['curriculum_level'] = self.model.curriculum.get_active_levels()
            
            self.log_metrics(all_metrics, epoch, prefix="tokenizer")
            self.training_history.append(all_metrics)
            
            # Save checkpoint
            if (epoch + 1) % self.config.save_every_n_epochs == 0:
                self.save_checkpoint(
                    self.model, self.optimizer, epoch, all_metrics,
                    f"tokenizer_epoch_{epoch}.pt"
                )
        
        self.logger.info("Tokenizer training completed!")
        
        # Save final model
        final_checkpoint = self.save_checkpoint(
            self.model, self.optimizer, self.config.num_epochs - 1,
            self.training_history[-1], "tokenizer_final.pt"
        )
        
        return {
            'training_history': self.training_history,
            'final_checkpoint': str(final_checkpoint),
            'final_metrics': self.training_history[-1]
        }
        
    def _train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Single training epoch
        
        Paper Reference: Algorithm 1 training step
        """
        self.model.train()
        
        epoch_losses = {
            'total_loss': 0.0,
            'reconstruction_loss': 0.0,
            'kl_loss': 0.0,
            'commitment_loss': 0.0,
            'codebook_loss': 0.0,
            'entropy_loss': 0.0
        }
        
        num_batches = 0
        
        for batch_idx, texts in enumerate(train_loader):
            self.global_step += 1
            
            # Forward pass (Algorithm 1 complete procedure)
            self.optimizer.zero_grad()
            
            try:
                output = self.model(texts)
                loss = output.losses['total']
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                if self.config.gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config.gradient_clip_norm
                    )
                
                self.optimizer.step()
                
                # Accumulate losses
                for key, value in output.losses.items():
                    if key in epoch_losses:
                        epoch_losses[key] += value.item()
                
                num_batches += 1
                
                # Log step metrics
                if self.global_step % self.config.log_every_n_steps == 0:
                    step_metrics = {k: v.item() for k, v in output.losses.items()}
                    step_metrics['curriculum_level'] = self.model.curriculum.get_active_levels()
                    self.log_metrics(step_metrics, self.global_step, "train_step")
                    
            except Exception as e:
                self.logger.error(f"Error in training step {batch_idx}: {e}")
                continue
        
        # Average losses over epoch
        if num_batches > 0:
            for key in epoch_losses:
                epoch_losses[key] /= num_batches
        
        return epoch_losses
        
    def _validate_epoch(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validation epoch
        
        Input: Validation data loader
        Output: Validation metrics
        """
        self.model.eval()
        
        val_losses = {
            'total_loss': 0.0,
            'reconstruction_loss': 0.0,
            'kl_loss': 0.0,
            'commitment_loss': 0.0,
            'codebook_loss': 0.0,
            'entropy_loss': 0.0
        }
        
        num_batches = 0
        
        with torch.no_grad():
            for texts in val_loader:
                try:
                    output = self.model(texts)
                    
                    # Accumulate losses
                    for key, value in output.losses.items():
                        if key in val_losses:
                            val_losses[key] += value.item()
                    
                    num_batches += 1
                    
                except Exception as e:
                    self.logger.error(f"Error in validation step: {e}")
                    continue
        
        # Average losses
        if num_batches > 0:
            for key in val_losses:
                val_losses[key] /= num_batches
        
        return val_losses
        
    def save_tokenizer(self, save_path: Path) -> Path:
        """
        Save trained tokenizer for inference
        
        Input: Save path
        Output: Path to saved tokenizer
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save model state
        model_path = save_path / "tokenizer.pt"
        torch.save(self.model.state_dict(), model_path)
        
        # Save configuration
        config_path = save_path / "tokenizer_config.json"
        config_dict = {
            'embedding_dim': self.config.embedding_dim,
            'num_levels': self.config.num_levels,
            'codebook_size': self.config.codebook_size,
            'text_encoder_name': self.config.text_encoder_name,
            'commitment_weight': self.config.commitment_weight,
            'entropy_weight': self.config.entropy_weight
        }
        
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        self.logger.info(f"Tokenizer saved to {save_path}")
        return save_path
```

**I/O Specification**:
- **Input**: Item text dataset (formatted descriptions)
- **Output**: Trained CL-VAE tokenizer + checkpoints + metrics
- **Paper Mapping**: Implements Algorithm 1 complete training procedure

### 2.3 Autoregressive Training (`train_ar.py`)

**Paper Section**: Section 3.3 (Autoregressive Modeling)  
**YAGNI**: Standard language modeling training on concept ID sequences

```python
# Paper Section: 3.3 Autoregressive Modeling Training
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import Dict, List, Any, Tuple
from pathlib import Path
import pandas as pd
import numpy as np

from .trainer_base import BaseTrainer, TrainingConfig
from ..models import RecBaseModel, RecBaseConfig
from ..tokenizer import CLVAE

@dataclass
class ARTrainingConfig(TrainingConfig):
    """
    Configuration for autoregressive model training
    
    Paper Reference: Section 3.3 training hyperparameters
    """
    # Model configuration
    model_config: RecBaseConfig = None
    
    # Sequence modeling
    max_sequence_length: int = 512
    min_sequence_length: int = 5
    
    # Training data
    negative_sampling_ratio: float = 1.0  # Ratio of negative to positive samples
    
    # Tokenizer
    tokenizer_path: str = "./checkpoints/tokenizer"

class SequenceDataset(Dataset):
    """
    Dataset for autoregressive training on concept ID sequences
    
    Input: User interaction sequences + item metadata
    Output: (input_sequence, target_sequence) pairs
    
    Paper Reference: "user's interaction history into a sequence of concept IDs"
    """
    
    def __init__(self, sequences_file: Path, items_file: Path, tokenizer: CLVAE,
                 max_seq_len: int = 512, min_seq_len: int = 5):
        """
        Load sequence dataset for AR training
        
        Input: Sequences file, items file, trained tokenizer
        """
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len
        
        # Load user sequences
        sequences_df = pd.read_parquet(sequences_file)
        items_df = pd.read_parquet(items_file)
        
        # Create item_id -> formatted_text mapping
        self.item_texts = dict(zip(items_df['item_id'], items_df['formatted_text']))
        
        # Process sequences
        self.sequences = []
        for _, row in sequences_df.iterrows():
            sequence = row['sequence'].split('|')
            
            # Filter by length
            if len(sequence) >= min_seq_len:
                # Truncate if too long
                if len(sequence) > max_seq_len:
                    sequence = sequence[-max_seq_len:]
                self.sequences.append(sequence)
        
        print(f"Loaded {len(self.sequences)} sequences for AR training")
        
        # Pre-tokenize all unique items for efficiency
        self._precompute_concept_ids()
        
    def _precompute_concept_ids(self):
        """
        Pre-tokenize all unique items to concept IDs
        
        YAGNI: Simple caching, add advanced caching later if needed
        """
        unique_items = set()
        for seq in self.sequences:
            unique_items.update(seq)
        
        # Get texts for unique items
        unique_texts = []
        unique_item_ids = []
        for item_id in unique_items:
            if item_id in self.item_texts:
                unique_texts.append(self.item_texts[item_id])
                unique_item_ids.append(item_id)
        
        # Tokenize in batches
        print(f"Pre-tokenizing {len(unique_texts)} unique items...")
        batch_size = 32
        all_concept_ids = []
        
        self.tokenizer.eval()
        with torch.no_grad():
            for i in range(0, len(unique_texts), batch_size):
                batch_texts = unique_texts[i:i + batch_size]
                batch_concept_ids = self.tokenizer.tokenize(batch_texts)
                all_concept_ids.append(batch_concept_ids)
        
        # Create mapping
        all_concept_ids = torch.cat(all_concept_ids, dim=0)
        self.item_concept_ids = dict(zip(unique_item_ids, all_concept_ids))
        
        print(f"Pre-tokenization complete. Cached {len(self.item_concept_ids)} items.")
        
    def __len__(self) -> int:
        return len(self.sequences)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get training sample
        
        Output: (input_sequence, target_sequence) concept ID tensors
        """
        sequence = self.sequences[idx]
        
        # Convert item IDs to concept IDs
        concept_ids = []
        for item_id in sequence:
            if item_id in self.item_concept_ids:
                concept_ids.append(self.item_concept_ids[item_id])
        
        if len(concept_ids) < 2:
            # Fallback: return random sequence if current one is invalid
            return self.__getitem__(np.random.randint(len(self.sequences)))
        
        # Stack concept IDs
        concept_sequence = torch.stack(concept_ids)  # (seq_len, num_levels)
        
        # Create input/target pairs for autoregressive training
        input_sequence = concept_sequence[:-1]   # All but last
        target_sequence = concept_sequence[1:]   # All but first
        
        return input_sequence, target_sequence

class ARTrainer(BaseTrainer):
    """
    Trainer for autoregressive RecBase model
    
    Paper Section: 3.3 Autoregressive training
    
    Input: Concept ID sequences from trained tokenizer
    Output: Trained RecBase model
    """
    
    def __init__(self, config: ARTrainingConfig):
        super().__init__(config)
        self.config = config
        
        # Load tokenizer
        self.tokenizer = self._load_tokenizer()
        
        # Initialize model
        if config.model_config is None:
            config.model_config = RecBaseConfig.small_config()
            
        # Update model config with tokenizer info
        config.model_config.vocab_size = self.tokenizer.get_vocab_size()
        config.model_config.num_levels = self.tokenizer.get_num_levels()
        
        self.model = RecBaseModel(config.model_config).to(self.device)
        
        # Setup optimizer
        self.optimizer = self._setup_optimizer()
        
        # Training state
        self.training_history = []
        
        self.logger.info(f"Initialized AR model with {sum(p.numel() for p in self.model.parameters())} parameters")
        
    def _load_tokenizer(self) -> CLVAE:
        """Load trained tokenizer"""
        tokenizer_path = Path(self.config.tokenizer_path)
        
        # Load configuration
        config_path = tokenizer_path / "tokenizer_config.json"
        with open(config_path, 'r') as f:
            tokenizer_config = json.load(f)
        
        # Initialize tokenizer
        tokenizer = CLVAE(**tokenizer_config)
        
        # Load weights
        model_path = tokenizer_path / "tokenizer.pt"
        tokenizer.load_state_dict(torch.load(model_path, map_location=self.device))
        tokenizer.to(self.device)
        tokenizer.eval()
        
        self.logger.info(f"Loaded tokenizer from {tokenizer_path}")
        return tokenizer
        
    def _setup_optimizer(self) -> torch.optim.Optimizer:
        """Setup optimizer for AR training"""
        if self.config.optimizer.lower() == "adamw":
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
        else:
            raise NotImplementedError(f"Optimizer {self.config.optimizer} not implemented")
            
    def train(self, train_dataset: SequenceDataset,
             val_dataset: Optional[SequenceDataset] = None) -> Dict[str, Any]:
        """
        Main training loop for autoregressive model
        
        Paper Reference: Section 3.3 training procedure
        
        Input: Training dataset, optional validation dataset
        Output: Training history and metrics
        """
        self.logger.info("Starting autoregressive training...")
        self.logger.info(f"Training sequences: {len(train_dataset)}")
        
        # Setup data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=self._collate_fn
        )
        
        val_loader = None
        if val_dataset:
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=self._collate_fn
            )
        
        # Training loop
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            
            # Training phase
            train_metrics = self._train_epoch(train_loader)
            
            # Validation phase
            val_metrics = {}
            if val_loader:
                val_metrics = self._validate_epoch(val_loader)
            
            # Log metrics
            all_metrics = {**train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}}
            self.log_metrics(all_metrics, epoch, prefix="ar")
            self.training_history.append(all_metrics)
            
            # Save checkpoint
            if (epoch + 1) % self.config.save_every_n_epochs == 0:
                self.save_checkpoint(
                    self.model, self.optimizer, epoch, all_metrics,
                    f"ar_model_epoch_{epoch}.pt"
                )
        
        self.logger.info("AR training completed!")
        
        # Save final model
        final_checkpoint = self.save_checkpoint(
            self.model, self.optimizer, self.config.num_epochs - 1,
            self.training_history[-1], "ar_model_final.pt"
        )
        
        return {
            'training_history': self.training_history,
            'final_checkpoint': str(final_checkpoint),
            'final_metrics': self.training_history[-1]
        }
        
    def _collate_fn(self, batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Collate function for batching variable-length sequences
        
        Input: List of (input_seq, target_seq) pairs
        Output: Batched and padded tensors
        
        YAGNI: Simple padding, add more efficient strategies later
        """
        input_seqs, target_seqs = zip(*batch)
        
        # Find max length in batch
        max_len = max(seq.size(0) for seq in input_seqs)
        num_levels = input_seqs[0].size(1)
        
        # Pad sequences
        batch_size = len(input_seqs)
        padded_inputs = torch.zeros(batch_size, max_len, num_levels, dtype=torch.long)
        padded_targets = torch.zeros(batch_size, max_len, num_levels, dtype=torch.long)
        attention_mask = torch.zeros(batch_size, max_len, dtype=torch.float)
        
        for i, (input_seq, target_seq) in enumerate(zip(input_seqs, target_seqs)):
            seq_len = input_seq.size(0)
            padded_inputs[i, :seq_len] = input_seq
            padded_targets[i, :seq_len] = target_seq
            attention_mask[i, :seq_len] = 1.0
        
        return padded_inputs, padded_targets, attention_mask
        
    def _train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Single training epoch for AR model
        
        Paper Reference: Section 3.3 loss computation (Equation 5)
        """
        self.model.train()
        
        epoch_loss = 0.0
        num_batches = 0
        
        for batch_idx, (input_ids, target_ids, attention_mask) in enumerate(train_loader):
            self.global_step += 1
            
            # Move to device
            input_ids = input_ids.to(self.device)
            target_ids = target_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            try:
                outputs = self.model(input_ids, attention_mask=attention_mask)
                
                # Compute loss (Paper Equation 5)
                loss = self.model.compute_loss(
                    outputs['logits'], 
                    target_ids, 
                    attention_mask
                )
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                if self.config.gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.gradient_clip_norm
                    )
                
                self.optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
                
                # Log step metrics
                if self.global_step % self.config.log_every_n_steps == 0:
                    step_metrics = {'loss': loss.item()}
                    self.log_metrics(step_metrics, self.global_step, "train_step")
                    
            except Exception as e:
                self.logger.error(f"Error in training step {batch_idx}: {e}")
                continue
        
        return {'loss': epoch_loss / num_batches if num_batches > 0 else 0.0}
        
    def _validate_epoch(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validation epoch for AR model"""
        self.model.eval()
        
        val_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for input_ids, target_ids, attention_mask in val_loader:
                input_ids = input_ids.to(self.device)
                target_ids = target_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                
                try:
                    outputs = self.model(input_ids, attention_mask=attention_mask)
                    loss = self.model.compute_loss(outputs['logits'], target_ids, attention_mask)
                    
                    val_loss += loss.item()
                    num_batches += 1
                    
                except Exception as e:
                    self.logger.error(f"Error in validation step: {e}")
                    continue
        
        return {'loss': val_loss / num_batches if num_batches > 0 else 0.0}
```

**I/O Specification**:
- **Input**: User interaction sequences + trained tokenizer
- **Output**: Trained RecBase autoregressive model + checkpoints
- **Paper Mapping**: Implements Section 3.3 training with Equation 5 loss computation

## 3. Usage Examples

```python
# Stage 1: Train tokenizer
from recbase.train import TokenizerTrainingConfig, TokenizerTrainer, ItemTextDataset

tokenizer_config = TokenizerTrainingConfig(
    embedding_dim=384,
    num_levels=4,
    codebook_size=2048,
    num_epochs=20,
    batch_size=32
)

# Load data
train_dataset = ItemTextDataset("./data/processed/movielens_items.parquet")
trainer = TokenizerTrainer(tokenizer_config)

# Train tokenizer
results = trainer.train(train_dataset)
tokenizer_path = trainer.save_tokenizer("./models/tokenizer")

# Stage 2: Train autoregressive model  
from recbase.train import ARTrainingConfig, ARTrainer, SequenceDataset

ar_config = ARTrainingConfig(
    tokenizer_path="./models/tokenizer",
    num_epochs=10,
    batch_size=16,
    max_sequence_length=256
)

# Load sequence data
train_sequences = SequenceDataset(
    "./data/processed/movielens_sequences.parquet",
    "./data/processed/movielens_items.parquet",
    trainer.model  # Use trained tokenizer
)

ar_trainer = ARTrainer(ar_config)
ar_results = ar_trainer.train(train_sequences)
```

## 4. YAGNI Compliance

### What's Included (MVP):
- ✅ Two-stage training pipeline (tokenizer → AR model)
- ✅ CL-VAE training with curriculum learning (Algorithm 1)
- ✅ Autoregressive training with proper loss computation (Equation 5)
- ✅ Basic checkpointing and logging
- ✅ Sequence preprocessing and batching

### What's Excluded (Add Later):
- ❌ Distributed training and model parallelism
- ❌ Advanced optimization techniques (gradient accumulation, mixed precision)
- ❌ Learning rate scheduling and warmup
- ❌ Advanced data loading (multi-processing, efficient sampling)
- ❌ Experiment tracking (W&B, MLflow)
- ❌ Hyperparameter optimization

### Extension Points:
- Add distributed training support
- Implement advanced optimizers and schedulers
- Add experiment tracking integration
- Implement efficient data loading strategies
- Add model compression during training

This training module provides the complete two-stage training pipeline required for RecBase while maintaining strict adherence to the paper's methodology and YAGNI principles.

