# PyTorch Lightning 기반 훈련 인프라
# Paper Section: Training Infrastructure with modern ML engineering practices
# 현대적 ML 엔지니어링 관행을 적용한 훈련 인프라

import lightning as L
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, Union
from pathlib import Path
import wandb
from omegaconf import DictConfig

from recbase.tokenizer import CLVAE
from recbase.models import RecBaseModel


class TokenizerLightningModule(L.LightningModule):
    """
    PyTorch Lightning module for CL-VAE tokenizer training
    
    Paper Reference: Section 3.2 + Algorithm 1 (CL-VAE Training Process)
    CL-VAE 토크나이저 훈련을 위한 PyTorch Lightning 모듈
    """
    
    def __init__(self, config: DictConfig):
        super().__init__()
        self.save_hyperparameters(config)
        self.config = config
        
        # Initialize model
        self.model = CLVAE(
            embedding_dim=config.tokenizer.embedding_dim,
            num_levels=config.tokenizer.num_levels,
            codebook_size=config.tokenizer.codebook_size,
            commitment_weight=config.tokenizer.commitment_weight,
            entropy_weight=config.tokenizer.entropy_weight,
            text_encoder_name=config.tokenizer.text_encoder_name
        )
        
        # Training state for curriculum learning
        self.current_level = 1
        
    def forward(self, texts):
        """Forward pass"""
        return self.model(texts)
    
    def training_step(self, batch, batch_idx):
        """Training step with curriculum learning"""
        texts = batch
        
        # Forward pass
        output = self.model(texts)
        
        # Calculate total loss
        total_loss = output.losses['total']
        
        # Log metrics
        self.log('train/loss', total_loss, on_step=True, on_epoch=True)
        self.log('train/reconstruction_loss', output.losses['reconstruction'], on_step=True)
        self.log('train/commitment_loss', output.losses['commitment'], on_step=True)
        self.log('train/codebook_loss', output.losses['codebook'], on_step=True)
        self.log('train/entropy_loss', output.losses['entropy'], on_step=True)
        self.log('train/current_level', float(self.current_level), on_step=True)
        
        return total_loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step"""
        texts = batch
        output = self.model(texts)
        
        val_loss = output.losses['total']
        self.log('val/loss', val_loss, on_step=False, on_epoch=True)
        
        return val_loss
    
    def on_train_epoch_end(self):
        """Update curriculum learning at epoch end"""
        # Get average training loss for curriculum decision
        avg_loss = self.trainer.callback_metrics.get('train/loss_epoch', float('inf'))
        
        # Update curriculum
        if self.model.update_curriculum(avg_loss):
            self.current_level += 1
            self.log('curriculum/level_advanced', self.current_level)
    
    def configure_optimizers(self):
        """Configure optimizer and scheduler"""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.tokenizer.learning_rate,
            weight_decay=self.config.tokenizer.weight_decay
        )
        
        # Optional scheduler
        if hasattr(self.config.tokenizer, 'use_scheduler') and self.config.tokenizer.use_scheduler:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, 
                T_max=self.config.tokenizer.num_epochs
            )
            return [optimizer], [scheduler]
        
        return optimizer


class ARLightningModule(L.LightningModule):
    """
    PyTorch Lightning module for autoregressive model training
    
    Paper Reference: Section 3.3 (Autoregressive Modeling Training)
    자동회귀 모델 훈련을 위한 PyTorch Lightning 모듈
    """
    
    def __init__(self, config: DictConfig, tokenizer_path: str):
        super().__init__()
        self.save_hyperparameters(config)
        self.config = config
        
        # Load tokenizer
        self.tokenizer = CLVAE.load_from_checkpoint(tokenizer_path)
        self.tokenizer.freeze()
        
        # Initialize AR model
        from recbase.models.config import RecBaseConfig
        model_config = RecBaseConfig(
            vocab_size=self.tokenizer.get_vocab_size(),
            num_levels=self.tokenizer.get_num_levels(),
            hidden_size=config.ar_model.hidden_size,
            num_layers=config.ar_model.num_layers,
            num_attention_heads=config.ar_model.num_attention_heads
        )
        
        self.model = RecBaseModel(model_config)
        
    def forward(self, concept_ids, attention_mask=None):
        """Forward pass"""
        return self.model(concept_ids, attention_mask=attention_mask)
    
    def training_step(self, batch, batch_idx):
        """Training step for autoregressive modeling"""
        concept_ids, attention_mask, labels = batch
        
        # Forward pass
        outputs = self.model(concept_ids, attention_mask=attention_mask)
        
        # Calculate cross-entropy loss for each level
        total_loss = 0
        for level in range(self.model.config.num_levels):
            logits = outputs['logits'][level]  # (batch_size, seq_len, vocab_size)
            targets = labels[:, :, level]  # (batch_size, seq_len)
            
            # Flatten for cross-entropy
            logits_flat = logits.view(-1, logits.size(-1))
            targets_flat = targets.view(-1)
            
            # Mask out padding tokens
            mask = targets_flat != -100
            if mask.sum() > 0:
                level_loss = nn.functional.cross_entropy(
                    logits_flat[mask], 
                    targets_flat[mask]
                )
                total_loss += level_loss
                
                # Log per-level loss
                self.log(f'train/loss_level_{level}', level_loss, on_step=True)
        
        # Log total loss
        self.log('train/loss', total_loss, on_step=True, on_epoch=True)
        
        return total_loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step"""
        concept_ids, attention_mask, labels = batch
        outputs = self.model(concept_ids, attention_mask=attention_mask)
        
        # Calculate validation loss (same as training)
        total_loss = 0
        for level in range(self.model.config.num_levels):
            logits = outputs['logits'][level]
            targets = labels[:, :, level]
            
            logits_flat = logits.view(-1, logits.size(-1))
            targets_flat = targets.view(-1)
            
            mask = targets_flat != -100
            if mask.sum() > 0:
                level_loss = nn.functional.cross_entropy(
                    logits_flat[mask], 
                    targets_flat[mask]
                )
                total_loss += level_loss
        
        self.log('val/loss', total_loss, on_step=False, on_epoch=True)
        return total_loss
    
    def configure_optimizers(self):
        """Configure optimizer and scheduler"""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.ar_model.learning_rate,
            weight_decay=self.config.ar_model.weight_decay
        )
        
        # Optional scheduler
        if hasattr(self.config.ar_model, 'use_scheduler') and self.config.ar_model.use_scheduler:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, 
                T_max=self.config.ar_model.num_epochs
            )
            return [optimizer], [scheduler]
        
        return optimizer


class RecBaseLightningTrainer:
    """
    Unified trainer for RecBase using PyTorch Lightning
    
    PyTorch Lightning을 사용한 RecBase 통합 훈련기
    """
    
    def __init__(self, config: DictConfig):
        self.config = config
        
    def train_tokenizer(self, train_dataloader: DataLoader, val_dataloader: DataLoader, 
                       output_dir: str) -> str:
        """
        Train CL-VAE tokenizer using PyTorch Lightning
        
        Returns: Path to saved tokenizer checkpoint
        """
        # Initialize Lightning module
        model = TokenizerLightningModule(self.config)
        
        # Setup WandB logger
        wandb_logger = None
        if self.config.get('use_wandb', False):
            wandb_logger = L.pytorch.loggers.WandbLogger(
                project="recbase-tokenizer",
                name=f"tokenizer_{self.config.tokenizer.embedding_dim}d_{self.config.tokenizer.num_levels}l"
            )
        
        # Setup callbacks
        callbacks = [
            L.pytorch.callbacks.ModelCheckpoint(
                dirpath=output_dir,
                filename='tokenizer-{epoch:02d}-{val/loss:.4f}',
                monitor='val/loss',
                mode='min',
                save_top_k=3,
                save_last=True
            ),
            L.pytorch.callbacks.EarlyStopping(
                monitor='val/loss',
                patience=self.config.tokenizer.get('early_stopping_patience', 10),
                mode='min'
            ),
            L.pytorch.callbacks.LearningRateMonitor(logging_interval='step')
        ]
        
        # Initialize trainer
        trainer = L.Trainer(
            max_epochs=self.config.tokenizer.num_epochs,
            accelerator='auto',
            devices='auto',
            logger=wandb_logger,
            callbacks=callbacks,
            gradient_clip_val=self.config.tokenizer.gradient_clip_norm,
            log_every_n_steps=self.config.tokenizer.get('log_every_n_steps', 50),
            val_check_interval=self.config.tokenizer.get('val_check_interval', 1.0)
        )
        
        # Train
        trainer.fit(model, train_dataloader, val_dataloader)
        
        # Return best checkpoint path
        return trainer.checkpoint_callback.best_model_path
    
    def train_ar_model(self, train_dataloader: DataLoader, val_dataloader: DataLoader,
                      tokenizer_path: str, output_dir: str) -> str:
        """
        Train autoregressive model using PyTorch Lightning
        
        Returns: Path to saved AR model checkpoint
        """
        # Initialize Lightning module
        model = ARLightningModule(self.config, tokenizer_path)
        
        # Setup WandB logger
        wandb_logger = None
        if self.config.get('use_wandb', False):
            wandb_logger = L.pytorch.loggers.WandbLogger(
                project="recbase-ar",
                name=f"ar_{self.config.ar_model.hidden_size}d_{self.config.ar_model.num_layers}l"
            )
        
        # Setup callbacks
        callbacks = [
            L.pytorch.callbacks.ModelCheckpoint(
                dirpath=output_dir,
                filename='ar-model-{epoch:02d}-{val/loss:.4f}',
                monitor='val/loss',
                mode='min',
                save_top_k=3,
                save_last=True
            ),
            L.pytorch.callbacks.EarlyStopping(
                monitor='val/loss',
                patience=self.config.ar_model.get('early_stopping_patience', 10),
                mode='min'
            ),
            L.pytorch.callbacks.LearningRateMonitor(logging_interval='step')
        ]
        
        # Initialize trainer
        trainer = L.Trainer(
            max_epochs=self.config.ar_model.num_epochs,
            accelerator='auto',
            devices='auto',
            logger=wandb_logger,
            callbacks=callbacks,
            gradient_clip_val=self.config.ar_model.gradient_clip_norm,
            log_every_n_steps=self.config.ar_model.get('log_every_n_steps', 50),
            val_check_interval=self.config.ar_model.get('val_check_interval', 1.0)
        )
        
        # Train
        trainer.fit(model, train_dataloader, val_dataloader)
        
        # Return best checkpoint path
        return trainer.checkpoint_callback.best_model_path
