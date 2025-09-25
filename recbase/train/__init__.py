# Training Module for RecBase
# Paper Section: 3.2 (CL-VAE Training) + 3.3 (AR Training)
# 훈련 모듈: PyTorch Lightning 기반 현대적 훈련 인프라

from recbase.train.optimizers import get_optimizer
from recbase.train.schedulers import get_scheduler

# Modern Lightning-based training infrastructure
from recbase.train.lightning_trainer import (
    RecBaseLightningTrainer,
    TokenizerLightningModule,
    ARLightningModule
)

__all__ = [
    'get_optimizer',
    'get_scheduler',
    # Lightning components
    'RecBaseLightningTrainer',
    'TokenizerLightningModule',
    'ARLightningModule'
]

