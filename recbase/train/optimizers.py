# Optimizer configurations for RecBase training
# 최적화기 설정: RecBase 훈련을 위한 다양한 최적화기 구성

import torch
import torch.nn as nn
from typing import Dict, Any, Optional

def get_optimizer(model: nn.Module, optimizer_name: str = "adamw", 
                 learning_rate: float = 1e-4, weight_decay: float = 0.01,
                 **kwargs) -> torch.optim.Optimizer:
    """
    Get optimizer for model training
    
    Input: 
        - model: PyTorch model to optimize
        - optimizer_name: Name of optimizer ("adamw", "adam", "sgd")
        - learning_rate: Learning rate
        - weight_decay: Weight decay coefficient
    Output: Configured optimizer
    
    Paper Reference: Standard optimization for neural language models
    YAGNI: Basic optimizers only, add advanced ones later if needed
    """
    
    if optimizer_name.lower() == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            **kwargs
        )
    elif optimizer_name.lower() == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            **kwargs
        )
    elif optimizer_name.lower() == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=kwargs.get('momentum', 0.9),
            **{k: v for k, v in kwargs.items() if k != 'momentum'}
        )
    else:
        raise NotImplementedError(f"Optimizer {optimizer_name} not implemented")

def get_optimizer_config(optimizer_name: str) -> Dict[str, Any]:
    """
    Get default configuration for optimizer
    
    Input: optimizer_name (str)
    Output: Default configuration dict
    
    YAGNI: Basic configurations, add advanced tuning later
    """
    configs = {
        "adamw": {
            "learning_rate": 1e-4,
            "weight_decay": 0.01,
            "betas": (0.9, 0.999),
            "eps": 1e-8
        },
        "adam": {
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "betas": (0.9, 0.999),
            "eps": 1e-8
        },
        "sgd": {
            "learning_rate": 1e-2,
            "weight_decay": 1e-4,
            "momentum": 0.9
        }
    }
    
    return configs.get(optimizer_name.lower(), configs["adamw"])

