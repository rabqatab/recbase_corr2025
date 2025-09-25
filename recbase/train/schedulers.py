# Learning rate scheduling for RecBase training
# 학습률 스케줄링: RecBase 훈련을 위한 학습률 조정 전략

import torch
from torch.optim import Optimizer
from typing import Dict, Any, Optional
import math

def get_scheduler(optimizer: Optimizer, scheduler_name: str = "cosine",
                 num_epochs: int = 10, warmup_steps: int = 1000,
                 **kwargs) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """
    Get learning rate scheduler
    
    Input:
        - optimizer: PyTorch optimizer
        - scheduler_name: Name of scheduler ("cosine", "linear", "constant")
        - num_epochs: Total number of training epochs
        - warmup_steps: Number of warmup steps
    Output: Configured scheduler or None
    
    Paper Reference: Standard LR scheduling for transformer training
    YAGNI: Basic schedulers only, add advanced ones later if needed
    """
    
    if scheduler_name.lower() == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=kwargs.get('min_lr', 1e-6)
        )
    elif scheduler_name.lower() == "linear":
        return torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=kwargs.get('start_factor', 1.0),
            end_factor=kwargs.get('end_factor', 0.1),
            total_iters=num_epochs
        )
    elif scheduler_name.lower() == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=kwargs.get('step_size', num_epochs // 3),
            gamma=kwargs.get('gamma', 0.1)
        )
    elif scheduler_name.lower() == "constant":
        return None  # No scheduling
    else:
        raise NotImplementedError(f"Scheduler {scheduler_name} not implemented")

def get_warmup_scheduler(optimizer: Optimizer, warmup_steps: int, 
                        total_steps: int) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Get warmup scheduler with cosine annealing
    
    Input:
        - optimizer: PyTorch optimizer 
        - warmup_steps: Number of warmup steps
        - total_steps: Total training steps
    Output: Warmup scheduler
    
    Paper Reference: Transformer training with warmup
    YAGNI: Simple linear warmup + cosine annealing
    """
    
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, warmup_steps))
        else:
            # Cosine annealing
            progress = (current_step - warmup_steps) / (total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def get_scheduler_config(scheduler_name: str) -> Dict[str, Any]:
    """
    Get default configuration for scheduler
    
    Input: scheduler_name (str)
    Output: Default configuration dict
    
    YAGNI: Basic configurations, add advanced tuning later
    """
    configs = {
        "cosine": {
            "min_lr": 1e-6
        },
        "linear": {
            "start_factor": 1.0,
            "end_factor": 0.1
        },
        "step": {
            "step_size": 10,
            "gamma": 0.1
        },
        "constant": {}
    }
    
    return configs.get(scheduler_name.lower(), configs["cosine"])

