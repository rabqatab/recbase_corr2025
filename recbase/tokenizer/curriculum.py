from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class CurriculumState:
    current_level: int
    max_level: int
    loss_history: List[float]
    convergence_threshold: float
    patience: int
    patience_counter: int


class CurriculumScheduler:
    """Simple loss-convergence based curriculum scheduler."""

    def __init__(
        self,
        max_levels: int = 4,
        convergence_threshold: float = 0.01,
        patience: int = 5,
        min_epochs_per_level: int = 10,
    ) -> None:
        self.state = CurriculumState(
            current_level=1,
            max_level=max_levels,
            loss_history=[],
            convergence_threshold=convergence_threshold,
            patience=patience,
            patience_counter=0,
        )
        self.min_epochs_per_level = min_epochs_per_level
        self.epoch_counter = 0

    def should_advance_level(self, current_loss: float) -> bool:
        self.state.loss_history.append(float(current_loss))
        self.epoch_counter += 1
        if self.epoch_counter < self.min_epochs_per_level:
            return False
        if self.state.current_level >= self.state.max_level:
            return False
        if len(self.state.loss_history) < self.state.patience:
            return False
        recent = self.state.loss_history[-self.state.patience :]
        mean = sum(recent) / len(recent)
        var = sum((x - mean) ** 2 for x in recent) / len(recent)
        std = var ** 0.5
        return std < self.state.convergence_threshold

    def advance_level(self) -> int:
        if self.state.current_level < self.state.max_level:
            self.state.current_level += 1
            self.state.loss_history = []
            self.epoch_counter = 0
        return self.state.current_level

    def get_active_levels(self) -> int:
        return self.state.current_level

    def get_state(self) -> Dict[str, Any]:
        return {
            "current_level": self.state.current_level,
            "max_level": self.state.max_level,
            "epoch_counter": self.epoch_counter,
            "loss_history": self.state.loss_history[-10:],
        }

    def load_state(self, state_dict: Dict[str, Any]) -> None:
        self.state.current_level = int(state_dict["current_level"])
        self.epoch_counter = int(state_dict["epoch_counter"]) 
        self.state.loss_history = list(state_dict.get("loss_history", []))

