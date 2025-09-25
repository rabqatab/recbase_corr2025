from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List, Dict, Any


@dataclass
class InteractionRecord:
    """Unified interaction record across domains.

    Minimal fields for MVP; extend as needed.
    """

    user_id: str
    item_id: str
    timestamp: int
    label: int = 1
    domain: Optional[str] = None
    rating: Optional[float] = None
    context: Optional[Dict[str, Any]] = None


@dataclass
class ItemRecord:
    """Unified item metadata record.

    Includes formatted_text used by the tokenizer.
    """

    item_id: str
    title: str
    description: str = ""
    categories: Optional[List[str]] = None
    formatted_text: Optional[str] = None

    def format_text(self) -> str:
        """Format item to unified text: [CAT]* [SEP] title [SEP] description"""
        if self.formatted_text:
            return self.formatted_text

        cats = " ".join(f"[{c.upper()}]" for c in (self.categories or []))
        parts = [p.strip() for p in [cats, self.title, self.description] if p and p.strip()]
        self.formatted_text = " [SEP] ".join(parts)
        return self.formatted_text


class UnifiedSchema:
    """Lightweight schema validation helpers.

    Works with pandas DataFrames when available; otherwise validates dict-like.
    """

    REQUIRED_INTERACTION_FIELDS = ["user_id", "item_id", "timestamp"]
    REQUIRED_ITEM_FIELDS = ["item_id", "title"]

    @staticmethod
    def _has_columns(obj: Any, required: List[str]) -> bool:
        try:
            # Pandas DataFrame
            cols = set(obj.columns)  # type: ignore[attr-defined]
            return all(c in cols for c in required)
        except Exception:
            # Fallback for list[dict] or dict
            if isinstance(obj, dict):
                return all(c in obj for c in required)
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                return all(c in obj[0] for c in required)
            return False

    @classmethod
    def validate_interactions(cls, obj: Any) -> bool:
        return cls._has_columns(obj, cls.REQUIRED_INTERACTION_FIELDS)

    @classmethod
    def validate_items(cls, obj: Any) -> bool:
        return cls._has_columns(obj, cls.REQUIRED_ITEM_FIELDS)

