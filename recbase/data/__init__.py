"""Data module: fetching, preprocessing, and unified schema."""

from recbase.data.schema import InteractionRecord, ItemRecord, UnifiedSchema
from recbase.data.fetch import DatasetFetcher
from recbase.data.preprocess import DataPreprocessor

# Modern data management with HF Datasets
from recbase.data.hf_datasets import (
    HFDatasetManager,
    HFDatasetIntegration
)

__all__ = [
    "InteractionRecord",
    "ItemRecord",
    "UnifiedSchema",
    "DatasetFetcher",
    "DataPreprocessor",
    # HF Datasets components
    "HFDatasetManager",
    "HFDatasetIntegration"
]

