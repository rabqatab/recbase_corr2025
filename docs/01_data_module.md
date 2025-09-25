# Data Module Implementation Guide

**Paper Section**: Section 2 (Data Collection), Section 3.2 (Unified Feature Representation Space)  
**YAGNI Focus**: Minimal viable data pipeline with 2-3 datasets initially

## 1. Module Overview

```
recbase/data/
├── __init__.py
├── fetch.py          # Paper Section: Data Collection Overview
├── preprocess.py     # Paper Section 3.2: Formatted Text Description  
├── schema.py         # Unified data schema definition
├── loaders.py        # Dataset-specific adapters
└── cache.py          # Caching and persistence utilities
```

## 2. Core Components

### 2.1 Data Schema (`schema.py`)

**Paper Section**: Section 3.2 (Unified Feature Representation Space)  
**YAGNI**: Start with minimal required fields, extend as needed

```python
# Paper Section: 3.2 Unified Feature Representation Space
from dataclasses import dataclass
from typing import Optional, List, Dict
import pandas as pd

@dataclass
class InteractionRecord:
    """
    Unified interaction schema across all domains
    
    Input: Raw domain-specific interaction data
    Output: Standardized interaction record
    
    YAGNI: Minimal fields for MVP, add domain-specific fields later
    """
    user_id: str
    item_id: str  
    timestamp: int          # Unix timestamp
    label: int = 1          # 1 for positive, 0 for negative (sampled later)
    
    # Optional context (add only when needed for evaluation)
    domain: Optional[str] = None
    rating: Optional[float] = None
    context: Optional[Dict] = None

@dataclass  
class ItemRecord:
    """
    Unified item metadata schema
    
    Input: Raw item descriptions from various domains
    Output: Formatted text description for tokenizer
    
    Paper Reference: "uniformly extract textual representations of items"
    """
    item_id: str
    title: str
    description: str = ""
    categories: List[str] = None
    
    # Formatted text output (Paper Section 3.2)
    formatted_text: Optional[str] = None
    
    def format_text(self) -> str:
        """
        Paper Section 3.2: Formatted Text Description
        Format: [CAT1] [CAT2] [CAT3] [CAT4] [SEP] title [SEP] description
        
        Input: Raw item fields
        Output: Standardized text representation
        """
        if self.formatted_text:
            return self.formatted_text
            
        # YAGNI: Simple formatting, no complex NLP initially
        cats = " ".join([f"[{cat.upper()}]" for cat in (self.categories or [])])
        parts = [cats, self.title, self.description]
        parts = [p.strip() for p in parts if p.strip()]
        
        self.formatted_text = " [SEP] ".join(parts)
        return self.formatted_text

class UnifiedSchema:
    """
    YAGNI: Simple schema validation, no complex ORM initially
    """
    REQUIRED_INTERACTION_FIELDS = ['user_id', 'item_id', 'timestamp']
    REQUIRED_ITEM_FIELDS = ['item_id', 'title']
    
    @staticmethod
    def validate_interactions(df: pd.DataFrame) -> bool:
        return all(col in df.columns for col in UnifiedSchema.REQUIRED_INTERACTION_FIELDS)
    
    @staticmethod  
    def validate_items(df: pd.DataFrame) -> bool:
        return all(col in df.columns for col in UnifiedSchema.REQUIRED_ITEM_FIELDS)
```

**I/O Specification**:
- **Input**: Domain-specific raw data (CSV, JSON, etc.)
- **Output**: Standardized `InteractionRecord` and `ItemRecord` objects
- **Format**: Pandas DataFrame → List[Record] → Parquet files

### 2.2 Data Fetching (`fetch.py`)

**Paper Section**: Data Collection Overview  
**YAGNI**: Support 2-3 public datasets initially, add more as needed

```python
# Paper Section: Data Collection Overview, Experimental Setup
from pathlib import Path
from typing import Dict, Any
import requests
import zipfile
from rich.console import Console

console = Console()

class DatasetFetcher:
    """
    Fetch and cache public datasets for RecBase training/evaluation
    
    Paper Reference: "15 different domains (4.5M items and 35M interactions)"
    YAGNI: Start with 2-3 accessible datasets, expand incrementally
    """
    
    # YAGNI: Hard-coded dataset configs, move to YAML when more datasets added
    SUPPORTED_DATASETS = {
        'movielens-1m': {
            'url': 'https://files.grouplens.org/datasets/movielens/ml-1m.zip',
            'files': ['ratings.dat', 'movies.dat', 'users.dat'],
            'domain': 'movies',
            'description': 'MovieLens 1M movie ratings'
        },
        'amazon-books': {
            'url': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/ratings_Books.csv',
            'files': ['ratings_Books.csv'],  
            'domain': 'books',
            'description': 'Amazon book ratings'
        },
        # Add more datasets incrementally based on evaluation needs
    }
    
    def __init__(self, cache_dir: str = "./data/raw"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
    def fetch_dataset(self, name: str) -> Path:
        """
        Fetch dataset and return path to cached files
        
        Input: Dataset name (str)
        Output: Path to cached dataset directory
        
        YAGNI: Simple download and extract, no complex versioning initially
        """
        if name not in self.SUPPORTED_DATASETS:
            raise ValueError(f"Dataset {name} not supported. Available: {list(self.SUPPORTED_DATASETS.keys())}")
            
        config = self.SUPPORTED_DATASETS[name]
        dataset_dir = self.cache_dir / name
        
        # Check if already cached
        if dataset_dir.exists() and all((dataset_dir / f).exists() for f in config['files']):
            console.print(f"[green]Dataset {name} already cached at {dataset_dir}")
            return dataset_dir
            
        # Download and extract
        console.print(f"[yellow]Downloading {name} from {config['url']}")
        self._download_and_extract(config['url'], dataset_dir)
        
        # Verify files
        missing_files = [f for f in config['files'] if not (dataset_dir / f).exists()]
        if missing_files:
            raise FileNotFoundError(f"Missing files after download: {missing_files}")
            
        console.print(f"[green]Successfully fetched {name} to {dataset_dir}")
        return dataset_dir
        
    def _download_and_extract(self, url: str, target_dir: Path):
        """
        YAGNI: Basic download and extract, no resume/retry logic initially
        """
        target_dir.mkdir(parents=True, exist_ok=True)
        
        # Download
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        if url.endswith('.zip'):
            zip_path = target_dir / 'temp.zip'
            with open(zip_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    
            # Extract
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(target_dir)
            zip_path.unlink()  # Clean up
        else:
            # Direct file download
            filename = url.split('/')[-1]
            with open(target_dir / filename, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
    
    def list_available_datasets(self) -> Dict[str, Any]:
        """Return information about supported datasets"""
        return self.SUPPORTED_DATASETS
```

**I/O Specification**:
- **Input**: Dataset name (string)
- **Output**: Path to cached raw dataset files
- **Side Effects**: Downloads and caches data to `./data/raw/`

### 2.3 Data Preprocessing (`preprocess.py`)

**Paper Section**: Section 3.2 (Unified Feature Representation Space)  
**YAGNI**: Focus on text formatting and sequence construction

```python
# Paper Section: 3.2 Unified Feature Representation Space (Formatted Text)
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict
from .schema import InteractionRecord, ItemRecord, UnifiedSchema
import polars as pl

class DataPreprocessor:
    """
    Convert raw datasets to unified format for RecBase training
    
    Paper Reference: "standardize item descriptions into a unified format"
    YAGNI: Basic preprocessing, add advanced NLP only when needed
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or {
            'max_sequence_length': 50,    # User interaction history limit
            'min_interactions': 5,        # Filter users with too few interactions
            'text_max_length': 512,       # Item text truncation
        }
        
    def preprocess_dataset(self, raw_dir: Path, dataset_name: str, output_dir: Path) -> Dict[str, Path]:
        """
        Main preprocessing pipeline
        
        Input: Raw dataset directory, dataset name, output directory
        Output: Dictionary of preprocessed file paths
        
        Paper Section 3.2: Unified format conversion
        """
        console.print(f"[blue]Preprocessing {dataset_name} from {raw_dir}")
        
        # Load raw data with dataset-specific adapter
        interactions_df, items_df = self._load_raw_data(raw_dir, dataset_name)
        
        # Convert to unified schema
        interactions = self._convert_interactions(interactions_df, dataset_name)
        items = self._convert_items(items_df, dataset_name)
        
        # Format item texts (Paper Section 3.2)
        items = self._format_item_texts(items)
        
        # Build user sequences
        sequences = self._build_user_sequences(interactions)
        
        # Save preprocessed data
        output_paths = self._save_preprocessed_data(
            interactions, items, sequences, output_dir, dataset_name
        )
        
        console.print(f"[green]Preprocessing complete. Files saved to {output_dir}")
        return output_paths
        
    def _load_raw_data(self, raw_dir: Path, dataset_name: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Dataset-specific loading logic
        
        YAGNI: Hard-coded loaders for initial datasets, refactor when more added
        """
        if dataset_name == 'movielens-1m':
            return self._load_movielens(raw_dir)
        elif dataset_name == 'amazon-books':
            return self._load_amazon_books(raw_dir)
        else:
            raise NotImplementedError(f"Loader for {dataset_name} not implemented")
            
    def _load_movielens(self, raw_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """MovieLens 1M specific loader"""
        # ratings.dat: UserID::MovieID::Rating::Timestamp
        ratings_df = pd.read_csv(
            raw_dir / 'ratings.dat', 
            sep='::',
            names=['user_id', 'item_id', 'rating', 'timestamp'],
            engine='python'
        )
        
        # movies.dat: MovieID::Title::Genres  
        movies_df = pd.read_csv(
            raw_dir / 'movies.dat',
            sep='::',
            names=['item_id', 'title', 'genres'],
            engine='python',
            encoding='latin1'  # Handle special characters
        )
        
        return ratings_df, movies_df
        
    def _load_amazon_books(self, raw_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Amazon Books specific loader"""
        # ratings_Books.csv: user_id,item_id,rating,timestamp
        ratings_df = pd.read_csv(raw_dir / 'ratings_Books.csv', names=['user_id', 'item_id', 'rating', 'timestamp'])
        
        # YAGNI: Create minimal item metadata from ratings
        # TODO: Add proper item metadata when available
        items_df = pd.DataFrame({
            'item_id': ratings_df['item_id'].unique(),
            'title': [f"Book_{item_id}" for item_id in ratings_df['item_id'].unique()],
            'genres': ['Books'] * len(ratings_df['item_id'].unique())
        })
        
        return ratings_df, items_df
        
    def _convert_interactions(self, df: pd.DataFrame, dataset_name: str) -> List[InteractionRecord]:
        """
        Convert to unified interaction format
        
        Input: Raw interactions DataFrame
        Output: List of InteractionRecord objects
        """
        interactions = []
        for _, row in df.iterrows():
            # YAGNI: Simple conversion, add complex logic only when needed
            record = InteractionRecord(
                user_id=str(row['user_id']),
                item_id=str(row['item_id']),
                timestamp=int(row['timestamp']),
                label=1,  # All observed interactions are positive
                domain=dataset_name.split('-')[0]  # Extract domain from dataset name
            )
            interactions.append(record)
            
        return interactions
        
    def _convert_items(self, df: pd.DataFrame, dataset_name: str) -> List[ItemRecord]:
        """
        Convert to unified item format
        
        Input: Raw items DataFrame  
        Output: List of ItemRecord objects
        """
        items = []
        for _, row in df.iterrows():
            # Parse categories/genres
            categories = []
            if 'genres' in row and pd.notna(row['genres']):
                categories = str(row['genres']).split('|')[:4]  # Max 4 categories
                
            record = ItemRecord(
                item_id=str(row['item_id']),
                title=str(row.get('title', f"Item_{row['item_id']}")),
                description=str(row.get('description', '')),
                categories=categories
            )
            items.append(record)
            
        return items
        
    def _format_item_texts(self, items: List[ItemRecord]) -> List[ItemRecord]:
        """
        Paper Section 3.2: Format item texts for tokenizer
        Format: [CAT1] [CAT2] [CAT3] [CAT4] [SEP] title [SEP] description
        
        Input: List of ItemRecord objects
        Output: Same list with formatted_text field populated
        """
        for item in items:
            item.format_text()  # Populates formatted_text field
            
            # YAGNI: Simple truncation, add smart truncation later if needed
            if len(item.formatted_text) > self.config['text_max_length']:
                item.formatted_text = item.formatted_text[:self.config['text_max_length']]
                
        return items
        
    def _build_user_sequences(self, interactions: List[InteractionRecord]) -> Dict[str, List[str]]:
        """
        Build chronological user interaction sequences
        
        Input: List of InteractionRecord objects
        Output: Dict mapping user_id to ordered list of item_ids
        
        Paper Reference: "user's interaction history into a sequence of concept IDs"
        """
        # Group by user and sort by timestamp
        user_sequences = {}
        
        # Convert to DataFrame for easier grouping
        df = pd.DataFrame([{
            'user_id': r.user_id,
            'item_id': r.item_id, 
            'timestamp': r.timestamp
        } for r in interactions])
        
        for user_id, group in df.groupby('user_id'):
            # Sort by timestamp and extract item sequence
            sorted_group = group.sort_values('timestamp')
            sequence = sorted_group['item_id'].tolist()
            
            # Apply sequence length limits
            if len(sequence) >= self.config['min_interactions']:
                # Truncate if too long
                if len(sequence) > self.config['max_sequence_length']:
                    sequence = sequence[-self.config['max_sequence_length']:]
                user_sequences[user_id] = sequence
                
        return user_sequences
        
    def _save_preprocessed_data(self, interactions, items, sequences, output_dir: Path, dataset_name: str) -> Dict[str, Path]:
        """
        Save preprocessed data in efficient format
        
        YAGNI: Use Parquet for efficiency, add other formats only if needed
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert to DataFrames for efficient storage
        interactions_df = pd.DataFrame([{
            'user_id': r.user_id,
            'item_id': r.item_id,
            'timestamp': r.timestamp,
            'label': r.label,
            'domain': r.domain
        } for r in interactions])
        
        items_df = pd.DataFrame([{
            'item_id': r.item_id,
            'title': r.title,
            'description': r.description,
            'categories': '|'.join(r.categories or []),
            'formatted_text': r.formatted_text
        } for r in items])
        
        sequences_df = pd.DataFrame([
            {'user_id': user_id, 'sequence': '|'.join(seq)}
            for user_id, seq in sequences.items()
        ])
        
        # Save as Parquet files
        paths = {}
        paths['interactions'] = output_dir / f"{dataset_name}_interactions.parquet"
        paths['items'] = output_dir / f"{dataset_name}_items.parquet"  
        paths['sequences'] = output_dir / f"{dataset_name}_sequences.parquet"
        
        interactions_df.to_parquet(paths['interactions'])
        items_df.to_parquet(paths['items'])
        sequences_df.to_parquet(paths['sequences'])
        
        # Save metadata
        metadata = {
            'dataset_name': dataset_name,
            'num_users': len(sequences),
            'num_items': len(items),
            'num_interactions': len(interactions),
            'config': self.config
        }
        
        metadata_path = output_dir / f"{dataset_name}_metadata.json"
        import json
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        paths['metadata'] = metadata_path
        
        return paths
```

**I/O Specification**:
- **Input**: Raw dataset directory (Path), dataset name (str), output directory (Path)
- **Output**: Dictionary of preprocessed file paths (interactions, items, sequences, metadata)
- **Format**: Parquet files for efficient loading, JSON for metadata

## 3. Usage Examples

```python
# Fetch and preprocess a dataset
from recbase.data import DatasetFetcher, DataPreprocessor

# Step 1: Fetch raw data
fetcher = DatasetFetcher(cache_dir="./data/raw")
raw_path = fetcher.fetch_dataset("movielens-1m")

# Step 2: Preprocess to unified format  
preprocessor = DataPreprocessor()
output_paths = preprocessor.preprocess_dataset(
    raw_dir=raw_path,
    dataset_name="movielens-1m", 
    output_dir=Path("./data/processed")
)

print(f"Preprocessed files: {output_paths}")
```

## 4. YAGNI Compliance

### What's Included (MVP):
- ✅ Basic dataset fetching and caching
- ✅ Unified schema conversion
- ✅ Text formatting per paper specification
- ✅ User sequence construction
- ✅ Parquet-based efficient storage

### What's Excluded (Add Later):
- ❌ Advanced NLP preprocessing (tokenization, stemming, etc.)
- ❌ Distributed data processing
- ❌ Complex data validation and cleaning
- ❌ Multiple storage backends (S3, GCS, etc.)
- ❌ Data versioning and lineage tracking
- ❌ Real-time streaming data ingestion

### Extension Points:
- Add new dataset adapters in `_load_raw_data()`
- Extend schema fields as evaluation requirements grow
- Add advanced text processing in `_format_item_texts()`
- Implement data quality checks when needed

This module provides the foundation for RecBase data processing while maintaining YAGNI principles and direct alignment with the paper's methodology.

