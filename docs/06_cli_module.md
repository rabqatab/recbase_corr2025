# CLI Module Implementation Guide

**Paper Section**: Implementation Pipeline (not explicitly covered but necessary)  
**YAGNI Focus**: Simple command-line interface for end-to-end RecBase pipeline

## 1. Module Overview

```
recbase/cli/
├── __init__.py
├── main.py              # Main CLI entry point
├── fetch.py             # Data fetching commands
├── preprocess.py        # Data preprocessing commands  
├── train.py             # Training commands (tokenizer + AR)
├── evaluate.py          # Evaluation commands
└── utils.py             # CLI utilities and helpers
```

## 2. Core Components

### 2.1 Main CLI Entry Point (`main.py`)

**Paper Section**: Complete pipeline orchestration  
**YAGNI**: Simple click-based CLI with essential commands only

```python
# Paper Section: Complete RecBase pipeline implementation
import click
from pathlib import Path
import sys
import os

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from .fetch import fetch_command
from .preprocess import preprocess_command
from .train import train_tokenizer_command, train_ar_command
from .evaluate import evaluate_command
from .utils import setup_logging, validate_environment

@click.group()
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.option('--config-dir', default='./configs', help='Configuration directory')
@click.pass_context
def cli(ctx, verbose, config_dir):
    """
    RecBase: Generative Foundation Model for Zero-Shot Recommendation
    
    Paper Reference: Complete implementation pipeline
    YAGNI: Essential commands only, add advanced features incrementally
    """
    # Setup context
    ctx.ensure_object(dict)
    ctx.obj['verbose'] = verbose
    ctx.obj['config_dir'] = Path(config_dir)
    
    # Setup logging
    setup_logging(verbose)
    
    # Validate environment
    validate_environment()
    
    if verbose:
        click.echo("RecBase CLI initialized with verbose logging")

# Register subcommands
cli.add_command(fetch_command, name='fetch')
cli.add_command(preprocess_command, name='preprocess')
cli.add_command(train_tokenizer_command, name='train-tokenizer')
cli.add_command(train_ar_command, name='train-ar')
cli.add_command(evaluate_command, name='evaluate')

@cli.command()
@click.option('--dataset', required=True, help='Dataset name (e.g., movielens-1m)')
@click.option('--output-dir', default='./outputs', help='Output directory')
@click.option('--config', default='configs/default.yaml', help='Configuration file')
@click.pass_context
def pipeline(ctx, dataset, output_dir, config):
    """
    Run complete RecBase pipeline: fetch → preprocess → train → evaluate
    
    Paper Reference: End-to-end training and evaluation
    YAGNI: Simple sequential execution, add parallel execution later
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    click.echo(f"Starting RecBase pipeline for dataset: {dataset}")
    click.echo(f"Output directory: {output_dir}")
    click.echo(f"Configuration: {config}")
    
    try:
        # Step 1: Fetch data
        click.echo("\n" + "="*50)
        click.echo("STEP 1: Fetching dataset")
        click.echo("="*50)
        ctx.invoke(fetch_command, dataset=dataset, output_dir=str(output_dir / "raw"))
        
        # Step 2: Preprocess data
        click.echo("\n" + "="*50)
        click.echo("STEP 2: Preprocessing data")
        click.echo("="*50)
        ctx.invoke(preprocess_command, 
                  dataset=dataset, 
                  input_dir=str(output_dir / "raw" / dataset),
                  output_dir=str(output_dir / "processed"),
                  config=config)
        
        # Step 3: Train tokenizer
        click.echo("\n" + "="*50)
        click.echo("STEP 3: Training tokenizer")
        click.echo("="*50)
        ctx.invoke(train_tokenizer_command,
                  data_dir=str(output_dir / "processed"),
                  output_dir=str(output_dir / "models" / "tokenizer"),
                  config=config)
        
        # Step 4: Train AR model
        click.echo("\n" + "="*50)
        click.echo("STEP 4: Training autoregressive model")
        click.echo("="*50)
        ctx.invoke(train_ar_command,
                  data_dir=str(output_dir / "processed"),
                  tokenizer_dir=str(output_dir / "models" / "tokenizer"),
                  output_dir=str(output_dir / "models" / "ar_model"),
                  config=config)
        
        # Step 5: Evaluate
        click.echo("\n" + "="*50)
        click.echo("STEP 5: Zero-shot evaluation")
        click.echo("="*50)
        ctx.invoke(evaluate_command,
                  model_dir=str(output_dir / "models" / "ar_model"),
                  tokenizer_dir=str(output_dir / "models" / "tokenizer"),
                  test_data=str(output_dir / "processed"),
                  output_dir=str(output_dir / "results"),
                  config=config)
        
        click.echo(f"\n🎉 RecBase pipeline completed successfully!")
        click.echo(f"Results saved to: {output_dir}")
        
    except Exception as e:
        click.echo(f"❌ Pipeline failed: {e}", err=True)
        sys.exit(1)

if __name__ == '__main__':
    cli()
```

**I/O Specification**:
- **Input**: Command-line arguments, configuration files
- **Output**: Orchestrated execution of entire RecBase pipeline
- **Paper Mapping**: Implements complete workflow from data to evaluation

### 2.2 Data Fetching Commands (`fetch.py`)

**Paper Section**: Data Collection Overview  
**YAGNI**: Basic dataset fetching with progress reporting

```python
# Paper Section: Data Collection Overview
import click
from pathlib import Path
from typing import Optional
import sys

# Import RecBase modules
from recbase.data import DatasetFetcher

@click.command()
@click.option('--dataset', required=True, 
              help='Dataset name (movielens-1m, amazon-books, etc.)')
@click.option('--output-dir', default='./data/raw',
              help='Output directory for raw data')
@click.option('--force', is_flag=True,
              help='Force re-download even if data exists')
@click.pass_context
def fetch_command(ctx, dataset: str, output_dir: str, force: bool):
    """
    Fetch raw datasets for RecBase training
    
    Paper Reference: "15 different domains (4.5M items and 35M interactions)"
    YAGNI: Support basic public datasets, add more incrementally
    
    Examples:
        uv run recbase fetch --dataset movielens-1m
        uv run recbase fetch --dataset amazon-books --output-dir ./custom/path
    """
    verbose = ctx.obj.get('verbose', False)
    
    if verbose:
        click.echo(f"Fetching dataset: {dataset}")
        click.echo(f"Output directory: {output_dir}")
    
    try:
        # Initialize fetcher
        fetcher = DatasetFetcher(cache_dir=output_dir)
        
        # List available datasets if requested
        if dataset == 'list':
            available = fetcher.list_available_datasets()
            click.echo("Available datasets:")
            for name, info in available.items():
                click.echo(f"  {name}: {info['description']}")
            return
        
        # Check if dataset already exists
        output_path = Path(output_dir) / dataset
        if output_path.exists() and not force:
            click.echo(f"Dataset {dataset} already exists at {output_path}")
            click.echo("Use --force to re-download")
            return
        
        # Fetch dataset
        click.echo(f"Fetching {dataset}...")
        with click.progressbar(length=100, label='Downloading') as bar:
            # YAGNI: Simple progress reporting, add detailed progress later
            dataset_path = fetcher.fetch_dataset(dataset)
            bar.update(100)
        
        click.echo(f"✅ Dataset {dataset} successfully fetched to {dataset_path}")
        
        # Show basic statistics
        if verbose:
            _show_dataset_info(dataset_path)
            
    except Exception as e:
        click.echo(f"❌ Failed to fetch dataset {dataset}: {e}", err=True)
        sys.exit(1)

def _show_dataset_info(dataset_path: Path):
    """Show basic information about fetched dataset"""
    try:
        files = list(dataset_path.glob('*'))
        click.echo(f"\nDataset contains {len(files)} files:")
        for file in files[:5]:  # Show first 5 files
            size = file.stat().st_size / (1024 * 1024)  # MB
            click.echo(f"  {file.name}: {size:.1f} MB")
        if len(files) > 5:
            click.echo(f"  ... and {len(files) - 5} more files")
    except Exception:
        pass  # Ignore errors in info display
```

**I/O Specification**:
- **Input**: Dataset name, output directory, optional force flag
- **Output**: Downloaded raw dataset files with progress reporting
- **Paper Mapping**: Supports data collection for 15-domain training

### 2.3 Preprocessing Commands (`preprocess.py`)

**Paper Section**: Section 3.2 (Unified Feature Representation)  
**YAGNI**: Basic preprocessing with configuration support

```python
# Paper Section: 3.2 Unified Feature Representation Space
import click
from pathlib import Path
import yaml
import sys
from typing import Dict, Any

from recbase.data import DataPreprocessor

@click.command()
@click.option('--dataset', required=True, help='Dataset name')
@click.option('--input-dir', required=True, help='Input directory with raw data')
@click.option('--output-dir', default='./data/processed', help='Output directory')
@click.option('--config', default='configs/preprocess.yaml', help='Preprocessing config')
@click.option('--split-ratio', default='0.8,0.1,0.1', help='Train/val/test split ratios')
@click.pass_context
def preprocess_command(ctx, dataset: str, input_dir: str, output_dir: str, 
                      config: str, split_ratio: str):
    """
    Preprocess raw data to unified RecBase format
    
    Paper Reference: Section 3.2 "standardize item descriptions into a unified format"
    
    Examples:
        uv run recbase preprocess --dataset movielens-1m --input-dir ./data/raw/movielens-1m
        uv run recbase preprocess --dataset amazon-books --config configs/custom.yaml
    """
    verbose = ctx.obj.get('verbose', False)
    
    if verbose:
        click.echo(f"Preprocessing dataset: {dataset}")
        click.echo(f"Input directory: {input_dir}")
        click.echo(f"Output directory: {output_dir}")
    
    try:
        # Load configuration
        preprocess_config = _load_preprocess_config(config, verbose)
        
        # Parse split ratios
        split_ratios = [float(x) for x in split_ratio.split(',')]
        if len(split_ratios) != 3 or abs(sum(split_ratios) - 1.0) > 0.01:
            raise ValueError("Split ratios must sum to 1.0 (e.g., 0.8,0.1,0.1)")
        
        # Initialize preprocessor
        preprocessor = DataPreprocessor(preprocess_config)
        
        # Run preprocessing
        click.echo("Starting preprocessing...")
        with click.progressbar(length=100, label='Processing') as bar:
            output_paths = preprocessor.preprocess_dataset(
                raw_dir=Path(input_dir),
                dataset_name=dataset,
                output_dir=Path(output_dir)
            )
            bar.update(100)
        
        click.echo("✅ Preprocessing completed successfully!")
        
        # Show output files
        if verbose:
            click.echo("\nGenerated files:")
            for file_type, path in output_paths.items():
                click.echo(f"  {file_type}: {path}")
        
        # Create train/val/test splits
        click.echo("Creating train/validation/test splits...")
        _create_splits(output_paths, split_ratios, verbose)
        
        click.echo(f"📊 Preprocessed data saved to: {output_dir}")
        
    except Exception as e:
        click.echo(f"❌ Preprocessing failed: {e}", err=True)
        sys.exit(1)

def _load_preprocess_config(config_path: str, verbose: bool = False) -> Dict[str, Any]:
    """Load preprocessing configuration"""
    try:
        if Path(config_path).exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            if verbose:
                click.echo(f"Loaded config from {config_path}")
            return config.get('preprocessing', {})
        else:
            if verbose:
                click.echo(f"Config file {config_path} not found, using defaults")
            return {}
    except Exception as e:
        click.echo(f"Warning: Failed to load config {config_path}: {e}")
        return {}

def _create_splits(output_paths: Dict[str, Path], split_ratios: list, verbose: bool):
    """
    Create train/validation/test splits
    
    YAGNI: Simple random splitting, add stratified splitting later
    """
    import pandas as pd
    import numpy as np
    
    try:
        # Load sequences
        sequences_df = pd.read_parquet(output_paths['sequences'])
        
        # Random shuffle and split
        sequences_df = sequences_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        
        n_total = len(sequences_df)
        n_train = int(n_total * split_ratios[0])
        n_val = int(n_total * split_ratios[1])
        
        train_df = sequences_df[:n_train]
        val_df = sequences_df[n_train:n_train + n_val]
        test_df = sequences_df[n_train + n_val:]
        
        # Save splits
        output_dir = output_paths['sequences'].parent
        train_df.to_parquet(output_dir / 'train_sequences.parquet')
        val_df.to_parquet(output_dir / 'val_sequences.parquet')
        test_df.to_parquet(output_dir / 'test_sequences.parquet')
        
        if verbose:
            click.echo(f"  Train: {len(train_df)} sequences")
            click.echo(f"  Validation: {len(val_df)} sequences")
            click.echo(f"  Test: {len(test_df)} sequences")
            
    except Exception as e:
        click.echo(f"Warning: Failed to create splits: {e}")
```

**I/O Specification**:
- **Input**: Raw dataset directory, preprocessing configuration
- **Output**: Unified format data (interactions, items, sequences) + train/val/test splits
- **Paper Mapping**: Implements Section 3.2 data standardization

### 2.4 Training Commands (`train.py`)

**Paper Section**: Section 3.2 (CL-VAE Training), Section 3.3 (AR Training)  
**YAGNI**: Two-stage training commands with configuration support

```python
# Paper Section: 3.2 CL-VAE Training + 3.3 AR Training
import click
from pathlib import Path
import yaml
import sys
import torch
from typing import Dict, Any

from recbase.train import (
    TokenizerTrainingConfig, TokenizerTrainer, ItemTextDataset,
    ARTrainingConfig, ARTrainer, SequenceDataset
)

@click.command()
@click.option('--data-dir', required=True, help='Preprocessed data directory')
@click.option('--output-dir', default='./models/tokenizer', help='Output directory for tokenizer')
@click.option('--config', default='configs/tokenizer.yaml', help='Training configuration')
@click.option('--epochs', default=None, type=int, help='Override number of epochs')
@click.option('--batch-size', default=None, type=int, help='Override batch size')
@click.pass_context
def train_tokenizer_command(ctx, data_dir: str, output_dir: str, config: str, 
                           epochs: int, batch_size: int):
    """
    Train CL-VAE tokenizer
    
    Paper Reference: Section 3.2 + Algorithm 1 (CL-VAE Training Process)
    
    Examples:
        uv run recbase train-tokenizer --data-dir ./data/processed
        uv run recbase train-tokenizer --epochs 50 --batch-size 64
    """
    verbose = ctx.obj.get('verbose', False)
    
    if verbose:
        click.echo(f"Training tokenizer with data from: {data_dir}")
        click.echo(f"Output directory: {output_dir}")
    
    try:
        # Load configuration
        training_config = _load_tokenizer_config(config, verbose)
        
        # Override config with CLI arguments
        if epochs is not None:
            training_config.num_epochs = epochs
        if batch_size is not None:
            training_config.batch_size = batch_size
        
        # Find items file
        data_path = Path(data_dir)
        items_files = list(data_path.glob('*items.parquet'))
        if not items_files:
            raise FileNotFoundError(f"No items.parquet file found in {data_dir}")
        items_file = items_files[0]
        
        # Load dataset
        click.echo("Loading training data...")
        train_dataset = ItemTextDataset(items_file)
        
        # YAGNI: Simple train/val split, add proper validation later
        val_dataset = None
        if len(train_dataset) > 1000:
            # Create small validation set
            val_size = min(100, len(train_dataset) // 10)
            val_indices = torch.randperm(len(train_dataset))[:val_size]
            val_texts = [train_dataset.texts[i] for i in val_indices]
            val_dataset = ItemTextDataset.__new__(ItemTextDataset)
            val_dataset.texts = val_texts
        
        # Initialize trainer
        trainer = TokenizerTrainer(training_config)
        
        # Train tokenizer
        click.echo(f"Starting tokenizer training for {training_config.num_epochs} epochs...")
        results = trainer.train(train_dataset, val_dataset)
        
        # Save tokenizer
        tokenizer_path = trainer.save_tokenizer(output_dir)
        
        click.echo("✅ Tokenizer training completed successfully!")
        click.echo(f"📁 Tokenizer saved to: {tokenizer_path}")
        
        if verbose:
            final_metrics = results['final_metrics']
            click.echo(f"Final loss: {final_metrics.get('total_loss', 0):.4f}")
            click.echo(f"Curriculum level: {final_metrics.get('curriculum_level', 1)}")
        
    except Exception as e:
        click.echo(f"❌ Tokenizer training failed: {e}", err=True)
        sys.exit(1)

@click.command()
@click.option('--data-dir', required=True, help='Preprocessed data directory')
@click.option('--tokenizer-dir', required=True, help='Trained tokenizer directory')
@click.option('--output-dir', default='./models/ar_model', help='Output directory for AR model')
@click.option('--config', default='configs/ar_model.yaml', help='Training configuration')
@click.option('--epochs', default=None, type=int, help='Override number of epochs')
@click.option('--batch-size', default=None, type=int, help='Override batch size')
@click.pass_context
def train_ar_command(ctx, data_dir: str, tokenizer_dir: str, output_dir: str, 
                    config: str, epochs: int, batch_size: int):
    """
    Train autoregressive RecBase model
    
    Paper Reference: Section 3.3 (Autoregressive Modeling)
    
    Examples:
        uv run recbase train-ar --data-dir ./data/processed --tokenizer-dir ./models/tokenizer
        uv run recbase train-ar --epochs 20 --batch-size 32
    """
    verbose = ctx.obj.get('verbose', False)
    
    if verbose:
        click.echo(f"Training AR model with data from: {data_dir}")
        click.echo(f"Using tokenizer from: {tokenizer_dir}")
        click.echo(f"Output directory: {output_dir}")
    
    try:
        # Load configuration
        training_config = _load_ar_config(config, tokenizer_dir, verbose)
        
        # Override config with CLI arguments
        if epochs is not None:
            training_config.num_epochs = epochs
        if batch_size is not None:
            training_config.batch_size = batch_size
        
        # Find required files
        data_path = Path(data_dir)
        sequences_file = _find_file(data_path, '*sequences.parquet', 'sequences')
        items_file = _find_file(data_path, '*items.parquet', 'items')
        
        # Load datasets
        click.echo("Loading sequence data...")
        
        # Use train sequences for training
        train_sequences_file = data_path / 'train_sequences.parquet'
        if not train_sequences_file.exists():
            train_sequences_file = sequences_file
        
        # Load tokenizer first
        from recbase.tokenizer import CLVAE
        import json
        
        with open(Path(tokenizer_dir) / 'tokenizer_config.json', 'r') as f:
            tokenizer_config = json.load(f)
        tokenizer = CLVAE(**tokenizer_config)
        tokenizer.load_state_dict(torch.load(Path(tokenizer_dir) / 'tokenizer.pt', map_location='cpu'))
        
        train_dataset = SequenceDataset(
            train_sequences_file, items_file, tokenizer,
            max_seq_len=training_config.max_sequence_length
        )
        
        # YAGNI: Simple validation setup
        val_dataset = None
        val_sequences_file = data_path / 'val_sequences.parquet'
        if val_sequences_file.exists():
            val_dataset = SequenceDataset(
                val_sequences_file, items_file, tokenizer,
                max_seq_len=training_config.max_sequence_length
            )
        
        # Initialize trainer
        trainer = ARTrainer(training_config)
        
        # Train model
        click.echo(f"Starting AR model training for {training_config.num_epochs} epochs...")
        results = trainer.train(train_dataset, val_dataset)
        
        click.echo("✅ AR model training completed successfully!")
        click.echo(f"📁 Model saved to: {results['final_checkpoint']}")
        
        if verbose:
            final_metrics = results['final_metrics']
            click.echo(f"Final loss: {final_metrics.get('loss', 0):.4f}")
        
    except Exception as e:
        click.echo(f"❌ AR model training failed: {e}", err=True)
        sys.exit(1)

def _load_tokenizer_config(config_path: str, verbose: bool = False) -> TokenizerTrainingConfig:
    """Load tokenizer training configuration"""
    try:
        if Path(config_path).exists():
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
            config_dict = config_dict.get('tokenizer', {})
            if verbose:
                click.echo(f"Loaded tokenizer config from {config_path}")
        else:
            config_dict = {}
            if verbose:
                click.echo(f"Config file {config_path} not found, using defaults")
        
        return TokenizerTrainingConfig(**config_dict)
        
    except Exception as e:
        click.echo(f"Warning: Failed to load config {config_path}: {e}")
        return TokenizerTrainingConfig()

def _load_ar_config(config_path: str, tokenizer_dir: str, verbose: bool = False) -> ARTrainingConfig:
    """Load AR model training configuration"""
    try:
        if Path(config_path).exists():
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
            config_dict = config_dict.get('ar_model', {})
            if verbose:
                click.echo(f"Loaded AR config from {config_path}")
        else:
            config_dict = {}
            if verbose:
                click.echo(f"Config file {config_path} not found, using defaults")
        
        # Set tokenizer path
        config_dict['tokenizer_path'] = tokenizer_dir
        
        return ARTrainingConfig(**config_dict)
        
    except Exception as e:
        click.echo(f"Warning: Failed to load config {config_path}: {e}")
        return ARTrainingConfig(tokenizer_path=tokenizer_dir)

def _find_file(data_path: Path, pattern: str, file_type: str) -> Path:
    """Find required file with error handling"""
    files = list(data_path.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {file_type} file found matching {pattern} in {data_path}")
    return files[0]
```

**I/O Specification**:
- **Input**: Preprocessed data, configuration files, CLI overrides
- **Output**: Trained tokenizer and AR model with checkpoints
- **Paper Mapping**: Implements Algorithm 1 (tokenizer) and Section 3.3 (AR training)

### 2.5 Evaluation Commands (`evaluate.py`)

**Paper Section**: Section 4 (Experiments)  
**YAGNI**: Zero-shot evaluation with basic reporting

```python
# Paper Section: 4 Experiments (Zero-shot evaluation)
import click
from pathlib import Path
import yaml
import sys
import json

from recbase.eval import ZeroShotEvaluator, ZeroShotDataset, ZeroShotEvalConfig, RecBaseBenchmark, BenchmarkConfig

@click.command()
@click.option('--model-dir', required=True, help='Trained AR model directory')
@click.option('--tokenizer-dir', required=True, help='Trained tokenizer directory')
@click.option('--test-data', required=True, help='Test data directory')
@click.option('--output-dir', default='./results', help='Output directory for results')
@click.option('--config', default='configs/evaluation.yaml', help='Evaluation configuration')
@click.option('--domain', default='unknown', help='Domain name for reporting')
@click.option('--benchmark', is_flag=True, help='Run multi-domain benchmark')
@click.pass_context
def evaluate_command(ctx, model_dir: str, tokenizer_dir: str, test_data: str,
                    output_dir: str, config: str, domain: str, benchmark: bool):
    """
    Evaluate RecBase model on zero-shot recommendation
    
    Paper Reference: Section 4 (Zero-shot recommendation experiments)
    
    Examples:
        uv run recbase evaluate --model-dir ./models/ar_model --tokenizer-dir ./models/tokenizer --test-data ./data/processed
        uv run recbase evaluate --benchmark --config configs/benchmark.yaml
    """
    verbose = ctx.obj.get('verbose', False)
    
    if verbose:
        click.echo(f"Evaluating model from: {model_dir}")
        click.echo(f"Using tokenizer from: {tokenizer_dir}")
        click.echo(f"Test data: {test_data}")
    
    try:
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        if benchmark:
            # Run multi-domain benchmark
            _run_benchmark(config, model_dir, tokenizer_dir, output_path, verbose)
        else:
            # Run single domain evaluation
            _run_single_evaluation(model_dir, tokenizer_dir, test_data, 
                                 output_path, config, domain, verbose)
        
        click.echo("✅ Evaluation completed successfully!")
        click.echo(f"📊 Results saved to: {output_path}")
        
    except Exception as e:
        click.echo(f"❌ Evaluation failed: {e}", err=True)
        sys.exit(1)

def _run_single_evaluation(model_dir: str, tokenizer_dir: str, test_data: str,
                          output_path: Path, config: str, domain: str, verbose: bool):
    """Run single domain zero-shot evaluation"""
    
    # Load configuration
    eval_config = _load_eval_config(config, verbose)
    
    # Find test files
    test_path = Path(test_data)
    
    # Look for test split first, fallback to main files
    sequences_file = test_path / 'test_sequences.parquet'
    if not sequences_file.exists():
        sequences_files = list(test_path.glob('*sequences.parquet'))
        if not sequences_files:
            raise FileNotFoundError(f"No sequences file found in {test_path}")
        sequences_file = sequences_files[0]
    
    items_file = _find_file(test_path, '*items.parquet', 'items')
    
    # Create test interactions file if not exists
    test_interactions_file = test_path / 'test_interactions.parquet'
    if not test_interactions_file.exists():
        # YAGNI: Create simple test interactions from sequences
        _create_test_interactions(sequences_file, test_interactions_file, verbose)
    
    # Load models
    click.echo("Loading models...")
    model, tokenizer = _load_models(model_dir, tokenizer_dir, verbose)
    
    # Create test dataset
    click.echo("Preparing test dataset...")
    test_dataset = ZeroShotDataset(
        sequences_file, items_file, test_interactions_file,
        num_negatives=eval_config.negative_sampling_ratio
    )
    
    # Run evaluation
    click.echo(f"Running zero-shot evaluation on {domain} domain...")
    evaluator = ZeroShotEvaluator(model, tokenizer, eval_config)
    results = evaluator.evaluate(test_dataset, domain)
    
    # Save results
    results_file = output_path / f"{domain}_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Print summary
    _print_evaluation_summary(results)

def _run_benchmark(config: str, model_dir: str, tokenizer_dir: str, 
                  output_path: Path, verbose: bool):
    """Run multi-domain benchmark"""
    
    # Load benchmark configuration
    try:
        with open(config, 'r') as f:
            config_dict = yaml.safe_load(f)
        benchmark_config_dict = config_dict.get('benchmark', {})
    except Exception:
        benchmark_config_dict = {}
    
    # Set paths
    benchmark_config_dict['model_path'] = model_dir
    benchmark_config_dict['tokenizer_path'] = tokenizer_dir
    benchmark_config_dict['results_dir'] = str(output_path)
    
    # Create benchmark config
    eval_config = ZeroShotEvalConfig()
    benchmark_config = BenchmarkConfig(
        model_path=model_dir,
        tokenizer_path=tokenizer_dir,
        eval_config=eval_config,
        test_datasets=benchmark_config_dict.get('test_datasets', {}),
        results_dir=str(output_path)
    )
    
    # Run benchmark
    click.echo("Running multi-domain benchmark...")
    benchmark = RecBaseBenchmark(benchmark_config)
    results = benchmark.run_benchmark()

def _load_eval_config(config_path: str, verbose: bool = False) -> ZeroShotEvalConfig:
    """Load evaluation configuration"""
    try:
        if Path(config_path).exists():
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
            config_dict = config_dict.get('evaluation', {})
            if verbose:
                click.echo(f"Loaded evaluation config from {config_path}")
        else:
            config_dict = {}
            if verbose:
                click.echo(f"Config file {config_path} not found, using defaults")
        
        return ZeroShotEvalConfig(**config_dict)
        
    except Exception as e:
        click.echo(f"Warning: Failed to load config {config_path}: {e}")
        return ZeroShotEvalConfig()

def _load_models(model_dir: str, tokenizer_dir: str, verbose: bool):
    """Load trained models"""
    import torch
    from recbase.models import RecBaseModel, RecBaseConfig
    from recbase.tokenizer import CLVAE
    import json
    
    # Load tokenizer
    with open(Path(tokenizer_dir) / 'tokenizer_config.json', 'r') as f:
        tokenizer_config = json.load(f)
    tokenizer = CLVAE(**tokenizer_config)
    tokenizer.load_state_dict(torch.load(Path(tokenizer_dir) / 'tokenizer.pt', map_location='cpu'))
    
    # Load model
    model_files = list(Path(model_dir).glob('*.pt'))
    if not model_files:
        raise FileNotFoundError(f"No model checkpoint found in {model_dir}")
    
    model_checkpoint = torch.load(model_files[0], map_location='cpu')
    
    # Reconstruct model config
    model_config = RecBaseConfig(
        vocab_size=tokenizer.get_vocab_size(),
        num_levels=tokenizer.get_num_levels()
    )
    
    model = RecBaseModel(model_config)
    model.load_state_dict(model_checkpoint['model_state_dict'])
    
    # Move to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    tokenizer.to(device)
    
    if verbose:
        click.echo(f"Models loaded on {device}")
    
    return model, tokenizer

def _create_test_interactions(sequences_file: Path, output_file: Path, verbose: bool):
    """Create test interactions from sequences (YAGNI implementation)"""
    import pandas as pd
    
    sequences_df = pd.read_parquet(sequences_file)
    
    test_interactions = []
    for _, row in sequences_df.iterrows():
        user_id = row['user_id']
        sequence = row['sequence'].split('|')
        
        # Use last item as positive test interaction
        if len(sequence) > 1:
            test_interactions.append({
                'user_id': user_id,
                'item_id': sequence[-1],
                'label': 1
            })
    
    test_df = pd.DataFrame(test_interactions)
    test_df.to_parquet(output_file)
    
    if verbose:
        click.echo(f"Created {len(test_interactions)} test interactions")

def _print_evaluation_summary(results: dict):
    """Print evaluation summary"""
    metrics = results['metrics']
    
    click.echo(f"\n{'='*50}")
    click.echo(f"EVALUATION RESULTS - {results['domain'].upper()}")
    click.echo(f"{'='*50}")
    click.echo(f"Test cases: {results['num_test_cases']}")
    click.echo(f"Candidates per test: {results['num_candidates']}")
    click.echo(f"\nMetrics:")
    click.echo(f"  AUC:     {metrics.get('auc', 0):.4f}")
    click.echo(f"  HR@1:    {metrics.get('hr@1', 0):.4f}")
    click.echo(f"  HR@5:    {metrics.get('hr@5', 0):.4f}")
    click.echo(f"  HR@10:   {metrics.get('hr@10', 0):.4f}")
    click.echo(f"  NDCG@10: {metrics.get('ndcg@10', 0):.4f}")
    click.echo(f"  MRR:     {metrics.get('mrr', 0):.4f}")
    
    if 'mean_batch_latency' in metrics:
        click.echo(f"\nPerformance:")
        click.echo(f"  Avg batch latency: {metrics['mean_batch_latency']:.4f}s")

def _find_file(data_path: Path, pattern: str, file_type: str) -> Path:
    """Find required file with error handling"""
    files = list(data_path.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {file_type} file found matching {pattern} in {data_path}")
    return files[0]
```

**I/O Specification**:
- **Input**: Trained models, test data, evaluation configuration
- **Output**: Evaluation results (JSON), performance metrics, benchmark reports
- **Paper Mapping**: Implements Section 4 zero-shot evaluation

### 2.6 CLI Utilities (`utils.py`)

**Paper Section**: Supporting infrastructure  
**YAGNI**: Basic utilities for logging and environment validation

```python
# Paper Section: Supporting CLI infrastructure
import logging
import sys
from pathlib import Path
import click
import torch

def setup_logging(verbose: bool = False):
    """
    Setup logging for CLI commands
    
    YAGNI: Simple console logging, add file logging later if needed
    """
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    # Reduce noise from external libraries
    logging.getLogger('transformers').setLevel(logging.WARNING)
    logging.getLogger('torch').setLevel(logging.WARNING)

def validate_environment():
    """
    Validate that the environment is properly setup
    
    YAGNI: Basic checks, add comprehensive validation later
    """
    # Check Python version
    if sys.version_info < (3, 8):
        click.echo("❌ Python 3.8+ required", err=True)
        sys.exit(1)
    
    # Check PyTorch
    try:
        import torch
        torch_version = torch.__version__
    except ImportError:
        click.echo("❌ PyTorch not found. Install with: uv add torch", err=True)
        sys.exit(1)
    
    # Check CUDA availability (optional)
    cuda_available = torch.cuda.is_available()
    device_info = f"CUDA available: {cuda_available}"
    if cuda_available:
        device_info += f" (GPU: {torch.cuda.get_device_name(0)})"
    
    click.echo(f"✅ Environment OK - Python {sys.version_info.major}.{sys.version_info.minor}, PyTorch {torch_version}, {device_info}")

def get_default_config_path(config_type: str) -> Path:
    """Get default configuration file path"""
    config_dir = Path('./configs')
    config_files = {
        'preprocess': 'preprocess.yaml',
        'tokenizer': 'tokenizer.yaml', 
        'ar_model': 'ar_model.yaml',
        'evaluation': 'evaluation.yaml',
        'benchmark': 'benchmark.yaml'
    }
    
    return config_dir / config_files.get(config_type, 'default.yaml')

def create_default_configs():
    """
    Create default configuration files
    
    YAGNI: Basic configs, add advanced options later
    """
    configs_dir = Path('./configs')
    configs_dir.mkdir(exist_ok=True)
    
    # Default preprocessing config
    preprocess_config = {
        'preprocessing': {
            'max_sequence_length': 50,
            'min_interactions': 5,
            'text_max_length': 512
        }
    }
    
    # Default tokenizer config
    tokenizer_config = {
        'tokenizer': {
            'embedding_dim': 384,
            'num_levels': 4,
            'codebook_size': 2048,
            'num_epochs': 20,
            'batch_size': 32,
            'learning_rate': 1e-4
        }
    }
    
    # Default AR model config
    ar_config = {
        'ar_model': {
            'num_epochs': 10,
            'batch_size': 16,
            'learning_rate': 1e-4,
            'max_sequence_length': 256
        }
    }
    
    # Default evaluation config
    eval_config = {
        'evaluation': {
            'batch_size': 32,
            'num_candidates': 100,
            'negative_sampling_ratio': 99,
            'k_values': [1, 5, 10, 20]
        }
    }
    
    # Write configs
    import yaml
    
    configs = {
        'preprocess.yaml': preprocess_config,
        'tokenizer.yaml': tokenizer_config,
        'ar_model.yaml': ar_config,
        'evaluation.yaml': eval_config
    }
    
    for filename, config in configs.items():
        config_path = configs_dir / filename
        if not config_path.exists():
            with open(config_path, 'w') as f:
                yaml.dump(config, f, indent=2)
            click.echo(f"Created default config: {config_path}")
```

**I/O Specification**:
- **Input**: CLI environment and configuration requirements
- **Output**: Logging setup, environment validation, default configurations
- **Paper Mapping**: Supporting infrastructure for all pipeline components

## 3. Usage Examples

```bash
# Complete pipeline
uv run recbase pipeline --dataset movielens-1m --output-dir ./outputs

# Individual commands
uv run recbase fetch --dataset movielens-1m
uv run recbase preprocess --dataset movielens-1m --input-dir ./data/raw/movielens-1m
uv run recbase train-tokenizer --data-dir ./data/processed --epochs 50
uv run recbase train-ar --data-dir ./data/processed --tokenizer-dir ./models/tokenizer
uv run recbase evaluate --model-dir ./models/ar_model --tokenizer-dir ./models/tokenizer --test-data ./data/processed

# Multi-domain benchmark
uv run recbase evaluate --benchmark --config configs/benchmark.yaml
```

## 4. YAGNI Compliance

### What's Included (MVP):
- ✅ Complete pipeline orchestration
- ✅ Individual command interfaces for each stage
- ✅ Configuration file support with CLI overrides
- ✅ Basic progress reporting and logging
- ✅ Environment validation
- ✅ Error handling and user-friendly messages

### What's Excluded (Add Later):
- ❌ Advanced configuration management (hierarchical configs, templates)
- ❌ Parallel execution and job scheduling
- ❌ Interactive configuration wizards
- ❌ Advanced logging (file logging, structured logs)
- ❌ Plugin system for custom commands
- ❌ Docker/container integration

### Extension Points:
- Add advanced configuration management system
- Implement parallel execution for pipeline stages
- Add interactive setup and configuration wizards
- Create plugin system for custom dataset adapters
- Add container-based execution support

This CLI module provides a complete command-line interface for the RecBase pipeline while maintaining strict adherence to YAGNI principles and paper methodology.

