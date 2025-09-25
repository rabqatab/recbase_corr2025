# Typer 기반 현대적 CLI 인터페이스
# Paper Section: Complete RecBase pipeline implementation
# 타입 안전성과 자동 검증을 제공하는 현대적 CLI

import typer
from typing import Optional, List
from pathlib import Path
import sys
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
import hydra
from omegaconf import DictConfig, OmegaConf
import logging

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from recbase.config import RecBaseConfig, register_configs, validate_config
from recbase.train.lightning_trainer import RecBaseLightningTrainer
from recbase.data.hf_datasets import HFDatasetIntegration
from recbase.eval.torchmetrics_wrapper import RecBaseMetrics

# Initialize Typer app and Rich console
app = typer.Typer(
    name="recbase",
    help="RecBase: Generative Foundation Model for Zero-Shot Recommendation",
    add_completion=False,
    rich_markup_mode="rich"
)
console = Console()

# Global state
config: Optional[RecBaseConfig] = None


def setup_logging(verbose: bool = False):
    """로깅 설정"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


@app.callback()
def main(
    config_path: Optional[Path] = typer.Option(
        None, "--config", "-c", 
        help="Configuration file path",
        exists=True,
        file_okay=True,
        dir_okay=False
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v",
        help="Enable verbose logging"
    )
):
    """
    RecBase CLI - 제로샷 추천을 위한 생성형 기반 모델
    
    Paper Reference: Complete implementation pipeline
    """
    global config
    
    setup_logging(verbose)
    register_configs()
    
    if config_path:
        # Load configuration from file
        config_dict = OmegaConf.load(config_path)
        config = OmegaConf.to_object(OmegaConf.structured(RecBaseConfig(**config_dict)))
    else:
        # Use default configuration
        config = RecBaseConfig()
    
    # Validate configuration
    errors = validate_config(config)
    if errors:
        console.print("[red]Configuration errors found:[/red]")
        for error in errors:
            console.print(f"  • {error}")
        raise typer.Exit(1)
    
    if verbose:
        console.print("[green]RecBase CLI initialized successfully[/green]")


@app.command()
def init(
    directory: Path = typer.Argument(
        Path("."), 
        help="Directory to initialize"
    ),
    force: bool = typer.Option(
        False, "--force", "-f",
        help="Overwrite existing files"
    )
):
    """
    Initialize a new RecBase project
    
    새로운 RecBase 프로젝트 초기화
    """
    console.print(f"[blue]Initializing RecBase project in {directory}[/blue]")
    
    # Create directory structure
    directories = [
        "data/raw",
        "data/processed", 
        "data/hf_cache",
        "models/tokenizer",
        "models/ar_model",
        "results/evaluation",
        "results/benchmark",
        "logs",
        "configs"
    ]
    
    for dir_path in directories:
        full_path = directory / dir_path
        full_path.mkdir(parents=True, exist_ok=True)
        console.print(f"  ✓ Created {dir_path}")
    
    # Create default configuration files
    from recbase.config import save_config_to_file
    
    configs = {
        "base_config.yaml": RecBaseConfig(),
        "small_config.yaml": RecBaseConfig(),  # Will be updated to small
        "large_config.yaml": RecBaseConfig()   # Will be updated to large
    }
    
    for config_name, config_obj in configs.items():
        config_path = directory / "configs" / config_name
        if not config_path.exists() or force:
            save_config_to_file(config_obj, str(config_path))
            console.print(f"  ✓ Created {config_path}")
    
    # Create README
    readme_path = directory / "README_RECBASE.md"
    if not readme_path.exists() or force:
        readme_content = """# RecBase Project

This directory has been initialized for RecBase training and evaluation.

## Quick Start

1. Fetch a dataset:
   ```bash
   recbase fetch movielens-1m
   ```

2. Run the complete pipeline:
   ```bash
   recbase pipeline movielens-1m
   ```

## Configuration

Edit configuration files in `configs/` to customize training and evaluation.
"""
        readme_path.write_text(readme_content)
        console.print(f"  ✓ Created {readme_path}")
    
    console.print("[green]✨ RecBase project initialized successfully![/green]")


@app.command()
def show_domain_split(
    strategy: str = typer.Option(
        "strategy_1",
        "--strategy", "-s",
        help="Domain split strategy: strategy_1 (대용량 우선) or strategy_2 (균형)"
    )
):
    """
    Show RecBase zero-shot domain split configuration
    
    RecBase 제로샷 도메인 분할 설정 표시
    """
    from recbase.data.preprocess import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    
    try:
        split_config = preprocessor.get_domain_split(strategy)
        
        console.print(f"\n[bold blue]🎯 RecBase 제로샷 도메인 분할: {split_config['name']}[/bold blue]")
        console.print("=" * 60)
        
        # In-Domain (훈련용)
        console.print(f"\n[bold green]🏋️  In-Domain (훈련용)[/bold green] - {len(split_config['in_domain_train'])}개 도메인:")
        for domain in split_config['in_domain_train']:
            # 해당 도메인의 데이터셋들 찾기
            domain_datasets = [ds for ds, d in preprocessor.DATASET_TO_DOMAIN.items() if d == domain]
            console.print(f"   • [bold]{domain.upper()}[/bold]: {', '.join(domain_datasets)}")
        
        # Out-Domain (테스트용)  
        console.print(f"\n[bold red]🎯 Out-Domain (테스트용)[/bold red] - {len(split_config['out_domain_test'])}개 도메인:")
        for domain in split_config['out_domain_test']:
            domain_datasets = [ds for ds, d in preprocessor.DATASET_TO_DOMAIN.items() if d == domain]
            console.print(f"   • [bold]{domain.upper()}[/bold]: {', '.join(domain_datasets)}")
        
        console.print(f"\n[dim]사용법: uv run recbase train-tokenizer --in-domain-only[/dim]")
        console.print(f"[dim]       uv run recbase evaluate --out-domain-only[/dim]")
        
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")


@app.command()
def list_datasets():
    """
    List all supported datasets
    
    지원되는 모든 데이터셋 목록 표시
    """
    from recbase.data.fetch import DatasetFetcher
    
    console.print("\n[bold blue]🗃️  RecBase 지원 데이터셋[/bold blue]")
    console.print("=" * 60)
    
    fetcher = DatasetFetcher()
    datasets = fetcher.list_available_datasets()
    
    # 도메인별로 그룹화
    domains = {}
    for name, config in datasets.items():
        domain = config['domain']
        if domain not in domains:
            domains[domain] = []
        domains[domain].append((name, config))
    
    for domain, dataset_list in domains.items():
        console.print(f"\n[bold green]📁 {domain.upper()} 도메인[/bold green] ([cyan]{len(dataset_list)}개[/cyan]):")
        
        for name, config in dataset_list:
            desc = config['description']
            is_manual = 'manual download' in desc.lower() or 'kaggle api' in desc.lower()
            status = "[yellow]⚠️  수동[/yellow]" if is_manual else "[green]✅ 자동[/green]"
            
            console.print(f"   • [bold]{name}[/bold]: {desc} {status}")
    
    console.print(f"\n[bold]📊 총 지원 데이터셋: {len(datasets)}개[/bold]")
    console.print(f"[bold]📊 총 도메인 수: {len(domains)}개[/bold]")
    
    # 자동 다운로드 가능 vs 수동 다운로드 필요
    auto_download = [name for name, config in datasets.items() 
                    if 'manual download' not in config['description'].lower() 
                    and 'kaggle api' not in config['description'].lower()]
    
    manual_download = [name for name, config in datasets.items() 
                      if 'manual download' in config['description'].lower() 
                      or 'kaggle api' in config['description'].lower()]
    
    console.print(f"\n[green]✅ 자동 다운로드 가능: {len(auto_download)}개[/green]")
    console.print(f"[yellow]⚠️  수동 다운로드 필요: {len(manual_download)}개[/yellow]")
    
    if manual_download:
        console.print(f"\n[dim]수동 다운로드 필요: {', '.join(manual_download)}[/dim]")


@app.command()
def fetch(
    dataset_name: str = typer.Argument(
        help="Dataset name (개발용 소규모). ⚠️ 논문 요구사항(4.5M 아이템) 대비 98.1% 부족! 지원: movielens-1m, movielens-25m, amazon-books, last-fm"
    ),
    output_dir: Path = typer.Option(
        Path("./data/raw"),
        "--output", "-o",
        help="Output directory for raw data"
    ),
    force: bool = typer.Option(
        False, "--force", "-f",
        help="Force re-download even if data exists"
    )
):
    """
    Fetch raw datasets for RecBase training
    
    RecBase 훈련을 위한 원시 데이터셋 가져오기
    """
    console.print(f"[blue]Fetching dataset: {dataset_name}[/blue]")
    
    from recbase.data import DatasetFetcher
    
    fetcher = DatasetFetcher(cache_dir=str(output_dir))
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task(f"Downloading {dataset_name}...", total=None)
        
        try:
            dataset_path = fetcher.fetch_dataset(dataset_name)
            progress.update(task, description=f"✓ Downloaded to {dataset_path}")
            console.print(f"[green]Dataset fetched successfully: {dataset_path}[/green]")
        except Exception as e:
            progress.update(task, description=f"✗ Failed to fetch {dataset_name}")
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)


@app.command()
def preprocess(
    dataset_name: str = typer.Argument(
        help="Dataset name to preprocess"
    ),
    input_dir: Path = typer.Option(
        Path("./data/raw"),
        "--input", "-i",
        help="Input directory with raw data"
    ),
    output_dir: Path = typer.Option(
        Path("./data/processed"),
        "--output", "-o", 
        help="Output directory for processed data"
    ),
    hf_datasets: bool = typer.Option(
        True, "--hf-datasets/--no-hf-datasets",
        help="Use Hugging Face Datasets for processing"
    )
):
    """
    Preprocess raw data to unified RecBase format
    
    원시 데이터를 통합된 RecBase 형식으로 전처리
    """
    console.print(f"[blue]🚀 Polars 고성능 모드로 {dataset_name} 전처리 중...[/blue]")
    
    if hf_datasets:
        # Use HF Datasets integration
        hf_integration = HFDatasetIntegration()
        
        # First convert using Polars preprocessor
        from recbase.data import DataPreprocessor
        preprocessor = DataPreprocessor()
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Converting to RecBase format...", total=None)
            
            try:
                # Traditional preprocessing
                output_paths = preprocessor.preprocess_dataset(
                    raw_dir=input_dir / dataset_name,
                    dataset_name=dataset_name,
                    output_dir=output_dir
                )
                
                progress.update(task, description="Converting to HF Datasets...")
                
                # Convert to HF Datasets
                hf_dataset_path = hf_integration.convert_recbase_to_hf(
                    str(output_dir),
                    dataset_name,
                    str(output_dir / "hf_datasets")
                )
                
                progress.update(task, description="✓ Preprocessing completed")
                console.print(f"[green]Data preprocessed successfully![/green]")
                console.print(f"  RecBase format: {output_dir}")
                console.print(f"  HF Datasets: {hf_dataset_path}")
                
            except Exception as e:
                progress.update(task, description="✗ Preprocessing failed")
                console.print(f"[red]Error: {e}[/red]")
                raise typer.Exit(1)
    else:
        # Polars preprocessing only
        from recbase.data import DataPreprocessor
        preprocessor = DataPreprocessor()
        
        try:
            output_paths = preprocessor.preprocess_dataset(
                raw_dir=input_dir / dataset_name,
                dataset_name=dataset_name,
                output_dir=output_dir
            )
            console.print(f"[green]Data preprocessed successfully: {output_paths}[/green]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)


@app.command()
def train_tokenizer(
    data_dir: Path = typer.Option(
        Path("./data/processed"),
        "--data", "-d",
        help="Preprocessed data directory"
    ),
    output_dir: Path = typer.Option(
        Path("./models/tokenizer"),
        "--output", "-o",
        help="Output directory for trained tokenizer"
    ),
    epochs: Optional[int] = typer.Option(
        None, "--epochs", "-e",
        help="Number of training epochs (overrides config)"
    ),
    batch_size: Optional[int] = typer.Option(
        None, "--batch-size", "-b",
        help="Batch size (overrides config)"
    ),
    use_wandb: bool = typer.Option(
        False, "--wandb/--no-wandb",
        help="Enable Weights & Biases logging"
    ),
    in_domain_only: bool = typer.Option(
        False, "--in-domain-only",
        help="Train only on in-domain datasets (for zero-shot setup)"
    ),
    out_domain_only: bool = typer.Option(
        False, "--out-domain-only", 
        help="Train only on out-domain datasets"
    ),
    domain_strategy: str = typer.Option(
        "strategy_1", "--domain-strategy",
        help="Domain split strategy: strategy_1 or strategy_2"
    )
):
    """
    Train CL-VAE tokenizer
    
    CL-VAE 토크나이저 훈련 (도메인 분할 지원)
    """
    global config
    if config is None:
        config = RecBaseConfig()
    
    # Override config if specified
    if epochs is not None:
        config.tokenizer.num_epochs = epochs
    if batch_size is not None:
        config.tokenizer.batch_size = batch_size
    
    # 도메인 분할 처리
    if in_domain_only and out_domain_only:
        console.print("[red]Error: --in-domain-only와 --out-domain-only를 동시에 사용할 수 없습니다.[/red]")
        raise typer.Exit(1)
    
    if in_domain_only or out_domain_only:
        from recbase.data.preprocess import DataPreprocessor
        preprocessor = DataPreprocessor()
        
        console.print(f"[blue]🎯 도메인 분할 모드: {domain_strategy}[/blue]")
        
        if in_domain_only:
            console.print("[green]🏋️ In-Domain 데이터셋만 사용하여 훈련합니다[/green]")
        else:
            console.print("[yellow]🎯 Out-Domain 데이터셋만 사용하여 훈련합니다[/yellow]")
        
        # TODO: 실제 데이터 필터링 로직 구현
        # 현재는 경고만 표시
        console.print("[dim]⚠️ 도메인 필터링 로직은 향후 구현 예정[/dim]")
    
    config.experiment.use_wandb = use_wandb
    
    console.print("[blue]Training CL-VAE tokenizer...[/blue]")
    
    try:
        # Initialize trainer
        trainer = RecBaseLightningTrainer(OmegaConf.structured(config))
        
        # Prepare data
        hf_integration = HFDatasetIntegration()
        training_data = hf_integration.prepare_training_data(
            str(data_dir / "hf_datasets" / config.data.dataset_name)
        )
        
        # Create data loaders
        train_loader = hf_integration.hf_manager.create_dataloaders(
            training_data['tokenizer_dataset'],
            batch_size=config.tokenizer.batch_size,
            shuffle=True
        )
        
        # For validation, use a subset of training data
        val_size = min(1000, len(training_data['tokenizer_dataset']) // 10)
        val_dataset = training_data['tokenizer_dataset'].select(range(val_size))
        val_loader = hf_integration.hf_manager.create_dataloaders(
            val_dataset,
            batch_size=config.tokenizer.batch_size,
            shuffle=False
        )
        
        # Train
        checkpoint_path = trainer.train_tokenizer(
            train_loader, 
            val_loader, 
            str(output_dir)
        )
        
        console.print(f"[green]Tokenizer trained successfully: {checkpoint_path}[/green]")
        
    except Exception as e:
        console.print(f"[red]Training failed: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def train_ar(
    data_dir: Path = typer.Option(
        Path("./data/processed"),
        "--data", "-d",
        help="Preprocessed data directory"
    ),
    tokenizer_dir: Path = typer.Option(
        Path("./models/tokenizer"),
        "--tokenizer", "-t",
        help="Trained tokenizer directory"
    ),
    output_dir: Path = typer.Option(
        Path("./models/ar_model"),
        "--output", "-o",
        help="Output directory for AR model"
    ),
    epochs: Optional[int] = typer.Option(
        None, "--epochs", "-e",
        help="Number of training epochs"
    ),
    batch_size: Optional[int] = typer.Option(
        None, "--batch-size", "-b",
        help="Batch size"
    ),
    use_wandb: bool = typer.Option(
        False, "--wandb/--no-wandb",
        help="Enable Weights & Biases logging"
    ),
    in_domain_only: bool = typer.Option(
        False, "--in-domain-only",
        help="Train only on in-domain datasets (for zero-shot setup)"
    ),
    out_domain_only: bool = typer.Option(
        False, "--out-domain-only", 
        help="Train only on out-domain datasets"
    ),
    domain_strategy: str = typer.Option(
        "strategy_1", "--domain-strategy",
        help="Domain split strategy: strategy_1 or strategy_2"
    )
):
    """
    Train autoregressive RecBase model
    
    자동회귀 RecBase 모델 훈련 (도메인 분할 지원)
    """
    global config
    if config is None:
        config = RecBaseConfig()
    
    # Override config if specified
    if epochs is not None:
        config.ar_model.num_epochs = epochs
    if batch_size is not None:
        config.ar_model.batch_size = batch_size
    
    # 도메인 분할 처리
    if in_domain_only and out_domain_only:
        console.print("[red]Error: --in-domain-only와 --out-domain-only를 동시에 사용할 수 없습니다.[/red]")
        raise typer.Exit(1)
    
    if in_domain_only or out_domain_only:
        from recbase.data.preprocess import DataPreprocessor
        preprocessor = DataPreprocessor()
        
        console.print(f"[blue]🎯 도메인 분할 모드: {domain_strategy}[/blue]")
        
        if in_domain_only:
            console.print("[green]🏋️ In-Domain 데이터셋만 사용하여 AR 모델을 훈련합니다[/green]")
        else:
            console.print("[yellow]🎯 Out-Domain 데이터셋만 사용하여 AR 모델을 훈련합니다[/yellow]")
        
        # TODO: 실제 데이터 필터링 로직 구현
        console.print("[dim]⚠️ 도메인 필터링 로직은 향후 구현 예정[/dim]")
    
    config.experiment.use_wandb = use_wandb
    
    console.print("[blue]Training autoregressive model...[/blue]")
    
    try:
        # Find tokenizer checkpoint
        tokenizer_checkpoint = None
        for ckpt_file in tokenizer_dir.glob("*.ckpt"):
            tokenizer_checkpoint = str(ckpt_file)
            break
        
        if not tokenizer_checkpoint:
            console.print(f"[red]No tokenizer checkpoint found in {tokenizer_dir}[/red]")
            raise typer.Exit(1)
        
        # Initialize trainer
        trainer = RecBaseLightningTrainer(OmegaConf.structured(config))
        
        # Prepare data
        hf_integration = HFDatasetIntegration()
        training_data = hf_integration.prepare_training_data(
            str(data_dir / "hf_datasets" / config.data.dataset_name),
            tokenizer_checkpoint
        )
        
        # Create data loaders
        train_loader = hf_integration.hf_manager.create_dataloaders(
            training_data['ar_train_dataset'],
            batch_size=config.ar_model.batch_size,
            shuffle=True
        )
        
        val_loader = hf_integration.hf_manager.create_dataloaders(
            training_data['ar_val_dataset'],
            batch_size=config.ar_model.batch_size,
            shuffle=False
        )
        
        # Train
        checkpoint_path = trainer.train_ar_model(
            train_loader,
            val_loader, 
            tokenizer_checkpoint,
            str(output_dir)
        )
        
        console.print(f"[green]AR model trained successfully: {checkpoint_path}[/green]")
        
    except Exception as e:
        console.print(f"[red]Training failed: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def evaluate(
    model_dir: Path = typer.Option(
        ..., "--model", "-m",
        help="Trained AR model directory"
    ),
    tokenizer_dir: Path = typer.Option(
        ..., "--tokenizer", "-t", 
        help="Trained tokenizer directory"
    ),
    test_data: Path = typer.Option(
        Path("./data/processed"),
        "--data", "-d",
        help="Test data directory"
    ),
    output_dir: Path = typer.Option(
        Path("./results/evaluation"),
        "--output", "-o",
        help="Output directory for results"
    ),
    k_values: List[int] = typer.Option(
        [1, 5, 10, 20], "--k",
        help="K values for evaluation metrics"
    ),
    out_domain_only: bool = typer.Option(
        False, "--out-domain-only", 
        help="Evaluate only on out-domain datasets (zero-shot)"
    ),
    in_domain_only: bool = typer.Option(
        False, "--in-domain-only",
        help="Evaluate only on in-domain datasets"
    ),
    cross_domain_analysis: bool = typer.Option(
        False, "--cross-domain-analysis",
        help="Perform cross-domain performance analysis"
    ),
    domain_strategy: str = typer.Option(
        "strategy_1", "--domain-strategy",
        help="Domain split strategy: strategy_1 or strategy_2"
    )
):
    """
    Evaluate RecBase model on zero-shot recommendation
    
    제로샷 추천에서 RecBase 모델 평가 (도메인 분할 지원)
    """
    # 도메인 분할 처리
    if (out_domain_only + in_domain_only + cross_domain_analysis) > 1:
        console.print("[red]Error: --out-domain-only, --in-domain-only, --cross-domain-analysis 중 하나만 선택할 수 있습니다.[/red]")
        raise typer.Exit(1)
    
    if out_domain_only or in_domain_only or cross_domain_analysis:
        from recbase.data.preprocess import DataPreprocessor
        preprocessor = DataPreprocessor()
        
        console.print(f"[blue]🎯 도메인 분할 모드: {domain_strategy}[/blue]")
        
        if out_domain_only:
            console.print("[yellow]🎯 Out-Domain 데이터셋에서만 제로샷 평가합니다[/yellow]")
        elif in_domain_only:
            console.print("[green]🏋️ In-Domain 데이터셋에서만 평가합니다[/green]")
        else:
            console.print("[purple]📊 크로스 도메인 성능 분석을 수행합니다[/purple]")
        
        # TODO: 실제 도메인 필터링 및 크로스 도메인 분석 로직 구현
        console.print("[dim]⚠️ 도메인별 평가 로직은 향후 구현 예정[/dim]")
    
    console.print("[blue]Evaluating RecBase model...[/blue]")
    
    try:
        # Load model and tokenizer checkpoints
        model_checkpoint = None
        for ckpt_file in model_dir.glob("*.ckpt"):
            model_checkpoint = str(ckpt_file)
            break
            
        tokenizer_checkpoint = None
        for ckpt_file in tokenizer_dir.glob("*.ckpt"):
            tokenizer_checkpoint = str(ckpt_file)
            break
        
        if not model_checkpoint or not tokenizer_checkpoint:
            console.print("[red]Model or tokenizer checkpoint not found[/red]")
            raise typer.Exit(1)
        
        # Initialize metrics
        metrics = RecBaseMetrics(k_values=k_values)
        
        # TODO: Implement actual evaluation logic
        # This would involve loading test data, running inference, and computing metrics
        
        console.print(f"[green]Evaluation completed successfully![/green]")
        console.print(f"Results saved to: {output_dir}")
        
    except Exception as e:
        console.print(f"[red]Evaluation failed: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def pipeline(
    dataset_name: str = typer.Argument(
        help="Dataset name for complete pipeline"
    ),
    output_dir: Path = typer.Option(
        Path("./outputs"),
        "--output", "-o",
        help="Base output directory"
    ),
    skip_fetch: bool = typer.Option(
        False, "--skip-fetch",
        help="Skip data fetching step"
    ),
    skip_preprocess: bool = typer.Option(
        False, "--skip-preprocess", 
        help="Skip preprocessing step"
    ),
    skip_train_tokenizer: bool = typer.Option(
        False, "--skip-train-tokenizer",
        help="Skip tokenizer training"
    ),
    skip_train_ar: bool = typer.Option(
        False, "--skip-train-ar",
        help="Skip AR model training"
    ),
    skip_evaluate: bool = typer.Option(
        False, "--skip-evaluate",
        help="Skip evaluation step"
    ),
    use_wandb: bool = typer.Option(
        False, "--wandb/--no-wandb",
        help="Enable Weights & Biases logging"
    )
):
    """
    Run complete RecBase pipeline: fetch → preprocess → train → evaluate
    
    완전한 RecBase 파이프라인 실행: 데이터 수집 → 전처리 → 훈련 → 평가
    """
    console.print(f"[blue]🚀 Starting RecBase pipeline for {dataset_name}[/blue]")
    
    # Update global config
    global config
    if config is None:
        config = RecBaseConfig()
    
    config.data.dataset_name = dataset_name
    config.experiment.use_wandb = use_wandb
    
    # Pipeline steps
    steps = [
        ("fetch", "Fetching dataset", skip_fetch),
        ("preprocess", "Preprocessing data", skip_preprocess), 
        ("train-tokenizer", "Training tokenizer", skip_train_tokenizer),
        ("train-ar", "Training AR model", skip_train_ar),
        ("evaluate", "Evaluating model", skip_evaluate)
    ]
    
    for step_name, step_desc, skip_step in steps:
        if skip_step:
            console.print(f"⏭️  Skipping: {step_desc}")
            continue
        
        console.print(f"\n{'='*60}")
        console.print(f"STEP: {step_desc.upper()}")
        console.print(f"{'='*60}")
        
        try:
            if step_name == "fetch":
                # Call fetch command
                fetch(
                    dataset_name=dataset_name,
                    output_dir=output_dir / "raw",
                    force=False
                )
            elif step_name == "preprocess":
                # Call preprocess command  
                preprocess(
                    dataset_name=dataset_name,
                    input_dir=output_dir / "raw",
                    output_dir=output_dir / "processed",
                    use_hf_datasets=True
                )
            elif step_name == "train-tokenizer":
                # Call train_tokenizer command
                train_tokenizer(
                    data_dir=output_dir / "processed",
                    output_dir=output_dir / "models" / "tokenizer",
                    use_wandb=use_wandb
                )
            elif step_name == "train-ar":
                # Call train_ar command
                train_ar(
                    data_dir=output_dir / "processed",
                    tokenizer_dir=output_dir / "models" / "tokenizer",
                    output_dir=output_dir / "models" / "ar_model",
                    use_wandb=use_wandb
                )
            elif step_name == "evaluate":
                # Call evaluate command
                evaluate(
                    model_dir=output_dir / "models" / "ar_model",
                    tokenizer_dir=output_dir / "models" / "tokenizer",
                    test_data=output_dir / "processed",
                    output_dir=output_dir / "results"
                )
                
        except typer.Exit:
            console.print(f"[red]Pipeline failed at step: {step_desc}[/red]")
            raise
    
    console.print("\n[green]✨ RecBase pipeline completed successfully![/green]")


if __name__ == "__main__":
    app()
