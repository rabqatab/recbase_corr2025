# Paper Section: Supporting CLI infrastructure
# CLI 지원 인프라: 로깅, 환경 검증, 기본 설정 생성

import logging
import sys
from pathlib import Path
import click
import torch
import yaml
from typing import Dict, Any

def setup_logging(verbose: bool = False):
    """
    Setup logging for CLI commands
    
    YAGNI: Simple console logging, add file logging later if needed
    CLI 명령어를 위한 로깅 설정: 간단한 콘솔 로깅, 필요시 파일 로깅 추가
    """
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    # Reduce noise from external libraries - 외부 라이브러리의 노이즈 감소
    logging.getLogger('transformers').setLevel(logging.WARNING)
    logging.getLogger('torch').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)

def validate_environment():
    """
    Validate that the environment is properly setup
    
    YAGNI: Basic checks, add comprehensive validation later
    환경이 제대로 설정되었는지 검증: 기본 검사, 나중에 포괄적인 검증 추가
    """
    # Check Python version - Python 버전 확인
    if sys.version_info < (3, 8):
        click.echo("❌ Python 3.8+ required", err=True)
        sys.exit(1)
    
    # Check PyTorch - PyTorch 확인
    try:
        import torch
        torch_version = torch.__version__
    except ImportError:
        click.echo("❌ PyTorch not found. Install with: uv add torch", err=True)
        sys.exit(1)
    
    # Check other required packages - 기타 필수 패키지 확인
    required_packages = {
        'pandas': 'pandas',
        'numpy': 'numpy', 
        'scikit-learn': 'sklearn',
        'transformers': 'transformers',
        'click': 'click'
    }
    
    missing_packages = []
    for package_name, import_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(package_name)
    
    if missing_packages:
        click.echo(f"❌ Missing required packages: {', '.join(missing_packages)}", err=True)
        click.echo(f"Install with: uv add {' '.join(missing_packages)}", err=True)
        sys.exit(1)
    
    # Check CUDA availability (optional) - CUDA 가용성 확인 (선택사항)
    cuda_available = torch.cuda.is_available()
    device_info = f"CUDA available: {cuda_available}"
    if cuda_available:
        device_info += f" (GPU: {torch.cuda.get_device_name(0)})"
    
    click.echo(f"✅ Environment OK - Python {sys.version_info.major}.{sys.version_info.minor}, PyTorch {torch_version}, {device_info}")

def get_default_config_path(config_type: str) -> Path:
    """
    Get default configuration file path
    
    기본 설정 파일 경로 가져오기
    """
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
    기본 설정 파일 생성: 기본 설정, 나중에 고급 옵션 추가
    """
    configs_dir = Path('./configs')
    configs_dir.mkdir(exist_ok=True)
    
    # Default preprocessing config - 기본 전처리 설정
    preprocess_config = {
        'preprocessing': {
            'max_sequence_length': 50,
            'min_interactions': 5,
            'text_max_length': 512,
            'category_separator': '[SEP]',
            'title_description_separator': '[SEP]'
        }
    }
    
    # Default tokenizer config - 기본 토크나이저 설정
    tokenizer_config = {
        'tokenizer': {
            'embedding_dim': 384,
            'num_levels': 4,
            'codebook_size': 2048,
            'commitment_weight': 0.25,
            'entropy_weight': 0.1,
            'text_encoder_name': 'sentence-transformers/all-MiniLM-L6-v2',
            'max_text_length': 512,
            'num_epochs': 20,
            'batch_size': 32,
            'learning_rate': 1e-4,
            'weight_decay': 0.01,
            'gradient_clip_norm': 1.0
        }
    }
    
    # Default AR model config - 기본 AR 모델 설정
    ar_config = {
        'ar_model': {
            'num_epochs': 10,
            'batch_size': 16,
            'learning_rate': 1e-4,
            'weight_decay': 0.01,
            'gradient_clip_norm': 1.0,
            'max_sequence_length': 256,
            'min_sequence_length': 5
        }
    }
    
    # Default evaluation config - 기본 평가 설정
    eval_config = {
        'evaluation': {
            'batch_size': 32,
            'num_candidates': 100,
            'negative_sampling_ratio': 99,
            'sampling_strategy': 'random',
            'k_values': [1, 5, 10, 20],
            'measure_latency': True,
            'latency_runs': 10
        }
    }
    
    # Default benchmark config - 기본 벤치마크 설정
    benchmark_config = {
        'benchmark': {
            'save_detailed_results': True,
            'test_datasets': {
                'example_domain': {
                    'sequences': './data/processed/sequences.parquet',
                    'items': './data/processed/items.parquet',
                    'test_interactions': './data/processed/test_interactions.parquet'
                }
            }
        }
    }
    
    # Write configs - 설정 작성
    configs = {
        'preprocess.yaml': preprocess_config,
        'tokenizer.yaml': tokenizer_config,
        'ar_model.yaml': ar_config,
        'evaluation.yaml': eval_config,
        'benchmark.yaml': benchmark_config
    }
    
    created_configs = []
    for filename, config in configs.items():
        config_path = configs_dir / filename
        if not config_path.exists():
            with open(config_path, 'w') as f:
                yaml.dump(config, f, indent=2, default_flow_style=False)
            created_configs.append(str(config_path))
            click.echo(f"Created default config: {config_path}")
    
    if created_configs:
        click.echo(f"\n✅ Created {len(created_configs)} default configuration files")
    else:
        click.echo("ℹ️ All configuration files already exist")

def load_config(config_path: str, section: str = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Input: Configuration file path, optional section name
    Output: Configuration dictionary
    
    YAML 파일에서 설정 로드
    """
    try:
        config_path = Path(config_path)
        if not config_path.exists():
            click.echo(f"⚠️ Configuration file not found: {config_path}")
            return {}
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        if section and section in config:
            return config[section]
        elif section:
            click.echo(f"⚠️ Section '{section}' not found in {config_path}")
            return {}
        
        return config
        
    except Exception as e:
        click.echo(f"❌ Failed to load config from {config_path}: {e}")
        return {}

def save_config(config: Dict[str, Any], config_path: str):
    """
    Save configuration to YAML file
    
    Input: Configuration dictionary, file path
    
    YAML 파일로 설정 저장
    """
    try:
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            yaml.dump(config, f, indent=2, default_flow_style=False)
        
        click.echo(f"✅ Configuration saved to {config_path}")
        
    except Exception as e:
        click.echo(f"❌ Failed to save config to {config_path}: {e}")

def check_file_exists(file_path: str, file_type: str = "file") -> bool:
    """
    Check if file exists and provide user-friendly error message
    
    Input: File path, file type description
    Output: True if exists, False otherwise
    
    파일 존재 여부 확인 및 사용자 친화적 오류 메시지 제공
    """
    if not Path(file_path).exists():
        click.echo(f"❌ {file_type.capitalize()} not found: {file_path}", err=True)
        return False
    return True

def get_project_root() -> Path:
    """
    Get the project root directory
    
    Output: Path to project root
    
    프로젝트 루트 디렉토리 가져오기
    """
    # Look for pyproject.toml or setup.py to identify project root
    # pyproject.toml 또는 setup.py를 찾아 프로젝트 루트 식별
    current_path = Path.cwd()
    
    for parent in [current_path] + list(current_path.parents):
        if (parent / 'pyproject.toml').exists() or (parent / 'setup.py').exists():
            return parent
    
    # Fallback to current directory - 현재 디렉토리로 대체
    return current_path

def format_duration(seconds: float) -> str:
    """
    Format duration in human-readable format
    
    Input: Duration in seconds
    Output: Formatted duration string
    
    사람이 읽기 쉬운 형식으로 지속 시간 형식화
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"

def format_size(bytes_size: int) -> str:
    """
    Format file size in human-readable format
    
    Input: Size in bytes
    Output: Formatted size string
    
    사람이 읽기 쉬운 형식으로 파일 크기 형식화
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.1f}{unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.1f}PB"

def print_progress_bar(iteration: int, total: int, prefix: str = '', 
                      suffix: str = '', length: int = 50, fill: str = '█'):
    """
    Print a progress bar
    
    Input: Current iteration, total iterations, optional prefix/suffix/formatting
    
    YAGNI: Simple progress bar, add advanced progress tracking later
    진행 표시줄 출력: 간단한 진행 표시줄, 나중에 고급 진행 추적 추가
    """
    percent = ("{0:.1f}").format(100 * (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + '-' * (length - filled_length)
    
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end='\r')
    
    # Print new line on complete - 완료 시 새 줄 출력
    if iteration == total:
        print()

