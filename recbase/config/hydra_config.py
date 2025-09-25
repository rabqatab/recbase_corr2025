# Hydra 기반 설정 관리 시스템
# Paper Section: Configuration Management Infrastructure
# Hydra를 활용한 체계적이고 유연한 설정 관리

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from omegaconf import MISSING
import hydra
from hydra.core.config_store import ConfigStore


@dataclass
class TokenizerConfig:
    """
    CL-VAE 토크나이저 설정
    
    Paper Reference: Section 3.2 + Algorithm 1 hyperparameters
    """
    # Model architecture
    embedding_dim: int = 384
    num_levels: int = 4
    codebook_size: int = 2048
    commitment_weight: float = 0.25
    entropy_weight: float = 0.1
    
    # Text encoder
    text_encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_text_length: int = 512
    freeze_encoder: bool = True
    
    # Training
    num_epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    gradient_clip_norm: float = 1.0
    
    # Curriculum learning
    curriculum_patience: int = 5
    curriculum_threshold: float = 0.01
    min_epochs_per_level: int = 10
    
    # Advanced options
    use_scheduler: bool = False
    early_stopping_patience: int = 10
    log_every_n_steps: int = 50
    val_check_interval: float = 1.0


@dataclass
class ARModelConfig:
    """
    자동회귀 모델 설정
    
    Paper Reference: Section 3.3 architecture parameters
    """
    # Model architecture
    hidden_size: int = 768
    num_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    max_sequence_length: int = 512
    
    # Regularization
    dropout_prob: float = 0.1
    attention_dropout_prob: float = 0.1
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    
    # Training
    num_epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    gradient_clip_norm: float = 1.0
    
    # Advanced options
    use_scheduler: bool = False
    early_stopping_patience: int = 10
    log_every_n_steps: int = 50
    val_check_interval: float = 1.0


@dataclass
class EvaluationConfig:
    """
    평가 설정
    
    Paper Reference: Section 4.1 evaluation setup
    """
    # Metrics
    k_values: List[int] = field(default_factory=lambda: [1, 5, 10, 20])
    
    # Evaluation setup
    batch_size: int = 32
    num_candidates: int = 100
    negative_sampling_ratio: int = 99
    sampling_strategy: str = "random"
    
    # Performance measurement
    measure_latency: bool = True
    latency_warmup_runs: int = 5
    latency_measure_runs: int = 10
    measure_memory: bool = True


@dataclass
class DataConfig:
    """
    데이터 처리 설정
    
    Paper Reference: Section 2 + 3.2 data preprocessing
    """
    # Dataset
    dataset_name: str = MISSING
    raw_data_dir: str = "./data/raw"
    processed_data_dir: str = "./data/processed"
    hf_cache_dir: str = "./data/hf_cache"
    
    # Preprocessing
    max_sequence_length: int = 50
    min_interactions: int = 5
    text_max_length: int = 512
    category_separator: str = "[SEP]"
    title_description_separator: str = "[SEP]"
    
    # Splits
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    split_seed: int = 42
    
    # Data loading
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class ExperimentConfig:
    """
    실험 추적 설정
    """
    # Experiment tracking
    use_wandb: bool = False
    wandb_project: str = "recbase"
    wandb_entity: Optional[str] = None
    experiment_name: Optional[str] = None
    
    # Logging
    log_level: str = "INFO"
    save_logs: bool = True
    logs_dir: str = "./logs"
    
    # Reproducibility
    seed: int = 42
    deterministic: bool = True


@dataclass
class RecBaseConfig:
    """
    RecBase 전체 설정
    
    모든 하위 설정을 통합한 메인 설정 클래스
    """
    # Sub-configurations
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    ar_model: ARModelConfig = field(default_factory=ARModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    
    # Output directories
    output_dir: str = "./outputs"
    models_dir: str = "./models"
    results_dir: str = "./results"
    
    # Pipeline control
    skip_fetch: bool = False
    skip_preprocess: bool = False
    skip_train_tokenizer: bool = False
    skip_train_ar: bool = False
    skip_evaluate: bool = False


# Preset configurations for different model sizes
@dataclass
class RecBaseSmallConfig(RecBaseConfig):
    """RecBase-0.3B 설정"""
    
    def __post_init__(self):
        super().__post_init__()
        # Override AR model for small configuration
        self.ar_model.hidden_size = 512
        self.ar_model.num_layers = 8
        self.ar_model.num_attention_heads = 8
        self.ar_model.intermediate_size = 2048


@dataclass
class RecBaseLargeConfig(RecBaseConfig):
    """RecBase-1.5B 설정"""
    
    def __post_init__(self):
        super().__post_init__()
        # Override AR model for large configuration
        self.ar_model.hidden_size = 1024
        self.ar_model.num_layers = 24
        self.ar_model.num_attention_heads = 16
        self.ar_model.intermediate_size = 4096


# Register configurations with Hydra
def register_configs():
    """Hydra ConfigStore에 설정들을 등록"""
    cs = ConfigStore.instance()
    
    # Main configurations
    cs.store(name="base_config", node=RecBaseConfig)
    cs.store(name="small_config", node=RecBaseSmallConfig)
    cs.store(name="large_config", node=RecBaseLargeConfig)
    
    # Sub-configurations
    cs.store(group="data", name="base", node=DataConfig)
    cs.store(group="tokenizer", name="base", node=TokenizerConfig)
    cs.store(group="ar_model", name="base", node=ARModelConfig)
    cs.store(group="evaluation", name="base", node=EvaluationConfig)
    cs.store(group="experiment", name="base", node=ExperimentConfig)


# Configuration utilities
def get_config_from_file(config_path: str) -> RecBaseConfig:
    """YAML 파일에서 설정 로드"""
    from omegaconf import OmegaConf
    
    yaml_config = OmegaConf.load(config_path)
    return OmegaConf.structured(RecBaseConfig(**yaml_config))


def save_config_to_file(config: RecBaseConfig, output_path: str):
    """설정을 YAML 파일로 저장"""
    from omegaconf import OmegaConf
    
    config_dict = OmegaConf.structured(config)
    with open(output_path, 'w') as f:
        OmegaConf.save(config_dict, f)


def merge_configs(base_config: RecBaseConfig, override_config: Dict[str, Any]) -> RecBaseConfig:
    """기본 설정에 오버라이드 설정을 병합"""
    from omegaconf import OmegaConf
    
    base_dict = OmegaConf.structured(base_config)
    override_dict = OmegaConf.create(override_config)
    
    merged = OmegaConf.merge(base_dict, override_dict)
    return OmegaConf.to_object(merged)


def validate_config(config: RecBaseConfig) -> List[str]:
    """설정 검증 및 오류 메시지 반환"""
    errors = []
    
    # Data validation
    if config.data.train_ratio + config.data.val_ratio + config.data.test_ratio != 1.0:
        errors.append("Data split ratios must sum to 1.0")
    
    if config.data.max_sequence_length <= 0:
        errors.append("max_sequence_length must be positive")
    
    # Tokenizer validation
    if config.tokenizer.num_levels <= 0:
        errors.append("num_levels must be positive")
    
    if config.tokenizer.codebook_size <= 0:
        errors.append("codebook_size must be positive")
    
    # AR model validation
    if config.ar_model.hidden_size % config.ar_model.num_attention_heads != 0:
        errors.append("hidden_size must be divisible by num_attention_heads")
    
    if config.ar_model.num_layers <= 0:
        errors.append("num_layers must be positive")
    
    # Evaluation validation
    if not config.evaluation.k_values:
        errors.append("k_values cannot be empty")
    
    if any(k <= 0 for k in config.evaluation.k_values):
        errors.append("All k_values must be positive")
    
    return errors


# Initialize config store
register_configs()
