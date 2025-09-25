# Hugging Face Hub 통합
# Paper Section: Model sharing and reproducibility infrastructure
# HF Hub을 활용한 모델 저장, 로딩, 공유 시스템

from typing import Optional, Dict, Any, Union
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.modeling_utils import PreTrainedModel
from transformers.configuration_utils import PretrainedConfig
import json

from recbase.models.config import RecBaseConfig
from recbase.models.ar_transformer import RecBaseModel
from recbase.tokenizer.cl_vae import CLVAE


class RecBaseHFConfig(PretrainedConfig):
    """
    Hugging Face 호환 RecBase 설정 클래스
    
    HF Transformers와 호환되는 설정 래퍼
    """
    model_type = "recbase"
    
    def __init__(
        self,
        vocab_size: int = 2048,
        num_levels: int = 4,
        hidden_size: int = 768,
        num_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        max_sequence_length: int = 512,
        dropout_prob: float = 0.1,
        attention_dropout_prob: float = 0.1,
        layer_norm_eps: float = 1e-12,
        initializer_range: float = 0.02,
        use_cache: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        self.vocab_size = vocab_size
        self.num_levels = num_levels
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_sequence_length = max_sequence_length
        self.dropout_prob = dropout_prob
        self.attention_dropout_prob = attention_dropout_prob
        self.layer_norm_eps = layer_norm_eps
        self.initializer_range = initializer_range
        self.use_cache = use_cache
    
    @classmethod
    def from_recbase_config(cls, recbase_config: RecBaseConfig) -> 'RecBaseHFConfig':
        """RecBaseConfig에서 HF 호환 설정으로 변환"""
        return cls(
            vocab_size=recbase_config.vocab_size,
            num_levels=recbase_config.num_levels,
            hidden_size=recbase_config.hidden_size,
            num_layers=recbase_config.num_layers,
            num_attention_heads=recbase_config.num_attention_heads,
            intermediate_size=recbase_config.intermediate_size,
            max_sequence_length=recbase_config.max_sequence_length,
            dropout_prob=recbase_config.dropout_prob,
            attention_dropout_prob=recbase_config.attention_dropout_prob,
            layer_norm_eps=recbase_config.layer_norm_eps,
            initializer_range=recbase_config.initializer_range,
            use_cache=recbase_config.use_cache
        )
    
    def to_recbase_config(self) -> RecBaseConfig:
        """HF 호환 설정에서 RecBaseConfig로 변환"""
        return RecBaseConfig(
            vocab_size=self.vocab_size,
            num_levels=self.num_levels,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            num_attention_heads=self.num_attention_heads,
            intermediate_size=self.intermediate_size,
            max_sequence_length=self.max_sequence_length,
            dropout_prob=self.dropout_prob,
            attention_dropout_prob=self.attention_dropout_prob,
            layer_norm_eps=self.layer_norm_eps,
            initializer_range=self.initializer_range,
            use_cache=self.use_cache
        )


class RecBaseHFModel(PreTrainedModel):
    """
    Hugging Face 호환 RecBase 모델 래퍼
    
    HF Transformers 생태계와 완전히 호환되는 RecBase 모델
    """
    config_class = RecBaseHFConfig
    base_model_prefix = "recbase"
    supports_gradient_checkpointing = True
    
    def __init__(self, config: RecBaseHFConfig):
        super().__init__(config)
        
        # Convert to RecBase config and initialize model
        recbase_config = config.to_recbase_config()
        self.recbase_model = RecBaseModel(recbase_config)
        
        # Initialize weights
        self.post_init()
    
    def forward(
        self,
        concept_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[tuple] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs
    ):
        """HF 표준 forward 인터페이스"""
        return self.recbase_model(
            concept_ids=concept_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache
        )
    
    def _init_weights(self, module):
        """가중치 초기화"""
        if isinstance(module, torch.nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, torch.nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, torch.nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)


class RecBaseHubManager:
    """
    RecBase 모델의 Hugging Face Hub 관리자
    
    모델 업로드, 다운로드, 버전 관리를 위한 통합 인터페이스
    """
    
    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir
    
    def save_model_for_hub(
        self,
        model: RecBaseModel,
        tokenizer: CLVAE,
        output_dir: str,
        model_name: str = "recbase",
        commit_message: str = "Add RecBase model"
    ) -> str:
        """
        RecBase 모델을 HF Hub 형식으로 저장
        
        Args:
            model: 훈련된 RecBase 모델
            tokenizer: 훈련된 CL-VAE 토크나이저
            output_dir: 출력 디렉토리
            model_name: 모델 이름
            commit_message: 커밋 메시지
            
        Returns:
            저장된 모델 디렉토리 경로
        """
        output_path = Path(output_dir) / model_name
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Convert RecBase model to HF compatible format
        hf_config = RecBaseHFConfig.from_recbase_config(model.config)
        hf_model = RecBaseHFModel(hf_config)
        
        # Copy weights
        hf_model.recbase_model.load_state_dict(model.state_dict())
        
        # Save HF model
        hf_model.save_pretrained(str(output_path))
        
        # Save tokenizer separately (as it's not HF compatible)
        tokenizer_path = output_path / "tokenizer"
        tokenizer_path.mkdir(exist_ok=True)
        torch.save(tokenizer.state_dict(), tokenizer_path / "pytorch_model.bin")
        
        # Save tokenizer config
        tokenizer_config = {
            "embedding_dim": tokenizer.embedding_dim,
            "num_levels": tokenizer.num_levels,
            "codebook_size": tokenizer.codebook_size,
            "commitment_weight": tokenizer.commitment_weight,
            "entropy_weight": tokenizer.entropy_weight,
            "text_encoder_name": tokenizer.text_encoder.model_name
        }
        
        with open(tokenizer_path / "config.json", 'w') as f:
            json.dump(tokenizer_config, f, indent=2)
        
        # Create model card
        self._create_model_card(output_path, hf_config, tokenizer_config)
        
        return str(output_path)
    
    def load_model_from_hub(
        self,
        model_name_or_path: str,
        revision: Optional[str] = None,
        trust_remote_code: bool = False
    ) -> tuple[RecBaseModel, CLVAE]:
        """
        HF Hub에서 RecBase 모델 로드
        
        Args:
            model_name_or_path: 모델 이름 또는 경로
            revision: 모델 리비전/브랜치
            trust_remote_code: 원격 코드 신뢰 여부
            
        Returns:
            (RecBase 모델, CL-VAE 토크나이저) 튜플
        """
        # Load HF model
        hf_model = RecBaseHFModel.from_pretrained(
            model_name_or_path,
            revision=revision,
            trust_remote_code=trust_remote_code,
            cache_dir=self.cache_dir
        )
        
        # Extract RecBase model
        recbase_model = hf_model.recbase_model
        
        # Load tokenizer
        tokenizer = self._load_tokenizer_from_hub(model_name_or_path, revision)
        
        return recbase_model, tokenizer
    
    def _load_tokenizer_from_hub(
        self,
        model_name_or_path: str,
        revision: Optional[str] = None
    ) -> CLVAE:
        """Hub에서 토크나이저 로드"""
        from huggingface_hub import hf_hub_download
        
        # Download tokenizer files
        tokenizer_config_path = hf_hub_download(
            repo_id=model_name_or_path,
            filename="tokenizer/config.json",
            revision=revision,
            cache_dir=self.cache_dir
        )
        
        tokenizer_weights_path = hf_hub_download(
            repo_id=model_name_or_path,
            filename="tokenizer/pytorch_model.bin",
            revision=revision,
            cache_dir=self.cache_dir
        )
        
        # Load config
        with open(tokenizer_config_path, 'r') as f:
            tokenizer_config = json.load(f)
        
        # Initialize tokenizer
        tokenizer = CLVAE(
            embedding_dim=tokenizer_config["embedding_dim"],
            num_levels=tokenizer_config["num_levels"],
            codebook_size=tokenizer_config["codebook_size"],
            commitment_weight=tokenizer_config["commitment_weight"],
            entropy_weight=tokenizer_config["entropy_weight"],
            text_encoder_name=tokenizer_config["text_encoder_name"]
        )
        
        # Load weights
        state_dict = torch.load(tokenizer_weights_path, map_location='cpu')
        tokenizer.load_state_dict(state_dict)
        
        return tokenizer
    
    def push_to_hub(
        self,
        model_dir: str,
        repo_id: str,
        private: bool = False,
        commit_message: str = "Upload RecBase model",
        token: Optional[str] = None
    ):
        """
        모델을 HF Hub에 업로드
        
        Args:
            model_dir: 로컬 모델 디렉토리
            repo_id: Hub 저장소 ID (예: "username/recbase-model")
            private: 비공개 저장소 여부
            commit_message: 커밋 메시지
            token: HF 토큰
        """
        from huggingface_hub import HfApi
        
        api = HfApi(token=token)
        
        # Create repository if it doesn't exist
        try:
            api.create_repo(
                repo_id=repo_id,
                private=private,
                exist_ok=True
            )
        except Exception as e:
            print(f"Repository creation failed (might already exist): {e}")
        
        # Upload files
        api.upload_folder(
            folder_path=model_dir,
            repo_id=repo_id,
            commit_message=commit_message
        )
        
        print(f"Model uploaded successfully to: https://huggingface.co/{repo_id}")
    
    def _create_model_card(
        self,
        output_path: Path,
        model_config: RecBaseHFConfig,
        tokenizer_config: Dict[str, Any]
    ):
        """모델 카드 생성"""
        model_card_content = f"""---
language: en
license: apache-2.0
library_name: recbase
tags:
- recommendation
- zero-shot
- generative
- transformer
---

# RecBase: Generative Foundation Model for Zero-Shot Recommendation

This model implements RecBase, a generative foundation model for zero-shot recommendation as described in the paper.

## Model Details

- **Model Type**: Autoregressive Transformer for Recommendation
- **Architecture**: Decoder-only transformer with hierarchical concept ID embeddings
- **Hidden Size**: {model_config.hidden_size}
- **Layers**: {model_config.num_layers}
- **Attention Heads**: {model_config.num_attention_heads}
- **Vocabulary Size**: {model_config.vocab_size}
- **Max Sequence Length**: {model_config.max_sequence_length}

## Tokenizer Details

- **Type**: CL-VAE (Curriculum Learning VAE)
- **Embedding Dimension**: {tokenizer_config['embedding_dim']}
- **Quantization Levels**: {tokenizer_config['num_levels']}
- **Codebook Size**: {tokenizer_config['codebook_size']}
- **Text Encoder**: {tokenizer_config['text_encoder_name']}

## Usage

```python
from recbase.models.hf_hub_integration import RecBaseHubManager

# Load model
hub_manager = RecBaseHubManager()
model, tokenizer = hub_manager.load_model_from_hub("your-username/recbase-model")

# Use for recommendation
texts = ["[MOVIES] [DRAMA] The Shawshank Redemption [SEP] Prison drama about hope"]
concept_ids = tokenizer.tokenize(texts)
outputs = model(concept_ids)
```

## Training Data

This model was trained on recommendation datasets with unified text representations.

## Limitations

- Designed for zero-shot recommendation tasks
- Requires specific text formatting for optimal performance
- May not generalize well to domains very different from training data

## Citation

```bibtex
@article{{recbase2025,
  title={{RecBase: Generative Foundation Model for Zero-Shot Recommendation}},
  author={{[Authors]}},
  journal={{[Journal]}},
  year={{2025}}
}}
```
"""
        
        with open(output_path / "README.md", 'w') as f:
            f.write(model_card_content)


# Register RecBase configuration and model with transformers
def register_recbase_with_transformers():
    """RecBase를 transformers 라이브러리에 등록"""
    try:
        from transformers import AutoConfig, AutoModel
        
        AutoConfig.register("recbase", RecBaseHFConfig)
        AutoModel.register(RecBaseHFConfig, RecBaseHFModel)
        
        print("RecBase registered with transformers library")
    except Exception as e:
        print(f"Failed to register RecBase with transformers: {e}")


# Auto-register on import
register_recbase_with_transformers()
