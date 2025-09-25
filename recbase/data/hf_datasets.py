# Hugging Face Datasets 기반 데이터셋 관리
# Paper Section: Section 2 (Data Collection) + 3.2 (Unified Feature Representation Space)
# HF Datasets를 활용한 표준화된 데이터셋 관리 및 처리

from datasets import Dataset, DatasetDict, load_dataset
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import pandas as pd
import json
from dataclasses import asdict

from recbase.data.schema import InteractionRecord, ItemRecord


class HFDatasetManager:
    """
    Hugging Face Datasets를 활용한 RecBase 데이터셋 관리자
    
    Paper Reference: Unified data representation and efficient processing
    통합된 데이터 표현과 효율적인 처리를 위한 HF Datasets 활용
    """
    
    def __init__(self, cache_dir: str = "./data/hf_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def load_from_recbase_format(self, 
                                data_dir: str, 
                                dataset_name: str) -> DatasetDict:
        """
        RecBase 형식의 전처리된 데이터를 HF Dataset으로 로드
        
        Args:
            data_dir: 전처리된 데이터 디렉토리
            dataset_name: 데이터셋 이름
            
        Returns:
            train/validation/test splits를 포함한 DatasetDict
        """
        data_path = Path(data_dir)
        
        # Load preprocessed files
        interactions_file = data_path / f"{dataset_name}_interactions.parquet"
        items_file = data_path / f"{dataset_name}_items.parquet"
        sequences_file = data_path / f"{dataset_name}_sequences.parquet"
        
        if not all([f.exists() for f in [interactions_file, items_file, sequences_file]]):
            raise FileNotFoundError(f"Preprocessed files not found in {data_path}")
        
        # Load with Polars first (더 빠름), then convert to pandas for HF
        try:
            import polars as pl
            
            interactions_pl = pl.read_parquet(interactions_file)
            items_pl = pl.read_parquet(items_file)
            sequences_pl = pl.read_parquet(sequences_file)
            
            # Convert to pandas for HF Datasets compatibility
            interactions_df = interactions_pl.to_pandas()
            items_df = items_pl.to_pandas()
            sequences_df = sequences_pl.to_pandas()
            
            print("🚀 Polars로 고속 로딩 후 HF Datasets로 변환 완료")
            
        except ImportError:
            # Fallback to pandas if Polars not available
            interactions_df = pd.read_parquet(interactions_file)
            items_df = pd.read_parquet(items_file)
            sequences_df = pd.read_parquet(sequences_file)
            
            print("📊 Pandas로 로딩 (Polars 미설치)")
        
        # Convert to HF Dataset
        datasets = DatasetDict({
            'interactions': Dataset.from_pandas(interactions_df),
            'items': Dataset.from_pandas(items_df),
            'sequences': Dataset.from_pandas(sequences_df)
        })
        
        return datasets
    
    def create_training_splits(self, 
                             sequences_dataset: Dataset,
                             split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
                             seed: int = 42) -> DatasetDict:
        """
        시퀀스 데이터를 train/validation/test로 분할
        
        Args:
            sequences_dataset: 사용자 시퀀스 데이터셋
            split_ratios: (train, val, test) 비율
            seed: 랜덤 시드
            
        Returns:
            분할된 DatasetDict
        """
        # Shuffle dataset
        shuffled = sequences_dataset.shuffle(seed=seed)
        
        # Calculate split sizes
        total_size = len(shuffled)
        train_size = int(total_size * split_ratios[0])
        val_size = int(total_size * split_ratios[1])
        
        # Create splits
        train_dataset = shuffled.select(range(train_size))
        val_dataset = shuffled.select(range(train_size, train_size + val_size))
        test_dataset = shuffled.select(range(train_size + val_size, total_size))
        
        return DatasetDict({
            'train': train_dataset,
            'validation': val_dataset,
            'test': test_dataset
        })
    
    def prepare_tokenizer_dataset(self, 
                                items_dataset: Dataset,
                                text_column: str = 'formatted_text') -> Dataset:
        """
        토크나이저 훈련을 위한 텍스트 데이터셋 준비
        
        Args:
            items_dataset: 아이템 메타데이터 데이터셋
            text_column: 텍스트가 포함된 컬럼명
            
        Returns:
            토크나이저 훈련용 데이터셋
        """
        def extract_text(examples):
            return {'text': examples[text_column]}
        
        # Extract text column and filter out empty texts
        text_dataset = items_dataset.map(extract_text, remove_columns=items_dataset.column_names)
        text_dataset = text_dataset.filter(lambda x: x['text'] is not None and len(x['text'].strip()) > 0)
        
        return text_dataset
    
    def prepare_ar_dataset(self, 
                          sequences_dataset: Dataset,
                          items_dataset: Dataset,
                          tokenizer_path: str,
                          max_sequence_length: int = 256) -> Dataset:
        """
        자동회귀 모델 훈련을 위한 시퀀스 데이터셋 준비
        
        Args:
            sequences_dataset: 사용자 시퀀스 데이터셋
            items_dataset: 아이템 메타데이터 데이터셋
            tokenizer_path: 훈련된 토크나이저 경로
            max_sequence_length: 최대 시퀀스 길이
            
        Returns:
            AR 훈련용 데이터셋
        """
        # Load tokenizer
        from recbase.tokenizer import CLVAE
        tokenizer = CLVAE.load_from_checkpoint(tokenizer_path)
        
        # Create item_id to text mapping
        item_texts = {row['item_id']: row['formatted_text'] 
                     for row in items_dataset}
        
        def tokenize_sequences(examples):
            """시퀀스를 concept ID로 토크나이징"""
            batch_concept_ids = []
            batch_attention_masks = []
            batch_labels = []
            
            for sequence_str in examples['sequence']:
                # Parse sequence (assuming comma-separated item IDs)
                item_ids = sequence_str.split(',')
                
                # Get texts for items
                texts = []
                for item_id in item_ids:
                    if item_id in item_texts:
                        texts.append(item_texts[item_id])
                
                if len(texts) == 0:
                    continue
                
                # Tokenize to concept IDs
                concept_ids = tokenizer.tokenize(texts)  # (seq_len, num_levels)
                
                # Truncate or pad to max_sequence_length
                seq_len = concept_ids.shape[0]
                if seq_len > max_sequence_length:
                    concept_ids = concept_ids[:max_sequence_length]
                    attention_mask = [1] * max_sequence_length
                else:
                    # Pad with zeros
                    pad_length = max_sequence_length - seq_len
                    concept_ids = torch.cat([
                        concept_ids,
                        torch.zeros(pad_length, concept_ids.shape[1], dtype=concept_ids.dtype)
                    ])
                    attention_mask = [1] * seq_len + [0] * pad_length
                
                # Create labels (shifted input for autoregressive training)
                labels = concept_ids.clone()
                labels[torch.tensor(attention_mask) == 0] = -100  # Ignore padding in loss
                
                batch_concept_ids.append(concept_ids.tolist())
                batch_attention_masks.append(attention_mask)
                batch_labels.append(labels.tolist())
            
            return {
                'concept_ids': batch_concept_ids,
                'attention_mask': batch_attention_masks,
                'labels': batch_labels
            }
        
        # Apply tokenization
        ar_dataset = sequences_dataset.map(
            tokenize_sequences,
            batched=True,
            remove_columns=sequences_dataset.column_names
        )
        
        # Filter out empty sequences
        ar_dataset = ar_dataset.filter(lambda x: len(x['concept_ids']) > 0)
        
        return ar_dataset
    
    def save_dataset(self, dataset: DatasetDict, output_dir: str, dataset_name: str):
        """
        데이터셋을 디스크에 저장
        
        Args:
            dataset: 저장할 DatasetDict
            output_dir: 출력 디렉토리
            dataset_name: 데이터셋 이름
        """
        output_path = Path(output_dir) / dataset_name
        dataset.save_to_disk(str(output_path))
    
    def load_dataset(self, dataset_path: str) -> DatasetDict:
        """
        저장된 데이터셋 로드
        
        Args:
            dataset_path: 데이터셋 경로
            
        Returns:
            로드된 DatasetDict
        """
        from datasets import load_from_disk
        return load_from_disk(dataset_path)
    
    def get_dataset_info(self, dataset: DatasetDict) -> Dict[str, Any]:
        """
        데이터셋 정보 반환
        
        Args:
            dataset: 분석할 DatasetDict
            
        Returns:
            데이터셋 통계 정보
        """
        info = {}
        
        for split_name, split_dataset in dataset.items():
            info[split_name] = {
                'num_examples': len(split_dataset),
                'features': list(split_dataset.features.keys()),
                'feature_types': {k: str(v) for k, v in split_dataset.features.items()}
            }
        
        return info
    
    def create_dataloaders(self, 
                          dataset: Dataset,
                          batch_size: int = 32,
                          shuffle: bool = True,
                          num_workers: int = 4) -> 'torch.utils.data.DataLoader':
        """
        PyTorch DataLoader 생성
        
        Args:
            dataset: HF Dataset
            batch_size: 배치 크기
            shuffle: 셔플 여부
            num_workers: 워커 프로세스 수
            
        Returns:
            PyTorch DataLoader
        """
        # Set format for PyTorch
        dataset.set_format(type='torch')
        
        from torch.utils.data import DataLoader
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=self._collate_fn
        )
    
    def _collate_fn(self, batch):
        """사용자 정의 collate function"""
        import torch
        
        # Handle different data types
        if isinstance(batch[0], dict):
            # Dictionary batch
            collated = {}
            for key in batch[0].keys():
                values = [item[key] for item in batch]
                if isinstance(values[0], (list, tuple)):
                    collated[key] = torch.tensor(values)
                else:
                    collated[key] = values
            return collated
        else:
            # Simple tensor batch
            return torch.stack(batch)


class HFDatasetIntegration:
    """
    기존 RecBase 데이터 파이프라인과 HF Datasets 통합
    """
    
    def __init__(self, cache_dir: str = "./data/hf_cache"):
        self.hf_manager = HFDatasetManager(cache_dir)
    
    def convert_recbase_to_hf(self, 
                             recbase_data_dir: str, 
                             dataset_name: str,
                             output_dir: str) -> str:
        """
        RecBase 형식 데이터를 HF Dataset으로 변환하여 저장
        
        Returns:
            저장된 데이터셋 경로
        """
        # Load RecBase format data
        datasets = self.hf_manager.load_from_recbase_format(recbase_data_dir, dataset_name)
        
        # Save as HF Dataset
        self.hf_manager.save_dataset(datasets, output_dir, dataset_name)
        
        return str(Path(output_dir) / dataset_name)
    
    def prepare_training_data(self, 
                            hf_dataset_path: str,
                            tokenizer_path: Optional[str] = None) -> Dict[str, Any]:
        """
        훈련을 위한 모든 데이터셋 준비
        
        Returns:
            훈련 데이터셋들과 DataLoader들
        """
        # Load HF dataset
        datasets = self.hf_manager.load_dataset(hf_dataset_path)
        
        # Prepare tokenizer training data
        tokenizer_dataset = self.hf_manager.prepare_tokenizer_dataset(datasets['items'])
        
        # Create splits for sequences
        sequence_splits = self.hf_manager.create_training_splits(datasets['sequences'])
        
        result = {
            'tokenizer_dataset': tokenizer_dataset,
            'sequence_splits': sequence_splits,
            'items_dataset': datasets['items'],
            'interactions_dataset': datasets['interactions']
        }
        
        # If tokenizer is available, prepare AR dataset
        if tokenizer_path and Path(tokenizer_path).exists():
            ar_train_dataset = self.hf_manager.prepare_ar_dataset(
                sequence_splits['train'], 
                datasets['items'], 
                tokenizer_path
            )
            ar_val_dataset = self.hf_manager.prepare_ar_dataset(
                sequence_splits['validation'], 
                datasets['items'], 
                tokenizer_path
            )
            
            result.update({
                'ar_train_dataset': ar_train_dataset,
                'ar_val_dataset': ar_val_dataset
            })
        
        return result
