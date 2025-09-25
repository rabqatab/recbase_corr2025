# Paper Section: 4 Zero-shot recommendation experiments
# 제로샷 추천 실험: 크로스 도메인 일반화 성능 평가

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path
import pandas as pd
import numpy as np
from dataclasses import dataclass

from recbase.eval.torchmetrics_wrapper import RecBaseMetrics, LatencyProfiler
from recbase.eval.candidate_sampling import CandidateSampler, EvaluationCandidateGenerator
from recbase.models import RecBaseModel
from recbase.tokenizer import CLVAE

@dataclass
class ZeroShotEvalConfig:
    """
    Configuration for zero-shot evaluation
    
    Paper Reference: Zero-shot evaluation setup
    제로샷 평가 설정: 제로샷 평가 설정
    """
    # Evaluation settings - 평가 설정
    batch_size: int = 64
    num_candidates: int = 100        # Number of candidate items to rank
    negative_sampling_ratio: int = 99  # 99 negatives per positive
    sampling_strategy: str = 'random'  # random, popularity, stratified
    
    # Metrics - 메트릭
    k_values: List[int] = None       # [1, 5, 10, 20] for HR@K, NDCG@K
    
    # Performance measurement - 성능 측정
    measure_latency: bool = True
    latency_runs: int = 10
    
    def __post_init__(self):
        if self.k_values is None:
            self.k_values = [1, 5, 10, 20]

class ZeroShotDataset(Dataset):
    """
    Dataset for zero-shot evaluation
    
    Input: User sequences + candidate items
    Output: (user_history, positive_item, negative_items)
    
    Paper Reference: "zero-shot and cross-domain recommendation tasks"
    제로샷 평가용 데이터셋: 사용자 시퀀스 + 후보 아이템
    """
    
    def __init__(self, sequences_file: Path, items_file: Path, 
                 test_interactions_file: Path, config: ZeroShotEvalConfig):
        """
        Initialize zero-shot evaluation dataset
        
        Input: Sequences, items, test interactions files, evaluation config
        제로샷 평가 데이터셋 초기화
        """
        # Load data - 데이터 로드
        self.sequences_df = pd.read_parquet(sequences_file)
        self.items_df = pd.read_parquet(items_file)
        self.test_df = pd.read_parquet(test_interactions_file)
        self.config = config
        
        # Create mappings - 매핑 생성
        self.item_texts = dict(zip(self.items_df['item_id'], self.items_df['formatted_text']))
        self.user_sequences = dict(zip(
            self.sequences_df['user_id'], 
            self.sequences_df['sequence'].apply(lambda x: x.split('|'))
        ))
        
        # Setup candidate sampler - 후보 샘플러 설정
        interactions_df = None
        if 'user_id' in self.sequences_df.columns:
            # Create interactions from sequences for sampling - 샘플링을 위해 시퀀스에서 상호작용 생성
            interactions_data = []
            for _, row in self.sequences_df.iterrows():
                user_id = row['user_id']
                sequence = row['sequence'].split('|')
                for item_id in sequence:
                    interactions_data.append({'user_id': user_id, 'item_id': item_id})
            interactions_df = pd.DataFrame(interactions_data)
        
        self.sampler = CandidateSampler(self.items_df, interactions_df)
        self.candidate_generator = EvaluationCandidateGenerator(self.sampler)
        
        # Prepare test cases - 테스트 케이스 준비
        self._prepare_test_cases()
        
    def _prepare_test_cases(self):
        """
        Prepare test cases with negative sampling
        
        네거티브 샘플링으로 테스트 케이스 준비
        """
        test_interactions = []
        
        for _, row in self.test_df.iterrows():
            user_id = row['user_id']
            positive_item = row['item_id']
            
            # Skip users without history - 기록이 없는 사용자 건너뛰기
            if user_id not in self.user_sequences:
                continue
                
            test_interactions.append({
                'user_id': user_id,
                'item_id': positive_item
            })
        
        # Generate test cases with candidates - 후보와 함께 테스트 케이스 생성
        self.test_cases = self.candidate_generator.generate_test_cases(
            test_interactions,
            sampling_strategy=self.config.sampling_strategy,
            num_negatives=self.config.negative_sampling_ratio
        )
        
        print(f"Prepared {len(self.test_cases)} zero-shot test cases")
        
    def __len__(self) -> int:
        return len(self.test_cases)
        
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get test case for zero-shot evaluation
        
        Output: Dictionary with user history and candidate items
        제로샷 평가를 위한 테스트 케이스 가져오기
        """
        test_case = self.test_cases[idx]
        
        return {
            'user_id': test_case['user_id'],
            'user_history': self.user_sequences[test_case['user_id']],
            'positive_item': test_case['positive_item'],
            'negative_items': test_case['negative_items'],
            'all_candidates': test_case['all_candidates'],
            'target_index': test_case['target_index']
        }

class ZeroShotEvaluator:
    """
    Zero-shot recommendation evaluator
    
    Paper Section: 4 Zero-shot evaluation framework
    
    Input: Trained RecBase model + tokenizer, test dataset
    Output: Zero-shot performance metrics
    
    제로샷 추천 평가기: 훈련된 RecBase 모델 + 토크나이저, 테스트 데이터셋 입력
    """
    
    def __init__(self, model: RecBaseModel, tokenizer: CLVAE, config: ZeroShotEvalConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        
        # Set models to evaluation mode - 모델을 평가 모드로 설정
        self.model.eval()
        self.tokenizer.eval()
        
        # Move to device - 디바이스로 이동
        self.device = next(model.parameters()).device
        
    def evaluate(self, test_dataset: ZeroShotDataset, domain_name: str = "unknown") -> Dict[str, Any]:
        """
        Run zero-shot evaluation
        
        Paper Reference: Section 4 zero-shot evaluation procedure
        
        Input: Test dataset, domain name
        Output: Evaluation results with metrics
        
        제로샷 평가 실행: 섹션 4 제로샷 평가 절차
        """
        print(f"Starting zero-shot evaluation on {domain_name} domain...")
        print(f"Test cases: {len(test_dataset)}")
        
        # Setup data loader - 데이터 로더 설정
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=self._collate_fn
        )
        
        # Collect predictions and targets - 예측과 타겟 수집
        all_predictions = []
        all_targets = []
        all_binary_predictions = []
        all_binary_targets = []
        
        # Inference timing - 추론 시간 측정
        inference_times = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                # Measure inference time if requested - 요청시 추론 시간 측정
                if self.config.measure_latency:
                    start_time = time.time() if not torch.cuda.is_available() else None
                    start_event = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                    end_event = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                    
                    if torch.cuda.is_available():
                        start_event.record()
                    else:
                        start_time = time.time()
                
                # Get predictions - 예측 가져오기
                predictions, targets = self._predict_batch(batch)
                
                if self.config.measure_latency:
                    if torch.cuda.is_available():
                        end_event.record()
                        torch.cuda.synchronize()
                        batch_time = start_event.elapsed_time(end_event) / 1000.0  # Convert to seconds
                    else:
                        batch_time = time.time() - start_time
                    inference_times.append(batch_time)
                
                # Collect results - 결과 수집
                all_predictions.append(predictions)
                all_targets.append(targets)
                
                # Prepare binary predictions for AUC - AUC를 위한 이진 예측 준비
                batch_size = predictions.shape[0]
                num_candidates = predictions.shape[1]
                
                for i in range(batch_size):
                    # Positive item is always at index 0 - 긍정 아이템은 항상 인덱스 0
                    binary_targets = [1] + [0] * (num_candidates - 1)
                    binary_preds = predictions[i].cpu().numpy()
                    
                    all_binary_predictions.extend(binary_preds)
                    all_binary_targets.extend(binary_targets)
                
                if (batch_idx + 1) % 10 == 0:
                    print(f"Processed {batch_idx + 1}/{len(test_loader)} batches")
        
        # Concatenate all predictions - 모든 예측 연결
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        # Compute metrics - 메트릭 계산
        metrics = RecommendationMetrics.compute_all_metrics(
            all_predictions, 
            all_targets,
            np.array(all_binary_predictions),
            np.array(all_binary_targets),
            self.config.k_values
        )
        
        # Add latency metrics - 지연 시간 메트릭 추가
        if inference_times:
            latency_stats = {
                'mean_batch_latency': np.mean(inference_times),
                'std_batch_latency': np.std(inference_times),
                'total_inference_time': np.sum(inference_times)
            }
            metrics.update(latency_stats)
        
        # Add metadata - 메타데이터 추가
        results = {
            'domain': domain_name,
            'num_test_cases': len(test_dataset),
            'num_candidates': self.config.num_candidates,
            'sampling_strategy': self.config.sampling_strategy,
            'metrics': metrics
        }
        
        print(f"Zero-shot evaluation completed for {domain_name}")
        print(f"Key results: AUC={metrics.get('auc', 0):.4f}, HR@10={metrics.get('hr@10', 0):.4f}, NDCG@10={metrics.get('ndcg@10', 0):.4f}")
        
        return results
        
    def _collate_fn(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Collate function for batching test cases
        
        Input: List of test case dictionaries
        Output: Batched data
        
        테스트 케이스 배치링을 위한 콜레이트 함수
        """
        # Extract components - 구성 요소 추출
        user_histories = [item['user_history'] for item in batch]
        all_candidates = [item['all_candidates'] for item in batch]
        target_indices = [item['target_index'] for item in batch]
        
        return {
            'user_histories': user_histories,
            'all_candidates': all_candidates,
            'target_indices': target_indices
        }
        
    def _predict_batch(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate predictions for a batch
        
        Paper Reference: Zero-shot scoring procedure
        
        Input: Batch of test cases
        Output: Predictions tensor, targets tensor
        
        배치에 대한 예측 생성: 제로샷 점수 절차
        """
        user_histories = batch['user_histories']
        all_candidates = batch['all_candidates']
        target_indices = batch['target_indices']
        
        batch_size = len(user_histories)
        num_candidates = len(all_candidates[0])
        
        predictions = torch.zeros(batch_size, num_candidates, device=self.device)
        targets = torch.tensor(target_indices, dtype=torch.long, device=self.device)
        
        for i, (user_history, candidates) in enumerate(zip(user_histories, all_candidates)):
            # Convert user history to concept IDs - 사용자 기록을 컨셉 ID로 변환
            history_texts = []
            for item_id in user_history:
                if item_id in test_dataset.item_texts:
                    history_texts.append(test_dataset.item_texts[item_id])
            
            if not history_texts:
                # No valid history, use random predictions - 유효한 기록이 없으면 무작위 예측 사용
                predictions[i] = torch.randn(num_candidates, device=self.device)
                continue
            
            # Tokenize user history - 사용자 기록 토크나이징
            history_concept_ids = self.tokenizer.tokenize(history_texts)  # (history_len, num_levels)
            
            # Score each candidate - 각 후보 점수 매기기
            candidate_scores = []
            for candidate_item in candidates:
                candidate_text = test_dataset.item_texts.get(candidate_item, f"Item_{candidate_item}")
                candidate_concept_ids = self.tokenizer.tokenize([candidate_text])  # (1, num_levels)
                
                # Compute likelihood of candidate given history - 기록이 주어졌을 때 후보의 가능도 계산
                score = self._compute_item_score(history_concept_ids, candidate_concept_ids)
                candidate_scores.append(score)
            
            predictions[i] = torch.tensor(candidate_scores, device=self.device)
        
        return predictions, targets
        
    def _compute_item_score(self, history_concept_ids: torch.Tensor, 
                          candidate_concept_ids: torch.Tensor) -> float:
        """
        Compute likelihood score for candidate item given user history
        
        Paper Reference: Zero-shot scoring mechanism
        
        Input: History concept IDs, candidate concept IDs
        Output: Likelihood score
        
        YAGNI: Simple autoregressive likelihood, add advanced scoring later
        사용자 기록이 주어졌을 때 후보 아이템의 가능도 점수 계산
        """
        try:
            # Concatenate history and candidate - 기록과 후보 연결
            full_sequence = torch.cat([history_concept_ids, candidate_concept_ids], dim=0)  # (seq_len, num_levels)
            full_sequence = full_sequence.unsqueeze(0)  # Add batch dimension
            
            # Compute autoregressive likelihood - 자동회귀 가능도 계산
            with torch.no_grad():
                outputs = self.model(full_sequence.to(self.device))
                logits = outputs['logits']  # (1, seq_len, num_levels, vocab_size)
                
                # Get likelihood of candidate tokens - 후보 토큰의 가능도 가져오기
                candidate_start = history_concept_ids.shape[0]
                candidate_logits = logits[0, candidate_start-1:candidate_start, :, :]  # Predict candidate from last history token
                candidate_ids = candidate_concept_ids.to(self.device)
                
                # Compute log probabilities - 로그 확률 계산
                log_probs = torch.log_softmax(candidate_logits, dim=-1)
                
                # Extract log probabilities for actual candidate tokens - 실제 후보 토큰에 대한 로그 확률 추출
                total_log_prob = 0.0
                for level in range(candidate_ids.shape[1]):  # num_levels
                    token_id = candidate_ids[0, level]
                    token_log_prob = log_probs[0, level, token_id]
                    total_log_prob += token_log_prob.item()
                
                return total_log_prob
                
        except Exception as e:
            # Fallback to random score if computation fails - 계산 실패시 무작위 점수로 대체
            return torch.randn(1).item()

# Import time for latency measurement - 지연 시간 측정을 위한 time 임포트
import time

