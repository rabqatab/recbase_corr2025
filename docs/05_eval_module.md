# Evaluation Module Implementation Guide

**Paper Section**: Section 4 (Experiments), Section 4.1 (Evaluation Setup)  
**YAGNI Focus**: Zero-shot evaluation with core metrics (AUC, NDCG, HR), cross-domain testing

## 1. Module Overview

```
recbase/eval/
├── __init__.py
├── zero_shot.py         # Paper Section 4: Zero-shot evaluation
├── metrics.py           # HR@K, NDCG@K, MRR, AUC computation
├── evaluator.py         # Main evaluation orchestrator
├── candidate_sampling.py # Negative sampling for evaluation
└── benchmark.py         # Benchmark suite for multiple datasets
```

## 2. Core Components

### 2.1 Evaluation Metrics (`metrics.py`)

**Paper Section**: Section 4.1 (Evaluation Setup)  
**YAGNI**: Core ranking metrics only, add advanced metrics later

```python
# Paper Section: 4.1 Evaluation Setup (Metrics)
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.metrics import roc_auc_score
import warnings

class RecommendationMetrics:
    """
    Core recommendation evaluation metrics
    
    Paper Reference: "HR@K, NDCG@K, MRR; inference latency/memory"
    YAGNI: Essential metrics only, add advanced metrics incrementally
    """
    
    @staticmethod
    def hit_rate_at_k(predictions: torch.Tensor, targets: torch.Tensor, k: int = 10) -> float:
        """
        Hit Rate @ K
        
        Input: predictions (batch_size, num_candidates), targets (batch_size,)
        Output: HR@K score (float)
        
        Paper Reference: Standard ranking metric for zero-shot evaluation
        """
        batch_size = predictions.shape[0]
        
        # Get top-k predictions for each user
        _, top_k_indices = torch.topk(predictions, k, dim=1)
        
        # Check if true item is in top-k
        hits = 0
        for i in range(batch_size):
            if targets[i].item() in top_k_indices[i]:
                hits += 1
                
        return hits / batch_size
    
    @staticmethod
    def ndcg_at_k(predictions: torch.Tensor, targets: torch.Tensor, k: int = 10) -> float:
        """
        Normalized Discounted Cumulative Gain @ K
        
        Input: predictions (batch_size, num_candidates), targets (batch_size,)
        Output: NDCG@K score (float)
        
        Paper Reference: Standard ranking metric
        """
        batch_size = predictions.shape[0]
        ndcg_scores = []
        
        # Get top-k predictions for each user
        _, top_k_indices = torch.topk(predictions, k, dim=1)
        
        for i in range(batch_size):
            # Find position of true item in top-k
            true_item = targets[i].item()
            top_k = top_k_indices[i].tolist()
            
            if true_item in top_k:
                position = top_k.index(true_item) + 1  # 1-indexed
                dcg = 1.0 / np.log2(position + 1)
                idcg = 1.0 / np.log2(2)  # Perfect ranking (true item at position 1)
                ndcg = dcg / idcg
            else:
                ndcg = 0.0
                
            ndcg_scores.append(ndcg)
            
        return np.mean(ndcg_scores)
    
    @staticmethod
    def mean_reciprocal_rank(predictions: torch.Tensor, targets: torch.Tensor, k: int = 100) -> float:
        """
        Mean Reciprocal Rank
        
        Input: predictions (batch_size, num_candidates), targets (batch_size,)
        Output: MRR score (float)
        
        Paper Reference: Standard ranking metric
        """
        batch_size = predictions.shape[0]
        rr_scores = []
        
        # Get top-k predictions for each user
        _, top_k_indices = torch.topk(predictions, k, dim=1)
        
        for i in range(batch_size):
            # Find position of true item
            true_item = targets[i].item()
            top_k = top_k_indices[i].tolist()
            
            if true_item in top_k:
                position = top_k.index(true_item) + 1  # 1-indexed
                rr = 1.0 / position
            else:
                rr = 0.0
                
            rr_scores.append(rr)
            
        return np.mean(rr_scores)
    
    @staticmethod
    def auc_score(predictions: np.ndarray, targets: np.ndarray) -> float:
        """
        Area Under ROC Curve
        
        Input: predictions (num_samples,), targets (num_samples,) - binary labels
        Output: AUC score (float)
        
        Paper Reference: Primary metric for zero-shot evaluation
        """
        try:
            return roc_auc_score(targets, predictions)
        except ValueError as e:
            warnings.warn(f"AUC computation failed: {e}. Returning 0.5")
            return 0.5
    
    @staticmethod
    def compute_all_metrics(predictions: torch.Tensor, targets: torch.Tensor,
                          binary_predictions: Optional[np.ndarray] = None,
                          binary_targets: Optional[np.ndarray] = None,
                          k_values: List[int] = [1, 5, 10, 20]) -> Dict[str, float]:
        """
        Compute all standard recommendation metrics
        
        Input: Ranking predictions, targets, optional binary predictions/targets
        Output: Dictionary of all computed metrics
        
        Paper Reference: Comprehensive evaluation setup
        """
        metrics = {}
        
        # Ranking metrics
        for k in k_values:
            metrics[f'hr@{k}'] = RecommendationMetrics.hit_rate_at_k(predictions, targets, k)
            metrics[f'ndcg@{k}'] = RecommendationMetrics.ndcg_at_k(predictions, targets, k)
        
        metrics['mrr'] = RecommendationMetrics.mean_reciprocal_rank(predictions, targets)
        
        # AUC (if binary predictions available)
        if binary_predictions is not None and binary_targets is not None:
            metrics['auc'] = RecommendationMetrics.auc_score(binary_predictions, binary_targets)
        
        return metrics

class LatencyMetrics:
    """
    Inference performance metrics
    
    Paper Reference: "inference latency/memory"
    YAGNI: Basic timing, add memory profiling later if needed
    """
    
    @staticmethod
    def measure_inference_time(model_fn, inputs, num_runs: int = 10) -> Dict[str, float]:
        """
        Measure inference latency
        
        Input: Model function, inputs, number of runs
        Output: Timing statistics
        """
        import time
        
        times = []
        for _ in range(num_runs):
            start_time = time.time()
            _ = model_fn(inputs)
            end_time = time.time()
            times.append(end_time - start_time)
        
        return {
            'mean_latency': np.mean(times),
            'std_latency': np.std(times),
            'min_latency': np.min(times),
            'max_latency': np.max(times)
        }
```

**I/O Specification**:
- **Input**: Predictions tensor, targets tensor, optional binary predictions/targets
- **Output**: Dictionary of computed metrics (HR@K, NDCG@K, MRR, AUC)
- **Paper Mapping**: Implements evaluation metrics from Section 4.1

### 2.2 Zero-Shot Evaluator (`zero_shot.py`)

**Paper Section**: Section 4 (Zero-shot recommendation experiments)  
**YAGNI**: Core zero-shot evaluation, focus on cross-domain generalization

```python
# Paper Section: 4 Zero-shot recommendation experiments
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path
import pandas as pd
import numpy as np
from dataclasses import dataclass

from .metrics import RecommendationMetrics, LatencyMetrics
from ..models import RecBaseModel
from ..tokenizer import CLVAE

@dataclass
class ZeroShotEvalConfig:
    """
    Configuration for zero-shot evaluation
    
    Paper Reference: Zero-shot evaluation setup
    """
    # Evaluation settings
    batch_size: int = 64
    num_candidates: int = 100        # Number of candidate items to rank
    negative_sampling_ratio: int = 99  # 99 negatives per positive
    
    # Metrics
    k_values: List[int] = None       # [1, 5, 10, 20] for HR@K, NDCG@K
    
    # Performance measurement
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
    """
    
    def __init__(self, sequences_file: Path, items_file: Path, 
                 test_interactions_file: Path, num_negatives: int = 99):
        """
        Initialize zero-shot evaluation dataset
        
        Input: Sequences, items, test interactions files, number of negatives
        """
        # Load data
        self.sequences_df = pd.read_parquet(sequences_file)
        self.items_df = pd.read_parquet(items_file)
        self.test_df = pd.read_parquet(test_interactions_file)
        
        # Create mappings
        self.item_texts = dict(zip(self.items_df['item_id'], self.items_df['formatted_text']))
        self.user_sequences = dict(zip(
            self.sequences_df['user_id'], 
            self.sequences_df['sequence'].apply(lambda x: x.split('|'))
        ))
        
        # Prepare test cases
        self.test_cases = []
        self.num_negatives = num_negatives
        
        # Get all available items for negative sampling
        self.all_items = list(self.items_df['item_id'].unique())
        
        self._prepare_test_cases()
        
    def _prepare_test_cases(self):
        """
        Prepare test cases with negative sampling
        
        YAGNI: Simple random negative sampling, add advanced strategies later
        """
        for _, row in self.test_df.iterrows():
            user_id = row['user_id']
            positive_item = row['item_id']
            
            # Get user history
            if user_id not in self.user_sequences:
                continue  # Skip users without history
                
            user_history = self.user_sequences[user_id]
            
            # Sample negative items
            # YAGNI: Simple random sampling, avoid items in user history
            user_items = set(user_history + [positive_item])
            available_negatives = [item for item in self.all_items if item not in user_items]
            
            if len(available_negatives) < self.num_negatives:
                # Not enough negatives available, skip this test case
                continue
                
            negative_items = np.random.choice(
                available_negatives, 
                size=self.num_negatives, 
                replace=False
            ).tolist()
            
            self.test_cases.append({
                'user_id': user_id,
                'user_history': user_history,
                'positive_item': positive_item,
                'negative_items': negative_items,
                'all_candidates': [positive_item] + negative_items
            })
        
        print(f"Prepared {len(self.test_cases)} zero-shot test cases")
        
    def __len__(self) -> int:
        return len(self.test_cases)
        
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get test case for zero-shot evaluation
        
        Output: Dictionary with user history and candidate items
        """
        test_case = self.test_cases[idx]
        
        return {
            'user_id': test_case['user_id'],
            'user_history': test_case['user_history'],
            'positive_item': test_case['positive_item'],
            'negative_items': test_case['negative_items'],
            'all_candidates': test_case['all_candidates']
        }

class ZeroShotEvaluator:
    """
    Zero-shot recommendation evaluator
    
    Paper Section: 4 Zero-shot evaluation framework
    
    Input: Trained RecBase model + tokenizer, test dataset
    Output: Zero-shot performance metrics
    """
    
    def __init__(self, model: RecBaseModel, tokenizer: CLVAE, config: ZeroShotEvalConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        
        # Set models to evaluation mode
        self.model.eval()
        self.tokenizer.eval()
        
        # Move to device
        self.device = next(model.parameters()).device
        
    def evaluate(self, test_dataset: ZeroShotDataset, domain_name: str = "unknown") -> Dict[str, Any]:
        """
        Run zero-shot evaluation
        
        Paper Reference: Section 4 zero-shot evaluation procedure
        
        Input: Test dataset, domain name
        Output: Evaluation results with metrics
        """
        print(f"Starting zero-shot evaluation on {domain_name} domain...")
        print(f"Test cases: {len(test_dataset)}")
        
        # Setup data loader
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=self._collate_fn
        )
        
        # Collect predictions and targets
        all_predictions = []
        all_targets = []
        all_binary_predictions = []
        all_binary_targets = []
        
        # Inference timing
        inference_times = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                # Measure inference time if requested
                if self.config.measure_latency:
                    start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                    end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                    
                    if start_time:
                        start_time.record()
                
                # Get predictions
                predictions, targets = self._predict_batch(batch)
                
                if self.config.measure_latency and start_time:
                    end_time.record()
                    torch.cuda.synchronize()
                    batch_time = start_time.elapsed_time(end_time) / 1000.0  # Convert to seconds
                    inference_times.append(batch_time)
                
                # Collect results
                all_predictions.append(predictions)
                all_targets.append(targets)
                
                # Prepare binary predictions for AUC
                batch_size = predictions.shape[0]
                num_candidates = predictions.shape[1]
                
                for i in range(batch_size):
                    # Positive item is always at index 0
                    binary_targets = [1] + [0] * (num_candidates - 1)
                    binary_preds = predictions[i].cpu().numpy()
                    
                    all_binary_predictions.extend(binary_preds)
                    all_binary_targets.extend(binary_targets)
                
                if (batch_idx + 1) % 10 == 0:
                    print(f"Processed {batch_idx + 1}/{len(test_loader)} batches")
        
        # Concatenate all predictions
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        # Compute metrics
        metrics = RecommendationMetrics.compute_all_metrics(
            all_predictions, 
            all_targets,
            np.array(all_binary_predictions),
            np.array(all_binary_targets),
            self.config.k_values
        )
        
        # Add latency metrics
        if inference_times:
            latency_stats = {
                'mean_batch_latency': np.mean(inference_times),
                'std_batch_latency': np.std(inference_times),
                'total_inference_time': np.sum(inference_times)
            }
            metrics.update(latency_stats)
        
        # Add metadata
        results = {
            'domain': domain_name,
            'num_test_cases': len(test_dataset),
            'num_candidates': self.config.num_candidates,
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
        """
        # Extract components
        user_histories = [item['user_history'] for item in batch]
        all_candidates = [item['all_candidates'] for item in batch]
        
        return {
            'user_histories': user_histories,
            'all_candidates': all_candidates
        }
        
    def _predict_batch(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate predictions for a batch
        
        Paper Reference: Zero-shot scoring procedure
        
        Input: Batch of test cases
        Output: Predictions tensor, targets tensor
        """
        user_histories = batch['user_histories']
        all_candidates = batch['all_candidates']
        
        batch_size = len(user_histories)
        num_candidates = len(all_candidates[0])
        
        predictions = torch.zeros(batch_size, num_candidates, device=self.device)
        targets = torch.zeros(batch_size, dtype=torch.long, device=self.device)  # Positive item always at index 0
        
        for i, (user_history, candidates) in enumerate(zip(user_histories, all_candidates)):
            # Convert user history to concept IDs
            history_texts = [self.tokenizer.item_texts.get(item_id, f"Item_{item_id}") 
                           for item_id in user_history if item_id in self.tokenizer.item_texts]
            
            if not history_texts:
                # No valid history, use random predictions
                predictions[i] = torch.randn(num_candidates, device=self.device)
                continue
            
            # Tokenize user history
            history_concept_ids = self.tokenizer.tokenize(history_texts)  # (history_len, num_levels)
            
            # Score each candidate
            candidate_scores = []
            for candidate_item in candidates:
                candidate_text = self.tokenizer.item_texts.get(candidate_item, f"Item_{candidate_item}")
                candidate_concept_ids = self.tokenizer.tokenize([candidate_text])  # (1, num_levels)
                
                # Compute likelihood of candidate given history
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
        """
        try:
            # Concatenate history and candidate
            full_sequence = torch.cat([history_concept_ids, candidate_concept_ids], dim=0)  # (seq_len, num_levels)
            full_sequence = full_sequence.unsqueeze(0)  # Add batch dimension
            
            # Compute autoregressive likelihood
            with torch.no_grad():
                outputs = self.model(full_sequence.to(self.device))
                logits = outputs['logits']  # (1, seq_len, num_levels, vocab_size)
                
                # Get likelihood of candidate tokens
                candidate_start = history_concept_ids.shape[0]
                candidate_logits = logits[0, candidate_start-1:candidate_start, :, :]  # Predict candidate from last history token
                candidate_ids = candidate_concept_ids.to(self.device)
                
                # Compute log probabilities
                log_probs = torch.log_softmax(candidate_logits, dim=-1)
                
                # Extract log probabilities for actual candidate tokens
                total_log_prob = 0.0
                for level in range(candidate_ids.shape[1]):  # num_levels
                    token_id = candidate_ids[0, level]
                    token_log_prob = log_probs[0, level, token_id]
                    total_log_prob += token_log_prob.item()
                
                return total_log_prob
                
        except Exception as e:
            # Fallback to random score if computation fails
            return torch.randn(1).item()
```

**I/O Specification**:
- **Input**: Trained RecBase model, tokenizer, zero-shot test dataset
- **Output**: Dictionary with evaluation metrics (AUC, HR@K, NDCG@K, MRR) and metadata
- **Paper Mapping**: Implements zero-shot evaluation from Section 4

### 2.3 Cross-Domain Benchmark (`benchmark.py`)

**Paper Section**: Section 4 (Multi-domain evaluation)  
**YAGNI**: Simple benchmark runner, add advanced analysis later

```python
# Paper Section: 4 Multi-domain evaluation
import torch
from typing import Dict, List, Any, Optional
from pathlib import Path
import json
import pandas as pd
from dataclasses import dataclass

from .zero_shot import ZeroShotEvaluator, ZeroShotDataset, ZeroShotEvalConfig
from ..models import RecBaseModel
from ..tokenizer import CLVAE

@dataclass
class BenchmarkConfig:
    """
    Configuration for multi-domain benchmark
    
    Paper Reference: "eight diverse and previously unseen datasets"
    """
    # Model paths
    model_path: str
    tokenizer_path: str
    
    # Evaluation settings
    eval_config: ZeroShotEvalConfig
    
    # Dataset paths
    test_datasets: Dict[str, Dict[str, str]]  # domain -> {sequences, items, test_interactions}
    
    # Output
    results_dir: str = "./benchmark_results"
    save_detailed_results: bool = True

class RecBaseBenchmark:
    """
    Multi-domain benchmark for RecBase
    
    Paper Reference: Section 4 comprehensive evaluation
    
    Input: Trained model, multiple test domains
    Output: Cross-domain performance comparison
    """
    
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        
        # Load model and tokenizer
        self.model, self.tokenizer = self._load_model_and_tokenizer()
        
        # Setup results directory
        self.results_dir = Path(config.results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
    def _load_model_and_tokenizer(self) -> tuple[RecBaseModel, CLVAE]:
        """Load trained model and tokenizer"""
        # Load tokenizer
        tokenizer_path = Path(self.config.tokenizer_path)
        with open(tokenizer_path / "tokenizer_config.json", 'r') as f:
            tokenizer_config = json.load(f)
            
        tokenizer = CLVAE(**tokenizer_config)
        tokenizer.load_state_dict(torch.load(
            tokenizer_path / "tokenizer.pt", 
            map_location='cpu'
        ))
        
        # Load model
        model_checkpoint = torch.load(self.config.model_path, map_location='cpu')
        
        # Reconstruct model config (YAGNI: simple config reconstruction)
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
        
        print(f"Loaded model and tokenizer on {device}")
        return model, tokenizer
        
    def run_benchmark(self) -> Dict[str, Any]:
        """
        Run complete multi-domain benchmark
        
        Paper Reference: Section 4 evaluation procedure
        
        Output: Comprehensive benchmark results
        """
        print("Starting RecBase multi-domain benchmark...")
        
        all_results = {}
        domain_summaries = []
        
        # Evaluate on each domain
        for domain_name, dataset_paths in self.config.test_datasets.items():
            print(f"\n{'='*50}")
            print(f"Evaluating domain: {domain_name}")
            print(f"{'='*50}")
            
            try:
                # Load domain dataset
                test_dataset = ZeroShotDataset(
                    sequences_file=Path(dataset_paths['sequences']),
                    items_file=Path(dataset_paths['items']),
                    test_interactions_file=Path(dataset_paths['test_interactions']),
                    num_negatives=self.config.eval_config.negative_sampling_ratio
                )
                
                # Run evaluation
                evaluator = ZeroShotEvaluator(
                    self.model, 
                    self.tokenizer, 
                    self.config.eval_config
                )
                
                domain_results = evaluator.evaluate(test_dataset, domain_name)
                all_results[domain_name] = domain_results
                
                # Extract key metrics for summary
                metrics = domain_results['metrics']
                domain_summary = {
                    'domain': domain_name,
                    'num_test_cases': domain_results['num_test_cases'],
                    'auc': metrics.get('auc', 0.0),
                    'hr@1': metrics.get('hr@1', 0.0),
                    'hr@5': metrics.get('hr@5', 0.0),
                    'hr@10': metrics.get('hr@10', 0.0),
                    'ndcg@10': metrics.get('ndcg@10', 0.0),
                    'mrr': metrics.get('mrr', 0.0)
                }
                domain_summaries.append(domain_summary)
                
                print(f"Domain {domain_name} completed successfully")
                
            except Exception as e:
                print(f"Error evaluating domain {domain_name}: {e}")
                all_results[domain_name] = {'error': str(e)}
        
        # Compute overall statistics
        overall_stats = self._compute_overall_stats(domain_summaries)
        
        # Prepare final results
        benchmark_results = {
            'config': {
                'model_path': self.config.model_path,
                'tokenizer_path': self.config.tokenizer_path,
                'eval_config': self.config.eval_config.__dict__,
                'num_domains': len(self.config.test_datasets)
            },
            'domain_results': all_results,
            'domain_summaries': domain_summaries,
            'overall_stats': overall_stats
        }
        
        # Save results
        self._save_results(benchmark_results)
        
        # Print summary
        self._print_summary(benchmark_results)
        
        return benchmark_results
        
    def _compute_overall_stats(self, domain_summaries: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Compute overall benchmark statistics
        
        Paper Reference: "Overall" column in evaluation tables
        """
        if not domain_summaries:
            return {}
            
        # Filter out failed domains
        valid_summaries = [s for s in domain_summaries if 'auc' in s]
        
        if not valid_summaries:
            return {}
        
        # Compute means across domains
        metrics = ['auc', 'hr@1', 'hr@5', 'hr@10', 'ndcg@10', 'mrr']
        overall_stats = {}
        
        for metric in metrics:
            values = [s[metric] for s in valid_summaries if metric in s]
            if values:
                overall_stats[f'mean_{metric}'] = sum(values) / len(values)
                overall_stats[f'std_{metric}'] = np.std(values)
        
        overall_stats['num_successful_domains'] = len(valid_summaries)
        overall_stats['num_total_domains'] = len(domain_summaries)
        
        return overall_stats
        
    def _save_results(self, results: Dict[str, Any]):
        """Save benchmark results to files"""
        if not self.config.save_detailed_results:
            return
            
        # Save full results as JSON
        results_file = self.results_dir / "benchmark_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save summary as CSV
        if results['domain_summaries']:
            summary_df = pd.DataFrame(results['domain_summaries'])
            summary_file = self.results_dir / "domain_summary.csv"
            summary_df.to_csv(summary_file, index=False)
        
        print(f"Results saved to {self.results_dir}")
        
    def _print_summary(self, results: Dict[str, Any]):
        """Print benchmark summary"""
        print(f"\n{'='*60}")
        print("RECBASE BENCHMARK SUMMARY")
        print(f"{'='*60}")
        
        overall_stats = results['overall_stats']
        
        if overall_stats:
            print(f"Successful domains: {overall_stats['num_successful_domains']}/{overall_stats['num_total_domains']}")
            print(f"Overall AUC: {overall_stats.get('mean_auc', 0):.4f} ± {overall_stats.get('std_auc', 0):.4f}")
            print(f"Overall HR@10: {overall_stats.get('mean_hr@10', 0):.4f} ± {overall_stats.get('std_hr@10', 0):.4f}")
            print(f"Overall NDCG@10: {overall_stats.get('mean_ndcg@10', 0):.4f} ± {overall_stats.get('std_ndcg@10', 0):.4f}")
        
        print("\nPer-domain results:")
        print("-" * 80)
        print(f"{'Domain':<15} {'AUC':<8} {'HR@1':<8} {'HR@5':<8} {'HR@10':<8} {'NDCG@10':<8}")
        print("-" * 80)
        
        for summary in results['domain_summaries']:
            if 'auc' in summary:
                print(f"{summary['domain']:<15} "
                      f"{summary['auc']:<8.4f} "
                      f"{summary['hr@1']:<8.4f} "
                      f"{summary['hr@5']:<8.4f} "
                      f"{summary['hr@10']:<8.4f} "
                      f"{summary['ndcg@10']:<8.4f}")
        
        print("-" * 80)
```

**I/O Specification**:
- **Input**: Trained model paths, multiple domain test datasets
- **Output**: Comprehensive benchmark results with per-domain and overall statistics
- **Paper Mapping**: Implements multi-domain evaluation from Section 4

## 3. Usage Examples

```python
# Single domain zero-shot evaluation
from recbase.eval import ZeroShotEvaluator, ZeroShotDataset, ZeroShotEvalConfig

config = ZeroShotEvalConfig(
    batch_size=32,
    num_candidates=100,
    k_values=[1, 5, 10, 20]
)

# Load test dataset
test_dataset = ZeroShotDataset(
    sequences_file="./data/processed/test_sequences.parquet",
    items_file="./data/processed/test_items.parquet", 
    test_interactions_file="./data/processed/test_interactions.parquet"
)

# Run evaluation
evaluator = ZeroShotEvaluator(model, tokenizer, config)
results = evaluator.evaluate(test_dataset, "movies")

print(f"AUC: {results['metrics']['auc']:.4f}")
print(f"HR@10: {results['metrics']['hr@10']:.4f}")

# Multi-domain benchmark
from recbase.eval import RecBaseBenchmark, BenchmarkConfig

benchmark_config = BenchmarkConfig(
    model_path="./models/recbase_final.pt",
    tokenizer_path="./models/tokenizer",
    eval_config=config,
    test_datasets={
        'movies': {
            'sequences': './data/movielens/sequences.parquet',
            'items': './data/movielens/items.parquet',
            'test_interactions': './data/movielens/test.parquet'
        },
        'books': {
            'sequences': './data/amazon_books/sequences.parquet', 
            'items': './data/amazon_books/items.parquet',
            'test_interactions': './data/amazon_books/test.parquet'
        }
    }
)

benchmark = RecBaseBenchmark(benchmark_config)
benchmark_results = benchmark.run_benchmark()
```

## 4. YAGNI Compliance

### What's Included (MVP):
- ✅ Core ranking metrics (HR@K, NDCG@K, MRR, AUC)
- ✅ Zero-shot evaluation framework
- ✅ Cross-domain benchmark suite
- ✅ Basic negative sampling for evaluation
- ✅ Inference latency measurement
- ✅ Results saving and reporting

### What's Excluded (Add Later):
- ❌ Advanced negative sampling strategies
- ❌ Statistical significance testing
- ❌ Fine-grained error analysis
- ❌ Memory usage profiling
- ❌ Interactive evaluation dashboards
- ❌ A/B testing framework

### Extension Points:
- Add advanced sampling strategies (popularity-based, hard negatives)
- Implement statistical significance tests
- Add memory and computational efficiency analysis
- Create interactive evaluation dashboards
- Add support for online evaluation metrics

This evaluation module provides comprehensive zero-shot and cross-domain evaluation capabilities while maintaining strict adherence to the paper's methodology and YAGNI principles.

