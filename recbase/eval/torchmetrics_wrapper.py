# TorchMetrics 기반 평가 메트릭
# Paper Section: 4.1 Evaluation Setup (Metrics)
# TorchMetrics를 활용한 표준화된 추천 시스템 평가 메트릭

import torch
from typing import List, Dict, Optional, Union
import torchmetrics
from torchmetrics.retrieval import (
    RetrievalHitRate,
    RetrievalNormalizedDCG,
    RetrievalMRR,
    RetrievalMAP
)
from torchmetrics.classification import AUROC
import time
import numpy as np


class RecBaseMetrics:
    """
    TorchMetrics 기반 RecBase 평가 메트릭 래퍼
    
    Paper Reference: "HR@K, NDCG@K, MRR; inference latency/memory"
    표준화되고 최적화된 추천 시스템 메트릭 제공
    """
    
    def __init__(self, k_values: List[int] = [1, 5, 10, 20], device: str = 'cpu'):
        self.k_values = k_values
        self.device = device
        
        # Initialize retrieval metrics for each k
        self.hr_metrics = {
            k: RetrievalHitRate(top_k=k).to(device) 
            for k in k_values
        }
        
        self.ndcg_metrics = {
            k: RetrievalNormalizedDCG(top_k=k).to(device) 
            for k in k_values
        }
        
        # Single instance metrics
        self.mrr_metric = RetrievalMRR().to(device)
        self.map_metric = RetrievalMAP().to(device)
        self.auc_metric = AUROC(task='binary').to(device)
        
    def compute_all_metrics(self, 
                           predictions: torch.Tensor,
                           targets: torch.Tensor,
                           indexes: torch.Tensor) -> Dict[str, float]:
        """
        모든 추천 메트릭을 한 번에 계산
        
        Args:
            predictions: (N,) 예측 점수
            targets: (N,) 이진 레이블 (1: 관련, 0: 비관련)
            indexes: (N,) 쿼리/사용자 인덱스
            
        Returns:
            메트릭 이름과 값의 딕셔너리
        """
        results = {}
        
        # Move tensors to device
        predictions = predictions.to(self.device)
        targets = targets.to(self.device)
        indexes = indexes.to(self.device)
        
        # Hit Rate @ K
        for k in self.k_values:
            hr_score = self.hr_metrics[k](predictions, targets, indexes=indexes)
            results[f'HR@{k}'] = hr_score.item()
        
        # NDCG @ K
        for k in self.k_values:
            ndcg_score = self.ndcg_metrics[k](predictions, targets, indexes=indexes)
            results[f'NDCG@{k}'] = ndcg_score.item()
        
        # MRR
        mrr_score = self.mrr_metric(predictions, targets, indexes=indexes)
        results['MRR'] = mrr_score.item()
        
        # MAP
        map_score = self.map_metric(predictions, targets, indexes=indexes)
        results['MAP'] = map_score.item()
        
        # AUC (binary classification)
        if len(torch.unique(targets)) > 1:  # Need both classes for AUC
            auc_score = self.auc_metric(predictions, targets.int())
            results['AUC'] = auc_score.item()
        else:
            results['AUC'] = 0.0
        
        return results
    
    def reset(self):
        """모든 메트릭 상태 리셋"""
        for metric in self.hr_metrics.values():
            metric.reset()
        for metric in self.ndcg_metrics.values():
            metric.reset()
        
        self.mrr_metric.reset()
        self.map_metric.reset()
        self.auc_metric.reset()


class LatencyProfiler:
    """
    추론 지연시간 측정을 위한 프로파일러
    
    Paper Reference: "inference latency/memory" evaluation
    추론 성능 측정 및 프로파일링
    """
    
    def __init__(self, warmup_runs: int = 5, measure_runs: int = 10):
        self.warmup_runs = warmup_runs
        self.measure_runs = measure_runs
    
    def measure_inference_latency(self, 
                                 model: torch.nn.Module, 
                                 sample_input: torch.Tensor,
                                 device: str = 'cpu') -> Dict[str, float]:
        """
        모델 추론 지연시간 측정
        
        Args:
            model: 측정할 모델
            sample_input: 샘플 입력 텐서
            device: 실행 디바이스
            
        Returns:
            지연시간 통계 (평균, 표준편차, 최소, 최대)
        """
        model.eval()
        model = model.to(device)
        sample_input = sample_input.to(device)
        
        # Warmup runs
        with torch.no_grad():
            for _ in range(self.warmup_runs):
                _ = model(sample_input)
        
        # Synchronize for accurate timing
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        
        # Measure runs
        latencies = []
        with torch.no_grad():
            for _ in range(self.measure_runs):
                start_time = time.perf_counter()
                _ = model(sample_input)
                
                if device.startswith('cuda'):
                    torch.cuda.synchronize()
                
                end_time = time.perf_counter()
                latencies.append((end_time - start_time) * 1000)  # Convert to ms
        
        latencies = np.array(latencies)
        
        return {
            'mean_latency_ms': float(np.mean(latencies)),
            'std_latency_ms': float(np.std(latencies)),
            'min_latency_ms': float(np.min(latencies)),
            'max_latency_ms': float(np.max(latencies)),
            'p50_latency_ms': float(np.percentile(latencies, 50)),
            'p95_latency_ms': float(np.percentile(latencies, 95)),
            'p99_latency_ms': float(np.percentile(latencies, 99))
        }
    
    def measure_memory_usage(self, 
                           model: torch.nn.Module, 
                           sample_input: torch.Tensor,
                           device: str = 'cpu') -> Dict[str, float]:
        """
        모델 메모리 사용량 측정
        
        Args:
            model: 측정할 모델
            sample_input: 샘플 입력 텐서
            device: 실행 디바이스
            
        Returns:
            메모리 사용량 통계 (MB 단위)
        """
        if not device.startswith('cuda'):
            return {'memory_usage_mb': 0.0}
        
        model.eval()
        model = model.to(device)
        sample_input = sample_input.to(device)
        
        # Clear cache
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        # Measure memory
        with torch.no_grad():
            _ = model(sample_input)
        
        peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024  # Convert to MB
        current_memory = torch.cuda.memory_allocated() / 1024 / 1024  # Convert to MB
        
        return {
            'peak_memory_mb': float(peak_memory),
            'current_memory_mb': float(current_memory)
        }


class MetricAggregator:
    """
    여러 도메인/실험의 메트릭 집계 및 통계 계산
    
    Paper Reference: Multi-domain evaluation aggregation
    다중 도메인 평가 결과 집계 및 분석
    """
    
    def __init__(self):
        self.results = {}
    
    def add_result(self, domain: str, metrics: Dict[str, float]):
        """도메인별 결과 추가"""
        self.results[domain] = metrics
    
    def compute_aggregate_stats(self) -> Dict[str, Dict[str, float]]:
        """
        모든 도메인의 메트릭에 대한 집계 통계 계산
        
        Returns:
            메트릭별 통계 (평균, 표준편차, 최소, 최대)
        """
        if not self.results:
            return {}
        
        # Get all metric names
        all_metrics = set()
        for metrics in self.results.values():
            all_metrics.update(metrics.keys())
        
        aggregate_stats = {}
        
        for metric_name in all_metrics:
            values = []
            for domain_metrics in self.results.values():
                if metric_name in domain_metrics:
                    values.append(domain_metrics[metric_name])
            
            if values:
                values = np.array(values)
                aggregate_stats[metric_name] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'median': float(np.median(values))
                }
        
        return aggregate_stats
    
    def get_ranking_by_metric(self, metric_name: str, ascending: bool = False) -> List[tuple]:
        """
        특정 메트릭으로 도메인 순위 매기기
        
        Args:
            metric_name: 순위를 매길 메트릭 이름
            ascending: True면 오름차순, False면 내림차순
            
        Returns:
            (domain, metric_value) 튜플의 정렬된 리스트
        """
        domain_scores = []
        for domain, metrics in self.results.items():
            if metric_name in metrics:
                domain_scores.append((domain, metrics[metric_name]))
        
        return sorted(domain_scores, key=lambda x: x[1], reverse=not ascending)
    
    def export_results(self, output_path: str):
        """결과를 JSON 파일로 내보내기"""
        import json
        
        export_data = {
            'domain_results': self.results,
            'aggregate_stats': self.compute_aggregate_stats()
        }
        
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2)


# Backward compatibility wrapper
class RecommendationMetrics:
    """
    기존 코드와의 호환성을 위한 래퍼 클래스
    """
    
    def __init__(self):
        self._metrics = RecBaseMetrics()
    
    @staticmethod
    def hit_rate_at_k(predictions: torch.Tensor, targets: torch.Tensor, k: int = 10) -> float:
        """Hit Rate @ K (정적 메서드로 호환성 유지)"""
        device = predictions.device
        indexes = torch.zeros_like(targets)  # Single query assumption
        
        hr_metric = RetrievalHitRate(top_k=k).to(device)
        return hr_metric(predictions, targets, indexes=indexes).item()
    
    @staticmethod
    def ndcg_at_k(predictions: torch.Tensor, targets: torch.Tensor, k: int = 10) -> float:
        """NDCG @ K (정적 메서드로 호환성 유지)"""
        device = predictions.device
        indexes = torch.zeros_like(targets)  # Single query assumption
        
        ndcg_metric = RetrievalNormalizedDCG(top_k=k).to(device)
        return ndcg_metric(predictions, targets, indexes=indexes).item()
    
    @staticmethod
    def mean_reciprocal_rank(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """MRR (정적 메서드로 호환성 유지)"""
        device = predictions.device
        indexes = torch.zeros_like(targets)  # Single query assumption
        
        mrr_metric = RetrievalMRR().to(device)
        return mrr_metric(predictions, targets, indexes=indexes).item()
    
    @staticmethod
    def auc_score(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """AUC (정적 메서드로 호환성 유지)"""
        if len(torch.unique(targets)) <= 1:
            return 0.0
        
        auc_metric = AUROC(task='binary').to(predictions.device)
        return auc_metric(predictions, targets.int()).item()


# Export for backward compatibility
LatencyMetrics = LatencyProfiler
