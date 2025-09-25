# Evaluation Module for RecBase
# Paper Section: 4 (Experiments) - Zero-shot evaluation framework
# 평가 모듈: TorchMetrics 기반 현대적 평가 시스템

from recbase.eval.zero_shot import (
    ZeroShotEvaluator,
    ZeroShotDataset, 
    ZeroShotEvalConfig
)
from recbase.eval.candidate_sampling import CandidateSampler
from recbase.eval.benchmark import RecBaseBenchmark, BenchmarkConfig
from recbase.eval.evaluator import EvaluationOrchestrator

# Modern metrics with TorchMetrics
from recbase.eval.torchmetrics_wrapper import (
    RecBaseMetrics,
    LatencyProfiler,
    MetricAggregator,
    RecommendationMetrics,  # Backward compatibility
    LatencyMetrics         # Backward compatibility
)

__all__ = [
    'ZeroShotEvaluator',
    'ZeroShotDataset',
    'ZeroShotEvalConfig',
    'CandidateSampler',
    'RecBaseBenchmark',
    'BenchmarkConfig',
    'EvaluationOrchestrator',
    # TorchMetrics components
    'RecBaseMetrics',
    'LatencyProfiler',
    'MetricAggregator',
    # Backward compatibility
    'RecommendationMetrics',
    'LatencyMetrics'
]

