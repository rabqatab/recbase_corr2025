# Main evaluation orchestrator for RecBase
# RecBase의 메인 평가 오케스트레이터: 다양한 평가 작업을 통합 관리

import torch
from typing import Dict, List, Any, Optional, Union
from pathlib import Path
import json
from dataclasses import dataclass
import pandas as pd

from recbase.eval.zero_shot import ZeroShotEvaluator, ZeroShotDataset, ZeroShotEvalConfig
from recbase.eval.benchmark import RecBaseBenchmark, BenchmarkConfig
from recbase.eval.torchmetrics_wrapper import RecBaseMetrics, LatencyProfiler, MetricAggregator
from recbase.models import RecBaseModel
from recbase.tokenizer import CLVAE

@dataclass
class EvaluationConfig:
    """
    Unified configuration for all evaluation tasks
    
    모든 평가 작업을 위한 통합 설정
    """
    # Model paths - 모델 경로
    model_path: str
    tokenizer_path: str
    
    # Evaluation settings - 평가 설정
    zero_shot_config: ZeroShotEvalConfig
    
    # Output settings - 출력 설정
    output_dir: str = "./evaluation_results"
    save_detailed_results: bool = True
    
    # Performance measurement - 성능 측정
    measure_performance: bool = True
    
    # Comparison - 비교
    baseline_results_path: Optional[str] = None

class EvaluationOrchestrator:
    """
    Main orchestrator for RecBase evaluation tasks
    
    Coordinates different types of evaluations:
    - Single domain zero-shot evaluation
    - Multi-domain benchmarking
    - Performance analysis
    - Comparison with baselines
    
    RecBase 평가 작업의 메인 오케스트레이터:
    - 단일 도메인 제로샷 평가
    - 다중 도메인 벤치마킹
    - 성능 분석
    - 기준선과의 비교
    """
    
    def __init__(self, config: EvaluationConfig):
        self.config = config
        
        # Setup output directory - 출력 디렉토리 설정
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load models - 모델 로드
        self.model, self.tokenizer = self._load_models()
        
        # Load baseline results if provided - 제공된 경우 기준선 결과 로드
        self.baseline_results = self._load_baseline_results()
        
        print(f"EvaluationOrchestrator initialized with output directory: {self.output_dir}")
    
    def _load_models(self) -> tuple[RecBaseModel, CLVAE]:
        """Load trained model and tokenizer - 훈련된 모델과 토크나이저 로드"""
        # Load tokenizer - 토크나이저 로드
        tokenizer_path = Path(self.config.tokenizer_path)
        with open(tokenizer_path / "tokenizer_config.json", 'r') as f:
            tokenizer_config = json.load(f)
            
        tokenizer = CLVAE(**tokenizer_config)
        tokenizer.load_state_dict(torch.load(
            tokenizer_path / "tokenizer.pt", 
            map_location='cpu'
        ))
        
        # Load model - 모델 로드
        model_checkpoint = torch.load(self.config.model_path, map_location='cpu')
        
        # Reconstruct model config - 모델 설정 재구성
        from ..models import RecBaseConfig
        model_config = RecBaseConfig(
            vocab_size=tokenizer.get_vocab_size(),
            num_levels=tokenizer.get_num_levels()
        )
        
        model = RecBaseModel(model_config)
        model.load_state_dict(model_checkpoint['model_state_dict'])
        
        # Move to device - 디바이스로 이동
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        tokenizer.to(device)
        
        print(f"Models loaded on {device}")
        return model, tokenizer
    
    def _load_baseline_results(self) -> Optional[Dict[str, Any]]:
        """Load baseline results for comparison - 비교를 위한 기준선 결과 로드"""
        if not self.config.baseline_results_path:
            return None
            
        try:
            with open(self.config.baseline_results_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Failed to load baseline results: {e}")
            return None
    
    def evaluate_single_domain(self, sequences_file: Union[str, Path], 
                              items_file: Union[str, Path],
                              test_interactions_file: Union[str, Path],
                              domain_name: str = "unknown") -> Dict[str, Any]:
        """
        Evaluate on a single domain
        
        Input: Data files, domain name
        Output: Evaluation results
        
        단일 도메인에서 평가
        """
        print(f"Starting single domain evaluation: {domain_name}")
        
        # Create dataset - 데이터셋 생성
        test_dataset = ZeroShotDataset(
            sequences_file=Path(sequences_file),
            items_file=Path(items_file),
            test_interactions_file=Path(test_interactions_file),
            config=self.config.zero_shot_config
        )
        
        # Run evaluation - 평가 실행
        evaluator = ZeroShotEvaluator(
            self.model, 
            self.tokenizer, 
            self.config.zero_shot_config
        )
        
        results = evaluator.evaluate(test_dataset, domain_name)
        
        # Add performance analysis - 성능 분석 추가
        if self.config.measure_performance:
            performance_results = self._analyze_performance(evaluator, test_dataset)
            results['performance_analysis'] = performance_results
        
        # Save results - 결과 저장
        if self.config.save_detailed_results:
            results_file = self.output_dir / f"{domain_name}_results.json"
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2, default=str)
        
        return results
    
    def run_multi_domain_benchmark(self, test_datasets: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
        """
        Run multi-domain benchmark
        
        Input: Dictionary mapping domain names to dataset paths
        Output: Benchmark results
        
        다중 도메인 벤치마크 실행
        """
        print("Starting multi-domain benchmark")
        
        # Create benchmark config - 벤치마크 설정 생성
        benchmark_config = BenchmarkConfig(
            model_path=self.config.model_path,
            tokenizer_path=self.config.tokenizer_path,
            eval_config=self.config.zero_shot_config,
            test_datasets=test_datasets,
            results_dir=str(self.output_dir / "benchmark"),
            save_detailed_results=self.config.save_detailed_results,
            baseline_results=self.config.baseline_results_path
        )
        
        # Run benchmark - 벤치마크 실행
        benchmark = RecBaseBenchmark(benchmark_config)
        results = benchmark.run_benchmark()
        
        return results
    
    def compare_with_baseline(self, current_results: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Compare current results with baseline
        
        Input: Current evaluation results
        Output: Comparison analysis
        
        현재 결과를 기준선과 비교
        """
        if not self.baseline_results:
            print("No baseline results available for comparison")
            return None
        
        print("Comparing with baseline results...")
        
        try:
            # Extract metrics for comparison - 비교를 위한 메트릭 추출
            current_metrics = current_results.get('metrics', {})
            baseline_metrics = self.baseline_results.get('metrics', {})
            
            if not current_metrics or not baseline_metrics:
                print("Insufficient metrics for comparison")
                return None
            
            # Perform comparison - 비교 수행
            comparison = MetricAggregator.compare_metrics(baseline_metrics, current_metrics)
            
            # Save comparison results - 비교 결과 저장
            if self.config.save_detailed_results:
                comparison_file = self.output_dir / "baseline_comparison.json"
                with open(comparison_file, 'w') as f:
                    json.dump(comparison, f, indent=2, default=str)
            
            return comparison
            
        except Exception as e:
            print(f"Error in baseline comparison: {e}")
            return None
    
    def _analyze_performance(self, evaluator: ZeroShotEvaluator, 
                           test_dataset: ZeroShotDataset) -> Dict[str, Any]:
        """
        Analyze model performance characteristics
        
        Input: Evaluator, test dataset
        Output: Performance analysis
        
        모델 성능 특성 분석
        """
        print("Analyzing performance characteristics...")
        
        performance_analysis = {}
        
        # Measure inference latency - 추론 지연 시간 측정
        try:
            # Create a sample batch for timing - 시간 측정을 위한 샘플 배치 생성
            sample_batch = [test_dataset[i] for i in range(min(4, len(test_dataset)))]
            collated_batch = evaluator._collate_fn(sample_batch)
            
            def inference_fn(batch):
                return evaluator._predict_batch(batch)
            
            # Measure latency - 지연 시간 측정
            if torch.cuda.is_available():
                latency_stats = LatencyMetrics.measure_gpu_inference_time(
                    inference_fn, collated_batch, num_runs=10
                )
            else:
                latency_stats = LatencyMetrics.measure_inference_time(
                    inference_fn, collated_batch, num_runs=10
                )
            
            performance_analysis['latency'] = latency_stats
            
            # Measure memory usage - 메모리 사용량 측정
            memory_stats = LatencyMetrics.measure_memory_usage()
            performance_analysis['memory'] = memory_stats
            
        except Exception as e:
            print(f"Warning: Performance analysis failed: {e}")
            performance_analysis['error'] = str(e)
        
        return performance_analysis
    
    def generate_evaluation_report(self, results: Dict[str, Any], 
                                 report_type: str = "single_domain") -> str:
        """
        Generate a comprehensive evaluation report
        
        Input: Evaluation results, report type
        Output: Report content as string
        
        포괄적인 평가 보고서 생성
        """
        report_lines = []
        
        # Header - 헤더
        report_lines.append("RecBase Evaluation Report")
        report_lines.append("=" * 50)
        report_lines.append("")
        
        if report_type == "single_domain":
            report_lines.extend(self._generate_single_domain_report(results))
        elif report_type == "multi_domain":
            report_lines.extend(self._generate_multi_domain_report(results))
        
        # Save report - 보고서 저장
        report_content = "\n".join(report_lines)
        if self.config.save_detailed_results:
            report_file = self.output_dir / f"evaluation_report_{report_type}.txt"
            with open(report_file, 'w') as f:
                f.write(report_content)
        
        return report_content
    
    def _generate_single_domain_report(self, results: Dict[str, Any]) -> List[str]:
        """Generate single domain report - 단일 도메인 보고서 생성"""
        lines = []
        
        # Basic info - 기본 정보
        lines.append(f"Domain: {results.get('domain', 'Unknown')}")
        lines.append(f"Test cases: {results.get('num_test_cases', 0)}")
        lines.append(f"Candidates per test: {results.get('num_candidates', 0)}")
        lines.append("")
        
        # Metrics - 메트릭
        metrics = results.get('metrics', {})
        lines.append("Performance Metrics:")
        lines.append("-" * 20)
        
        # Key metrics - 핵심 메트릭
        key_metrics = [
            ('AUC', 'auc'),
            ('HR@1', 'hr@1'),
            ('HR@5', 'hr@5'), 
            ('HR@10', 'hr@10'),
            ('HR@20', 'hr@20'),
            ('NDCG@10', 'ndcg@10'),
            ('MRR', 'mrr')
        ]
        
        for display_name, metric_key in key_metrics:
            value = metrics.get(metric_key, 0.0)
            lines.append(f"{display_name:<10}: {value:.4f}")
        
        lines.append("")
        
        # Performance analysis - 성능 분석
        if 'performance_analysis' in results:
            perf = results['performance_analysis']
            lines.append("Performance Analysis:")
            lines.append("-" * 20)
            
            if 'latency' in perf:
                latency = perf['latency']
                lines.append(f"Mean latency: {latency.get('mean_latency', 0):.4f}s")
                lines.append(f"Std latency:  {latency.get('std_latency', 0):.4f}s")
            
            if 'memory' in perf:
                memory = perf['memory']
                lines.append(f"GPU memory:   {memory.get('allocated_memory', 0):.1f} MB")
        
        return lines
    
    def _generate_multi_domain_report(self, results: Dict[str, Any]) -> List[str]:
        """Generate multi-domain report - 다중 도메인 보고서 생성"""
        lines = []
        
        # Overall stats - 전체 통계
        overall_stats = results.get('overall_stats', {})
        lines.append("Overall Statistics:")
        lines.append("-" * 20)
        lines.append(f"Successful domains: {overall_stats.get('num_successful_domains', 0)}/{overall_stats.get('num_total_domains', 0)}")
        lines.append(f"Success rate: {overall_stats.get('success_rate', 0):.2%}")
        lines.append("")
        
        # Average metrics - 평균 메트릭
        lines.append("Average Metrics Across Domains:")
        lines.append("-" * 35)
        
        avg_metrics = [
            ('AUC', 'mean_auc', 'std_auc'),
            ('HR@10', 'mean_hr@10', 'std_hr@10'),
            ('NDCG@10', 'mean_ndcg@10', 'std_ndcg@10'),
            ('MRR', 'mean_mrr', 'std_mrr')
        ]
        
        for display_name, mean_key, std_key in avg_metrics:
            mean_val = overall_stats.get(mean_key, 0.0)
            std_val = overall_stats.get(std_key, 0.0)
            lines.append(f"{display_name:<10}: {mean_val:.4f} ± {std_val:.4f}")
        
        lines.append("")
        
        # Per-domain results - 도메인별 결과
        domain_summaries = results.get('domain_summaries', [])
        if domain_summaries:
            lines.append("Per-Domain Results:")
            lines.append("-" * 20)
            lines.append(f"{'Domain':<15} {'AUC':<8} {'HR@10':<8} {'NDCG@10':<8} {'MRR':<8}")
            lines.append("-" * 55)
            
            for summary in domain_summaries:
                lines.append(
                    f"{summary['domain']:<15} "
                    f"{summary.get('auc', 0):<8.4f} "
                    f"{summary.get('hr@10', 0):<8.4f} "
                    f"{summary.get('ndcg@10', 0):<8.4f} "
                    f"{summary.get('mrr', 0):<8.4f}"
                )
        
        return lines
    
    def run_comprehensive_evaluation(self, single_domain_data: Optional[Dict[str, str]] = None,
                                   multi_domain_data: Optional[Dict[str, Dict[str, str]]] = None,
                                   domain_name: str = "comprehensive") -> Dict[str, Any]:
        """
        Run comprehensive evaluation including single and multi-domain tests
        
        Input: Single domain data paths, multi-domain data paths, domain name
        Output: Comprehensive evaluation results
        
        단일 및 다중 도메인 테스트를 포함한 포괄적인 평가 실행
        """
        print("Starting comprehensive evaluation...")
        
        comprehensive_results = {
            'evaluation_type': 'comprehensive',
            'domain_name': domain_name
        }
        
        # Single domain evaluation - 단일 도메인 평가
        if single_domain_data:
            print("Running single domain evaluation...")
            single_results = self.evaluate_single_domain(
                sequences_file=single_domain_data['sequences'],
                items_file=single_domain_data['items'],
                test_interactions_file=single_domain_data['test_interactions'],
                domain_name=domain_name
            )
            comprehensive_results['single_domain'] = single_results
        
        # Multi-domain benchmark - 다중 도메인 벤치마크
        if multi_domain_data:
            print("Running multi-domain benchmark...")
            benchmark_results = self.run_multi_domain_benchmark(multi_domain_data)
            comprehensive_results['multi_domain'] = benchmark_results
        
        # Generate comprehensive report - 포괄적인 보고서 생성
        if single_domain_data:
            single_report = self.generate_evaluation_report(
                comprehensive_results['single_domain'], 
                "single_domain"
            )
            comprehensive_results['single_domain_report'] = single_report
        
        if multi_domain_data:
            multi_report = self.generate_evaluation_report(
                comprehensive_results['multi_domain'], 
                "multi_domain"
            )
            comprehensive_results['multi_domain_report'] = multi_report
        
        # Save comprehensive results - 포괄적인 결과 저장
        if self.config.save_detailed_results:
            results_file = self.output_dir / f"comprehensive_evaluation_{domain_name}.json"
            with open(results_file, 'w') as f:
                json.dump(comprehensive_results, f, indent=2, default=str)
        
        print(f"Comprehensive evaluation completed. Results saved to {self.output_dir}")
        return comprehensive_results

