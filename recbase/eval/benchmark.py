# Paper Section: 4 Multi-domain evaluation
# 다중 도메인 평가: 크로스 도메인 벤치마크와 성능 비교

import torch
from typing import Dict, List, Any, Optional
from pathlib import Path
import json
import pandas as pd
from dataclasses import dataclass
import numpy as np

from recbase.eval.zero_shot import ZeroShotEvaluator, ZeroShotDataset, ZeroShotEvalConfig
from recbase.eval.torchmetrics_wrapper import MetricAggregator
from recbase.models import RecBaseModel, RecBaseConfig
from recbase.tokenizer import CLVAE

@dataclass
class BenchmarkConfig:
    """
    Configuration for multi-domain benchmark
    
    Paper Reference: "eight diverse and previously unseen datasets"
    다중 도메인 벤치마크 설정: 8개의 다양하고 이전에 본 적 없는 데이터셋
    """
    # Model paths - 모델 경로
    model_path: str
    tokenizer_path: str
    
    # Evaluation settings - 평가 설정
    eval_config: ZeroShotEvalConfig
    
    # Dataset paths - 데이터셋 경로
    test_datasets: Dict[str, Dict[str, str]]  # domain -> {sequences, items, test_interactions}
    
    # Output - 출력
    results_dir: str = "./benchmark_results"
    save_detailed_results: bool = True
    
    # Comparison - 비교
    baseline_results: Optional[str] = None  # Path to baseline results for comparison

class RecBaseBenchmark:
    """
    Multi-domain benchmark for RecBase
    
    Paper Reference: Section 4 comprehensive evaluation
    
    Input: Trained model, multiple test domains
    Output: Cross-domain performance comparison
    
    RecBase의 다중 도메인 벤치마크: 훈련된 모델, 여러 테스트 도메인 입력
    """
    
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        
        # Load model and tokenizer - 모델과 토크나이저 로드
        self.model, self.tokenizer = self._load_model_and_tokenizer()
        
        # Setup results directory - 결과 디렉토리 설정
        self.results_dir = Path(config.results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Load baseline results if provided - 제공된 경우 기준선 결과 로드
        self.baseline_results = self._load_baseline_results()
        
    def _load_model_and_tokenizer(self) -> tuple[RecBaseModel, CLVAE]:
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
        
        # Reconstruct model config (YAGNI: simple config reconstruction)
        # 모델 설정 재구성 (YAGNI: 간단한 설정 재구성)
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
        
        print(f"Loaded model and tokenizer on {device}")
        return model, tokenizer
    
    def _load_baseline_results(self) -> Optional[Dict[str, Any]]:
        """Load baseline results for comparison - 비교를 위한 기준선 결과 로드"""
        if not self.config.baseline_results:
            return None
            
        try:
            with open(self.config.baseline_results, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Failed to load baseline results: {e}")
            return None
        
    def run_benchmark(self) -> Dict[str, Any]:
        """
        Run complete multi-domain benchmark
        
        Paper Reference: Section 4 evaluation procedure
        
        Output: Comprehensive benchmark results
        
        완전한 다중 도메인 벤치마크 실행: 섹션 4 평가 절차
        """
        print("Starting RecBase multi-domain benchmark...")
        
        all_results = {}
        domain_summaries = []
        failed_domains = []
        
        # Evaluate on each domain - 각 도메인에서 평가
        for domain_name, dataset_paths in self.config.test_datasets.items():
            print(f"\n{'='*50}")
            print(f"Evaluating domain: {domain_name}")
            print(f"{'='*50}")
            
            try:
                # Load domain dataset - 도메인 데이터셋 로드
                test_dataset = ZeroShotDataset(
                    sequences_file=Path(dataset_paths['sequences']),
                    items_file=Path(dataset_paths['items']),
                    test_interactions_file=Path(dataset_paths['test_interactions']),
                    config=self.config.eval_config
                )
                
                # Run evaluation - 평가 실행
                evaluator = ZeroShotEvaluator(
                    self.model, 
                    self.tokenizer, 
                    self.config.eval_config
                )
                
                domain_results = evaluator.evaluate(test_dataset, domain_name)
                all_results[domain_name] = domain_results
                
                # Extract key metrics for summary - 요약을 위한 핵심 메트릭 추출
                metrics = domain_results['metrics']
                domain_summary = {
                    'domain': domain_name,
                    'num_test_cases': domain_results['num_test_cases'],
                    'auc': metrics.get('auc', 0.0),
                    'hr@1': metrics.get('hr@1', 0.0),
                    'hr@5': metrics.get('hr@5', 0.0),
                    'hr@10': metrics.get('hr@10', 0.0),
                    'hr@20': metrics.get('hr@20', 0.0),
                    'ndcg@1': metrics.get('ndcg@1', 0.0),
                    'ndcg@5': metrics.get('ndcg@5', 0.0),
                    'ndcg@10': metrics.get('ndcg@10', 0.0),
                    'ndcg@20': metrics.get('ndcg@20', 0.0),
                    'mrr': metrics.get('mrr', 0.0),
                    'mean_batch_latency': metrics.get('mean_batch_latency', 0.0)
                }
                domain_summaries.append(domain_summary)
                
                print(f"Domain {domain_name} completed successfully")
                
            except Exception as e:
                print(f"Error evaluating domain {domain_name}: {e}")
                all_results[domain_name] = {'error': str(e)}
                failed_domains.append(domain_name)
        
        # Compute overall statistics - 전체 통계 계산
        overall_stats = self._compute_overall_stats(domain_summaries)
        
        # Compare with baseline if available - 가능한 경우 기준선과 비교
        comparison_results = self._compare_with_baseline(domain_summaries)
        
        # Prepare final results - 최종 결과 준비
        benchmark_results = {
            'config': {
                'model_path': self.config.model_path,
                'tokenizer_path': self.config.tokenizer_path,
                'eval_config': self.config.eval_config.__dict__,
                'num_domains': len(self.config.test_datasets),
                'failed_domains': failed_domains
            },
            'domain_results': all_results,
            'domain_summaries': domain_summaries,
            'overall_stats': overall_stats,
            'comparison_results': comparison_results
        }
        
        # Save results - 결과 저장
        self._save_results(benchmark_results)
        
        # Print summary - 요약 출력
        self._print_summary(benchmark_results)
        
        return benchmark_results
        
    def _compute_overall_stats(self, domain_summaries: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Compute overall benchmark statistics
        
        Paper Reference: "Overall" column in evaluation tables
        전체 벤치마크 통계 계산: 평가 테이블의 "전체" 열
        """
        if not domain_summaries:
            return {}
            
        # Filter out failed domains - 실패한 도메인 필터링
        valid_summaries = [s for s in domain_summaries if 'auc' in s]
        
        if not valid_summaries:
            return {}
        
        # Compute means and standard deviations across domains - 도메인에 걸쳐 평균과 표준편차 계산
        metrics = ['auc', 'hr@1', 'hr@5', 'hr@10', 'hr@20', 'ndcg@1', 'ndcg@5', 'ndcg@10', 'ndcg@20', 'mrr']
        overall_stats = {}
        
        for metric in metrics:
            values = [s[metric] for s in valid_summaries if metric in s]
            if values:
                overall_stats[f'mean_{metric}'] = np.mean(values)
                overall_stats[f'std_{metric}'] = np.std(values)
                overall_stats[f'min_{metric}'] = np.min(values)
                overall_stats[f'max_{metric}'] = np.max(values)
        
        # Add performance stats - 성능 통계 추가
        latency_values = [s['mean_batch_latency'] for s in valid_summaries if 'mean_batch_latency' in s and s['mean_batch_latency'] > 0]
        if latency_values:
            overall_stats['mean_latency'] = np.mean(latency_values)
            overall_stats['std_latency'] = np.std(latency_values)
        
        overall_stats['num_successful_domains'] = len(valid_summaries)
        overall_stats['num_total_domains'] = len(domain_summaries)
        overall_stats['success_rate'] = len(valid_summaries) / len(domain_summaries) if domain_summaries else 0.0
        
        return overall_stats
    
    def _compare_with_baseline(self, domain_summaries: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        Compare current results with baseline
        
        Input: Domain summaries
        Output: Comparison results or None
        
        현재 결과를 기준선과 비교
        """
        if not self.baseline_results or not domain_summaries:
            return None
        
        try:
            baseline_summaries = self.baseline_results.get('domain_summaries', [])
            baseline_dict = {s['domain']: s for s in baseline_summaries}
            
            comparisons = []
            
            for current_summary in domain_summaries:
                domain = current_summary['domain']
                if domain in baseline_dict:
                    baseline_summary = baseline_dict[domain]
                    
                    # Compare metrics - 메트릭 비교
                    comparison = MetricAggregator.compare_metrics(
                        baseline_summary, current_summary
                    )
                    comparison['domain'] = domain
                    comparisons.append(comparison)
            
            return {
                'domain_comparisons': comparisons,
                'summary': self._summarize_comparisons(comparisons)
            }
            
        except Exception as e:
            print(f"Warning: Failed to compare with baseline: {e}")
            return None
    
    def _summarize_comparisons(self, comparisons: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Summarize comparison results across domains
        
        Input: List of domain comparisons
        Output: Summary of improvements/degradations
        
        도메인에 걸쳐 비교 결과 요약
        """
        if not comparisons:
            return {}
        
        summary = {
            'total_domains': len(comparisons),
            'improved_domains': 0,
            'degraded_domains': 0,
            'unchanged_domains': 0
        }
        
        # Count improvements for key metrics - 핵심 메트릭에 대한 개선 수 카운트
        key_metrics = ['auc', 'hr@10', 'ndcg@10']
        metric_improvements = {metric: [] for metric in key_metrics}
        
        for comparison in comparisons:
            domain_improved = False
            domain_degraded = False
            
            for metric in key_metrics:
                if metric in comparison:
                    metric_comp = comparison[metric]
                    improvement = metric_comp.get('improvement', False)
                    relative_change = metric_comp.get('relative_change', 0.0)
                    
                    metric_improvements[metric].append(relative_change)
                    
                    if improvement:
                        domain_improved = True
                    elif relative_change < -0.01:  # Threshold for significant degradation
                        domain_degraded = True
            
            if domain_improved and not domain_degraded:
                summary['improved_domains'] += 1
            elif domain_degraded and not domain_improved:
                summary['degraded_domains'] += 1
            else:
                summary['unchanged_domains'] += 1
        
        # Add average improvements - 평균 개선 추가
        for metric, changes in metric_improvements.items():
            if changes:
                summary[f'avg_{metric}_improvement'] = np.mean(changes)
                summary[f'std_{metric}_improvement'] = np.std(changes)
        
        return summary
        
    def _save_results(self, results: Dict[str, Any]):
        """Save benchmark results to files - 벤치마크 결과를 파일로 저장"""
        if not self.config.save_detailed_results:
            return
            
        # Save full results as JSON - 전체 결과를 JSON으로 저장
        results_file = self.results_dir / "benchmark_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save summary as CSV - 요약을 CSV로 저장
        if results['domain_summaries']:
            summary_df = pd.DataFrame(results['domain_summaries'])
            summary_file = self.results_dir / "domain_summary.csv"
            summary_df.to_csv(summary_file, index=False)
        
        # Save overall stats - 전체 통계 저장
        if results['overall_stats']:
            stats_file = self.results_dir / "overall_stats.json"
            with open(stats_file, 'w') as f:
                json.dump(results['overall_stats'], f, indent=2)
        
        print(f"Results saved to {self.results_dir}")
        
    def _print_summary(self, results: Dict[str, Any]):
        """Print benchmark summary - 벤치마크 요약 출력"""
        print(f"\n{'='*60}")
        print("RECBASE BENCHMARK SUMMARY")
        print(f"{'='*60}")
        
        overall_stats = results['overall_stats']
        
        if overall_stats:
            print(f"Successful domains: {overall_stats['num_successful_domains']}/{overall_stats['num_total_domains']}")
            print(f"Success rate: {overall_stats['success_rate']:.2%}")
            print(f"Overall AUC: {overall_stats.get('mean_auc', 0):.4f} ± {overall_stats.get('std_auc', 0):.4f}")
            print(f"Overall HR@10: {overall_stats.get('mean_hr@10', 0):.4f} ± {overall_stats.get('std_hr@10', 0):.4f}")
            print(f"Overall NDCG@10: {overall_stats.get('mean_ndcg@10', 0):.4f} ± {overall_stats.get('std_ndcg@10', 0):.4f}")
            
            if 'mean_latency' in overall_stats:
                print(f"Average latency: {overall_stats['mean_latency']:.4f}s ± {overall_stats.get('std_latency', 0):.4f}s")
        
        print("\nPer-domain results:")
        print("-" * 100)
        print(f"{'Domain':<15} {'AUC':<8} {'HR@1':<8} {'HR@5':<8} {'HR@10':<8} {'HR@20':<8} {'NDCG@10':<8} {'MRR':<8}")
        print("-" * 100)
        
        for summary in results['domain_summaries']:
            if 'auc' in summary:
                print(f"{summary['domain']:<15} "
                      f"{summary['auc']:<8.4f} "
                      f"{summary['hr@1']:<8.4f} "
                      f"{summary['hr@5']:<8.4f} "
                      f"{summary['hr@10']:<8.4f} "
                      f"{summary['hr@20']:<8.4f} "
                      f"{summary['ndcg@10']:<8.4f} "
                      f"{summary['mrr']:<8.4f}")
        
        print("-" * 100)
        
        # Print comparison results if available - 가능한 경우 비교 결과 출력
        if results.get('comparison_results'):
            comparison_summary = results['comparison_results']['summary']
            print(f"\nComparison with baseline:")
            print(f"Improved domains: {comparison_summary.get('improved_domains', 0)}")
            print(f"Degraded domains: {comparison_summary.get('degraded_domains', 0)}")
            print(f"Unchanged domains: {comparison_summary.get('unchanged_domains', 0)}")
            
            for metric in ['auc', 'hr@10', 'ndcg@10']:
                avg_key = f'avg_{metric}_improvement'
                if avg_key in comparison_summary:
                    improvement = comparison_summary[avg_key]
                    print(f"Average {metric.upper()} improvement: {improvement:.2%}")

class BenchmarkRunner:
    """
    Utility class for running benchmarks with different configurations
    
    YAGNI: Basic benchmark runner, add advanced scheduling later
    다양한 설정으로 벤치마크를 실행하기 위한 유틸리티 클래스
    """
    
    @staticmethod
    def run_ablation_study(base_config: BenchmarkConfig, 
                          variations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Run ablation study with different configurations
        
        Input: Base configuration, list of variations
        Output: Results for each configuration
        
        다양한 설정으로 어블레이션 연구 실행
        """
        all_results = {}
        
        for i, variation in enumerate(variations):
            print(f"\nRunning variation {i+1}/{len(variations)}: {variation}")
            
            # Create modified config - 수정된 설정 생성
            config = BenchmarkConfig(**{**base_config.__dict__, **variation})
            config.results_dir = f"{base_config.results_dir}/variation_{i+1}"
            
            # Run benchmark - 벤치마크 실행
            benchmark = RecBaseBenchmark(config)
            results = benchmark.run_benchmark()
            
            variation_name = variation.get('name', f'variation_{i+1}')
            all_results[variation_name] = results
        
        return all_results
    
    @staticmethod
    def compare_models(model_configs: List[Dict[str, str]], 
                      base_benchmark_config: BenchmarkConfig) -> Dict[str, Any]:
        """
        Compare multiple models on the same benchmark
        
        Input: List of model configurations, base benchmark config
        Output: Comparison results
        
        동일한 벤치마크에서 여러 모델 비교
        """
        model_results = {}
        
        for model_config in model_configs:
            model_name = model_config.get('name', 'unnamed_model')
            print(f"\nEvaluating model: {model_name}")
            
            # Create config for this model - 이 모델에 대한 설정 생성
            config = BenchmarkConfig(
                model_path=model_config['model_path'],
                tokenizer_path=model_config['tokenizer_path'],
                eval_config=base_benchmark_config.eval_config,
                test_datasets=base_benchmark_config.test_datasets,
                results_dir=f"{base_benchmark_config.results_dir}/{model_name}"
            )
            
            # Run benchmark - 벤치마크 실행
            benchmark = RecBaseBenchmark(config)
            results = benchmark.run_benchmark()
            
            model_results[model_name] = results
        
        # Compare results - 결과 비교
        comparison = BenchmarkRunner._compare_model_results(model_results)
        
        return {
            'model_results': model_results,
            'comparison': comparison
        }
    
    @staticmethod
    def _compare_model_results(model_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compare results across different models
        
        Input: Dictionary of model results
        Output: Comparison analysis
        
        다양한 모델에 걸쳐 결과 비교
        """
        if len(model_results) < 2:
            return {}
        
        # Extract overall stats for each model - 각 모델에 대한 전체 통계 추출
        model_stats = {}
        for model_name, results in model_results.items():
            model_stats[model_name] = results.get('overall_stats', {})
        
        # Find best performing model for each metric - 각 메트릭에 대해 가장 성능이 좋은 모델 찾기
        metrics = ['mean_auc', 'mean_hr@10', 'mean_ndcg@10', 'mean_mrr']
        best_models = {}
        
        for metric in metrics:
            best_score = -1
            best_model = None
            
            for model_name, stats in model_stats.items():
                score = stats.get(metric, 0)
                if score > best_score:
                    best_score = score
                    best_model = model_name
            
            if best_model:
                best_models[metric] = {
                    'model': best_model,
                    'score': best_score
                }
        
        return {
            'model_stats': model_stats,
            'best_models': best_models,
            'ranking': BenchmarkRunner._rank_models(model_stats)
        }
    
    @staticmethod
    def _rank_models(model_stats: Dict[str, Dict[str, float]]) -> List[Dict[str, Any]]:
        """
        Rank models by overall performance
        
        Input: Model statistics
        Output: Ranked list of models
        
        전체 성능으로 모델 순위 매기기
        """
        if not model_stats:
            return []
        
        # Compute composite score (simple average of key metrics)
        # 복합 점수 계산 (핵심 메트릭의 단순 평균)
        key_metrics = ['mean_auc', 'mean_hr@10', 'mean_ndcg@10']
        model_scores = []
        
        for model_name, stats in model_stats.items():
            scores = [stats.get(metric, 0) for metric in key_metrics]
            composite_score = np.mean(scores) if scores else 0
            
            model_scores.append({
                'model': model_name,
                'composite_score': composite_score,
                'individual_scores': {metric: stats.get(metric, 0) for metric in key_metrics}
            })
        
        # Sort by composite score - 복합 점수로 정렬
        model_scores.sort(key=lambda x: x['composite_score'], reverse=True)
        
        return model_scores

