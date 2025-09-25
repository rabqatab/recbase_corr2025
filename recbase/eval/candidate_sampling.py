# Candidate sampling for evaluation
# 평가를 위한 후보 샘플링: 네거티브 샘플링과 후보 선택 전략

import numpy as np
import pandas as pd
from typing import List, Dict, Set, Optional, Tuple
from pathlib import Path
import random
from collections import defaultdict

class CandidateSampler:
    """
    Candidate sampling strategies for recommendation evaluation
    
    YAGNI: Basic sampling strategies, add advanced methods later
    추천 평가를 위한 후보 샘플링 전략: 기본 샘플링 전략, 나중에 고급 방법 추가
    """
    
    def __init__(self, items_df: pd.DataFrame, interactions_df: Optional[pd.DataFrame] = None):
        """
        Initialize candidate sampler
        
        Input: Items dataframe, optional interactions dataframe
        후보 샘플러 초기화: 아이템 데이터프레임, 선택적 상호작용 데이터프레임
        """
        self.items_df = items_df
        self.interactions_df = interactions_df
        
        # Get all available items - 모든 사용 가능한 아이템 가져오기
        self.all_items = set(items_df['item_id'].unique())
        
        # Build user interaction history if available - 사용 가능한 경우 사용자 상호작용 기록 구축
        self.user_items = defaultdict(set)
        if interactions_df is not None:
            for _, row in interactions_df.iterrows():
                self.user_items[row['user_id']].add(row['item_id'])
        
        # Compute item popularity for popularity-based sampling - 인기도 기반 샘플링을 위한 아이템 인기도 계산
        self.item_popularity = self._compute_item_popularity()
        
    def _compute_item_popularity(self) -> Dict[str, int]:
        """
        Compute item popularity based on interaction frequency
        
        Output: Dictionary mapping item_id to popularity count
        상호작용 빈도에 기반한 아이템 인기도 계산
        """
        popularity = defaultdict(int)
        
        if self.interactions_df is not None:
            for _, row in self.interactions_df.iterrows():
                popularity[row['item_id']] += 1
        else:
            # If no interactions, assume uniform popularity - 상호작용이 없으면 균등한 인기도 가정
            for item_id in self.all_items:
                popularity[item_id] = 1
        
        return dict(popularity)
    
    def random_sampling(self, user_id: str, positive_item: str, 
                       num_negatives: int = 99) -> List[str]:
        """
        Random negative sampling
        
        Input: User ID, positive item, number of negative samples
        Output: List of negative item IDs
        
        무작위 네거티브 샘플링: 사용자 ID, 긍정 아이템, 네거티브 샘플 수
        """
        # Get items to exclude (user's history + positive item)
        # 제외할 아이템 (사용자 기록 + 긍정 아이템)
        exclude_items = self.user_items.get(user_id, set()).copy()
        exclude_items.add(positive_item)
        
        # Get candidate items - 후보 아이템 가져오기
        candidate_items = list(self.all_items - exclude_items)
        
        if len(candidate_items) < num_negatives:
            # Not enough candidates, return all available - 후보가 충분하지 않으면 사용 가능한 모든 것 반환
            return candidate_items
        
        # Random sample - 무작위 샘플
        return random.sample(candidate_items, num_negatives)
    
    def popularity_sampling(self, user_id: str, positive_item: str, 
                          num_negatives: int = 99, 
                          popularity_weight: float = 0.8) -> List[str]:
        """
        Popularity-biased negative sampling
        
        Input: User ID, positive item, number of negatives, popularity weight
        Output: List of negative item IDs
        
        인기도 편향 네거티브 샘플링: 인기 아이템을 더 많이 샘플링
        """
        # Get items to exclude - 제외할 아이템
        exclude_items = self.user_items.get(user_id, set()).copy()
        exclude_items.add(positive_item)
        
        # Get candidate items with their popularity - 인기도와 함께 후보 아이템 가져오기
        candidate_items = []
        candidate_weights = []
        
        for item_id in self.all_items - exclude_items:
            candidate_items.append(item_id)
            popularity = self.item_popularity.get(item_id, 1)
            # Weight combines popularity and random factor - 가중치는 인기도와 무작위 요소 결합
            weight = popularity_weight * popularity + (1 - popularity_weight)
            candidate_weights.append(weight)
        
        if len(candidate_items) < num_negatives:
            return candidate_items
        
        # Weighted sampling - 가중치 샘플링
        probabilities = np.array(candidate_weights) / sum(candidate_weights)
        
        selected_indices = np.random.choice(
            len(candidate_items), 
            size=num_negatives, 
            replace=False, 
            p=probabilities
        )
        
        return [candidate_items[i] for i in selected_indices]
    
    def hard_negative_sampling(self, user_id: str, positive_item: str, 
                             num_negatives: int = 99,
                             similarity_threshold: float = 0.7) -> List[str]:
        """
        Hard negative sampling (items similar to positive but not interacted)
        
        Input: User ID, positive item, number of negatives, similarity threshold
        Output: List of negative item IDs
        
        YAGNI: Placeholder for hard negative sampling, implement similarity later
        하드 네거티브 샘플링: 긍정과 비슷하지만 상호작용하지 않은 아이템
        """
        # For now, fallback to popularity sampling - 현재는 인기도 샘플링으로 대체
        # TODO: Implement actual similarity-based hard negative sampling
        return self.popularity_sampling(user_id, positive_item, num_negatives)
    
    def stratified_sampling(self, user_id: str, positive_item: str, 
                          num_negatives: int = 99,
                          strata_ratios: Dict[str, float] = None) -> List[str]:
        """
        Stratified negative sampling across item categories
        
        Input: User ID, positive item, number of negatives, strata ratios
        Output: List of negative item IDs
        
        카테고리별 계층 네거티브 샘플링: 아이템 카테고리에 따른 계층 샘플링
        """
        if strata_ratios is None:
            strata_ratios = {'popular': 0.3, 'medium': 0.4, 'unpopular': 0.3}
        
        # Get items to exclude - 제외할 아이템
        exclude_items = self.user_items.get(user_id, set()).copy()
        exclude_items.add(positive_item)
        
        # Categorize items by popularity - 인기도에 따라 아이템 분류
        candidate_items = list(self.all_items - exclude_items)
        popularities = [self.item_popularity.get(item, 1) for item in candidate_items]
        
        if not popularities:
            return []
        
        # Define popularity thresholds - 인기도 임계값 정의
        pop_sorted = sorted(popularities)
        low_threshold = np.percentile(pop_sorted, 33)
        high_threshold = np.percentile(pop_sorted, 67)
        
        # Categorize items - 아이템 분류
        popular_items = []
        medium_items = []
        unpopular_items = []
        
        for item, pop in zip(candidate_items, popularities):
            if pop >= high_threshold:
                popular_items.append(item)
            elif pop >= low_threshold:
                medium_items.append(item)
            else:
                unpopular_items.append(item)
        
        # Sample from each stratum - 각 계층에서 샘플링
        selected_items = []
        
        for stratum_name, ratio in strata_ratios.items():
            target_count = int(num_negatives * ratio)
            
            if stratum_name == 'popular' and popular_items:
                count = min(target_count, len(popular_items))
                selected_items.extend(random.sample(popular_items, count))
            elif stratum_name == 'medium' and medium_items:
                count = min(target_count, len(medium_items))
                selected_items.extend(random.sample(medium_items, count))
            elif stratum_name == 'unpopular' and unpopular_items:
                count = min(target_count, len(unpopular_items))
                selected_items.extend(random.sample(unpopular_items, count))
        
        # Fill remaining slots with random sampling if needed
        # 필요한 경우 남은 슬롯을 무작위 샘플링으로 채우기
        if len(selected_items) < num_negatives:
            remaining_items = list(set(candidate_items) - set(selected_items))
            remaining_count = min(num_negatives - len(selected_items), len(remaining_items))
            if remaining_count > 0:
                selected_items.extend(random.sample(remaining_items, remaining_count))
        
        return selected_items[:num_negatives]
    
    def get_sampling_strategy(self, strategy_name: str) -> callable:
        """
        Get sampling function by name
        
        Input: Strategy name
        Output: Sampling function
        
        샘플링 전략 이름으로 함수 가져오기
        """
        strategies = {
            'random': self.random_sampling,
            'popularity': self.popularity_sampling,
            'hard_negative': self.hard_negative_sampling,
            'stratified': self.stratified_sampling
        }
        
        if strategy_name not in strategies:
            raise ValueError(f"Unknown sampling strategy: {strategy_name}. Available: {list(strategies.keys())}")
        
        return strategies[strategy_name]

class EvaluationCandidateGenerator:
    """
    Generate candidate sets for evaluation
    
    YAGNI: Basic candidate generation, add advanced filtering later
    평가를 위한 후보 집합 생성: 기본 후보 생성, 나중에 고급 필터링 추가
    """
    
    def __init__(self, sampler: CandidateSampler):
        self.sampler = sampler
    
    def generate_test_cases(self, test_interactions: List[Dict], 
                          sampling_strategy: str = 'random',
                          num_negatives: int = 99) -> List[Dict]:
        """
        Generate test cases with negative candidates
        
        Input: Test interactions, sampling strategy, number of negatives
        Output: List of test cases with candidates
        
        네거티브 후보와 함께 테스트 케이스 생성
        """
        sampling_func = self.sampler.get_sampling_strategy(sampling_strategy)
        test_cases = []
        
        for interaction in test_interactions:
            user_id = interaction['user_id']
            positive_item = interaction['item_id']
            
            # Generate negative candidates - 네거티브 후보 생성
            negative_items = sampling_func(
                user_id=user_id,
                positive_item=positive_item,
                num_negatives=num_negatives
            )
            
            # Create test case - 테스트 케이스 생성
            test_case = {
                'user_id': user_id,
                'positive_item': positive_item,
                'negative_items': negative_items,
                'all_candidates': [positive_item] + negative_items,
                'target_index': 0  # Positive item is always at index 0
            }
            
            test_cases.append(test_case)
        
        return test_cases
    
    def filter_candidates_by_criteria(self, candidates: List[str], 
                                    criteria: Dict[str, any]) -> List[str]:
        """
        Filter candidates based on criteria
        
        Input: Candidate items, filtering criteria
        Output: Filtered candidate items
        
        YAGNI: Basic filtering, add complex criteria later
        기준에 따라 후보 필터링: 기본 필터링, 나중에 복잡한 기준 추가
        """
        filtered_candidates = candidates.copy()
        
        # Example criteria: minimum popularity, category, etc.
        # 예시 기준: 최소 인기도, 카테고리 등
        if 'min_popularity' in criteria:
            min_pop = criteria['min_popularity']
            filtered_candidates = [
                item for item in filtered_candidates 
                if self.sampler.item_popularity.get(item, 0) >= min_pop
            ]
        
        if 'exclude_categories' in criteria:
            exclude_cats = set(criteria['exclude_categories'])
            # TODO: Implement category filtering when item categories are available
            # 아이템 카테고리가 사용 가능할 때 카테고리 필터링 구현
            pass
        
        return filtered_candidates

