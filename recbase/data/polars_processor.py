"""
Polars-based data processing for RecBase

고성능 데이터 처리를 위한 Polars 기반 모듈
- 메모리 효율성: pandas 대비 50-80% 절약
- 처리 속도: 2-10배 향상
- 멀티코어 자동 활용
- Lazy evaluation 지원
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
import json

try:
    import polars as pl
    POLARS_AVAILABLE = True
except ImportError:
    POLARS_AVAILABLE = False
    pl = None

from recbase.data.schema import InteractionRecord, ItemRecord


class PolarsDataProcessor:
    """
    Polars 기반 고성능 데이터 처리기
    
    Features:
    - Lazy evaluation으로 메모리 효율성 극대화
    - 멀티코어 병렬 처리로 속도 향상
    - Pandas 호환 인터페이스 제공
    - HuggingFace Datasets 브릿지 지원
    """
    
    def __init__(self, config: Dict | None = None) -> None:
        if not POLARS_AVAILABLE:
            raise ImportError(
                "Polars is not installed. Install with: pip install 'polars[pyarrow,fsspec]>=0.20.0'"
            )
        
        self.config = config or {
            "max_sequence_length": 50,
            "min_interactions": 5,
            "text_max_length": 512,
        }
        
        # Polars 설정 최적화
        pl.Config.set_tbl_rows(20)  # 테이블 출력 행 수
        pl.Config.set_tbl_width_chars(120)  # 테이블 너비
        
    # ===== 데이터셋별 Polars 로더들 =====
    
    def load_movielens_1m(self, raw_dir: Path) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """MovieLens 1M 데이터셋 로더 (Polars 최적화)"""
        
        # 평점 데이터 - MovieLens 특수 형식 처리
        import pandas as pd
        
        # Polars가 :: 구분자를 지원하지 않아 pandas로 읽은 후 변환
        ratings_pd = pd.read_csv(
            raw_dir / "ratings.dat",
            sep="::",
            names=["user_id", "item_id", "rating", "timestamp"],
            engine="python"
        )
        ratings_df = pl.from_pandas(ratings_pd).with_columns([
            pl.col("user_id").cast(pl.Int32),
            pl.col("item_id").cast(pl.Int32),
            pl.col("rating").cast(pl.Int8),
            pl.col("timestamp").cast(pl.Int64)
        ])
        
        # 영화 메타데이터 - MovieLens 특수 형식 처리
        movies_pd = pd.read_csv(
            raw_dir / "movies.dat",
            sep="::",
            names=["item_id", "title", "genres"],
            engine="python",
            encoding="latin1"
        )
        movies_df = pl.from_pandas(movies_pd).with_columns([
            pl.col("item_id").cast(pl.Int32),
            pl.col("title").cast(pl.Utf8),
            pl.col("genres").cast(pl.Utf8)
        ])
        
        # 컬럼 표준화 (Polars 방식)
        movies_df = movies_df.rename({"genres": "categories"})
        
        return ratings_df, movies_df
    
    def load_movielens_25m(self, raw_dir: Path) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """MovieLens 25M 데이터셋 로더 (Polars 최적화)"""
        
        # CSV 형식 (25M은 CSV)
        ratings_df = pl.read_csv(
            raw_dir / "ratings.csv",
            dtypes={
                "userId": pl.Int32,
                "movieId": pl.Int32,
                "rating": pl.Float32,
                "timestamp": pl.Int64
            }
        ).rename({
            "userId": "user_id",
            "movieId": "item_id"
        })
        
        movies_df = pl.read_csv(
            raw_dir / "movies.csv",
            dtypes={
                "movieId": pl.Int32,
                "title": pl.Utf8,
                "genres": pl.Utf8
            }
        ).rename({
            "movieId": "item_id",
            "genres": "categories"
        })
        
        return ratings_df, movies_df
    
    def load_lastfm(self, raw_dir: Path) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """Last.fm 데이터셋 로더 (Polars 최적화)"""
        
        # 사용자-아티스트 상호작용 (헤더 있음)
        interactions_df = pl.read_csv(
            raw_dir / "user_artists.dat",
            separator="\t",
            has_header=True,
            schema={
                "userID": pl.Int32,
                "artistID": pl.Int32,
                "weight": pl.Int32
            }
        ).rename({
            "userID": "user_id",
            "artistID": "item_id"
        }).with_columns([
            # Last.fm은 청취 횟수를 binary rating으로 변환
            (pl.col("weight") > 0).cast(pl.Int8).alias("rating"),
            pl.lit(0).cast(pl.Int64).alias("timestamp")  # 시간 정보 없음
        ])
        
        # 아티스트 메타데이터 (헤더 있음) - CSV 파싱 문제 해결
        try:
            artists_df = pl.read_csv(
                raw_dir / "artists.dat",
                separator="\t",
                has_header=True,
                schema={
                    "id": pl.Int32,
                    "name": pl.Utf8,
                    "url": pl.Utf8,
                    "pictureURL": pl.Utf8
                },
                encoding="utf-8",
                quote_char=None,  # 인용부호 비활성화
                ignore_errors=True  # 파싱 오류 무시
            )
        except Exception:
            # Fallback: pandas로 읽은 후 변환
            import pandas as pd
            artists_pd = pd.read_csv(
                raw_dir / "artists.dat",
                sep="\t",
                names=["id", "name", "url", "pictureURL"],
                header=0,
                encoding="utf-8",
                on_bad_lines='skip'
            )
            artists_df = pl.from_pandas(artists_pd)
            
        artists_df = artists_df.rename({
            "id": "item_id",
            "name": "title"
        }).with_columns([
            pl.col("title").alias("description"),  # 설명이 없으므로 제목 복사
            pl.lit("music").alias("categories")
        ])
        
        return interactions_df, artists_df
    
    # ===== HuggingFace 데이터셋 로더들 =====
    
    def load_amazon_polarity(self, raw_dir: Path) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """Amazon Polarity 데이터셋 로더 (HuggingFace) - 가상 사용자 시퀀스 생성"""
        
        # Train/Test 파일 로드
        train_df = pl.read_parquet(raw_dir / "train.parquet")
        test_df = pl.read_parquet(raw_dir / "test.parquet") 
        
        # 전체 데이터 결합
        full_df = pl.concat([train_df, test_df])
        
        # 아이템 ID 생성 (해시 기반)
        full_df = full_df.with_columns([
            (pl.col("title").hash() % 2147483647).cast(pl.Int32).alias("item_id")
        ])
        
        # 가상 사용자 생성: 여러 리뷰를 하나의 사용자에게 할당
        # 사용자당 평균 5-20개의 상호작용을 가지도록 설정
        import random
        random.seed(42)  # 재현 가능한 결과
        
        num_users = len(full_df) // 10  # 40만명의 가상 사용자
        user_ids = []
        
        for i in range(len(full_df)):
            # 파레토 분포를 모방하여 일부 사용자는 많은 리뷰, 대부분은 적은 리뷰
            if i % 1000 == 0:  # 0.1%의 파워 유저
                user_id = i // 50  # 50개씩 할당
            elif i % 100 == 0:  # 1%의 액티브 유저  
                user_id = i // 20  # 20개씩 할당
            else:  # 나머지 일반 유저
                user_id = i // 5   # 5개씩 할당
            user_ids.append(user_id)
        
        # 상호작용 데이터 생성
        interactions_df = full_df.with_columns([
            pl.Series("user_id", user_ids).cast(pl.Int32),
            pl.col("label").cast(pl.Int8).alias("rating"),
            pl.lit(0).cast(pl.Int64).alias("timestamp")
        ]).select(["user_id", "item_id", "rating", "timestamp"])
        
        # 아이템 메타데이터 생성 (title + content)
        items_df = full_df.select([
            pl.col("item_id"),
            pl.col("title"),
            pl.col("content").alias("description"),
            pl.lit("books").alias("categories")
        ]).unique(subset=["item_id"])
        
        print(f"✅ Amazon Polarity: {len(interactions_df):,}개 상호작용, {len(items_df):,}개 아이템, {interactions_df['user_id'].n_unique()}명 사용자")
        
        return interactions_df, items_df
    
    def load_yelp_reviews(self, raw_dir: Path) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """Yelp Reviews 데이터셋 로더 (HuggingFace) - 가상 사용자 시퀀스 생성"""
        
        # Train/Test 파일 로드
        train_df = pl.read_parquet(raw_dir / "train.parquet")
        test_df = pl.read_parquet(raw_dir / "test.parquet")
        
        # 전체 데이터 결합
        full_df = pl.concat([train_df, test_df])
        
        # 아이템 ID 생성 (텍스트 해시 기반)
        full_df = full_df.with_columns([
            (pl.col("text").hash() % 2147483647).cast(pl.Int32).alias("item_id")
        ])
        
        # 가상 사용자 생성: 여러 리뷰를 하나의 사용자에게 할당
        import random
        random.seed(42)
        
        user_ids = []
        for i in range(len(full_df)):
            # 레스토랑 리뷰 패턴: 일부 사용자는 많은 레스토랑 방문
            if i % 500 == 0:  # 0.2%의 푸디
                user_id = i // 30  # 30개 리뷰
            elif i % 50 == 0:  # 2%의 액티브 유저
                user_id = i // 15  # 15개 리뷰
            else:  # 나머지 일반 유저
                user_id = i // 8   # 8개 리뷰
            user_ids.append(user_id)
        
        # 상호작용 데이터 생성
        interactions_df = full_df.with_columns([
            pl.Series("user_id", user_ids).cast(pl.Int32),
            (pl.col("label") + 1).cast(pl.Int8).alias("rating"),  # 0-4 → 1-5 점수로 변환
            pl.lit(0).cast(pl.Int64).alias("timestamp")
        ]).select(["user_id", "item_id", "rating", "timestamp"])
        
        # 아이템 메타데이터 생성 (리뷰 텍스트를 비즈니스 설명으로 사용)
        items_df = full_df.select([
            pl.col("item_id"),
            pl.col("text").str.slice(0, 50).alias("title"),  # 처음 50자를 제목으로
            pl.col("text").alias("description"),
            pl.lit("restaurants").alias("categories")
        ]).unique(subset=["item_id"])
        
        print(f"✅ Yelp Reviews: {len(interactions_df):,}개 상호작용, {len(items_df):,}개 아이템, {interactions_df['user_id'].n_unique()}명 사용자")
        
        return interactions_df, items_df
    
    def load_imdb_reviews(self, raw_dir: Path) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """IMDb Reviews 데이터셋 로더 (HuggingFace) - 가상 사용자 시퀀스 생성"""
        
        # Train/Test 파일 로드  
        train_df = pl.read_parquet(raw_dir / "train.parquet")
        test_df = pl.read_parquet(raw_dir / "test.parquet")
        
        # 전체 데이터 결합
        full_df = pl.concat([train_df, test_df])
        
        # 아이템 ID 생성 (텍스트 해시 기반)
        full_df = full_df.with_columns([
            (pl.col("text").hash() % 2147483647).cast(pl.Int32).alias("item_id")
        ])
        
        # 가상 사용자 생성: 여러 영화 리뷰를 하나의 사용자에게 할당
        import random
        random.seed(42)
        
        user_ids = []
        for i in range(len(full_df)):
            # 영화 애호가 패턴: 일부 사용자는 많은 영화 리뷰 작성
            if i % 200 == 0:  # 0.5%의 영화 매니아
                user_id = i // 25  # 25개 리뷰
            elif i % 25 == 0:  # 4%의 액티브 유저
                user_id = i // 12  # 12개 리뷰
            else:  # 나머지 일반 유저
                user_id = i // 6   # 6개 리뷰
            user_ids.append(user_id)
        
        # 상호작용 데이터 생성
        interactions_df = full_df.with_columns([
            pl.Series("user_id", user_ids).cast(pl.Int32),
            pl.col("label").cast(pl.Int8).alias("rating"),  # 0/1 → binary rating
            pl.lit(0).cast(pl.Int64).alias("timestamp")
        ]).select(["user_id", "item_id", "rating", "timestamp"])
        
        # 아이템 메타데이터 생성 (영화 리뷰를 영화 설명으로 사용)
        items_df = full_df.select([
            pl.col("item_id"),
            pl.col("text").str.slice(0, 50).alias("title"),  # 처음 50자를 제목으로
            pl.col("text").alias("description"),
            pl.lit("movies").alias("categories")
        ]).unique(subset=["item_id"])
        
        print(f"✅ IMDb Reviews: {len(interactions_df):,}개 상호작용, {len(items_df):,}개 아이템, {interactions_df['user_id'].n_unique()}명 사용자")
        
        return interactions_df, items_df
    
    def load_amazon_format(self, json_file: Path) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """Amazon 형식 JSON 데이터셋 공통 로더 (Polars 최적화)"""
        
        # JSON Lines 읽기 - Polars는 streaming을 지원
        try:
            # Polars의 JSON Lines 지원
            df = pl.read_ndjson(json_file)
        except:
            # Fallback: Python으로 읽고 Polars로 변환
            reviews_data = []
            with open(json_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        reviews_data.append(json.loads(line.strip()))
                    except:
                        continue
            df = pl.DataFrame(reviews_data)
        
        # 상호작용 데이터 추출
        interactions_df = df.select([
            pl.col("reviewerID").alias("user_id"),
            pl.col("asin").alias("item_id"),
            pl.col("overall").alias("rating"),
            pl.col("unixReviewTime").alias("timestamp")
        ]).drop_nulls()
        
        # 아이템 메타데이터 추출
        items_df = df.select([
            pl.col("asin").alias("item_id"),
            pl.col("title")
        ]).drop_nulls().unique(subset=["item_id"])
        
        # 설명 추가 (있으면 사용, 없으면 제목 복사)
        if "description" in df.columns:
            desc_df = df.select([
                pl.col("asin").alias("item_id"),
                pl.col("description")
            ]).drop_nulls().unique(subset=["item_id"])
            
            items_df = items_df.join(desc_df, on="item_id", how="left")
            items_df = items_df.with_columns(
                pl.col("description").fill_null(pl.col("title"))
            )
        else:
            items_df = items_df.with_columns(
                pl.col("title").alias("description")
            )
        
        # 카테고리 정보
        if "categories" in df.columns:
            cat_df = df.select([
                pl.col("asin").alias("item_id"),
                pl.col("categories").map_elements(
                    lambda x: ", ".join(x[0]) if x and len(x) > 0 else "unknown"
                ).alias("categories")
            ]).drop_nulls().unique(subset=["item_id"])
            
            items_df = items_df.join(cat_df, on="item_id", how="left")
        else:
            items_df = items_df.with_columns(
                pl.lit("unknown").alias("categories")
            )
        
        return interactions_df, items_df
    
    # ===== 데이터 변환 및 처리 =====
    
    def convert_interactions(self, df: pl.DataFrame, dataset_name: str) -> List[InteractionRecord]:
        """Polars DataFrame을 InteractionRecord 리스트로 변환"""
        
        # 도메인 매핑
        domain_map = {
            "movielens-1m": "movies", "movielens-25m": "movies",
            "amazon-books": "books", "goodreads": "books",
            "last-fm": "music", "amazon-music": "music",
            "steam": "games", "amazon-games": "games",
            "amazon-electronics": "electronics",
            "amazon-clothing": "fashion",
            "amazon-food": "food",
            "mind": "news",
            "citeulike": "academic"
        }
        
        domain = domain_map.get(dataset_name, "unknown")
        
        # Polars의 벡터화 연산 활용
        df_processed = df.with_columns([
            pl.col("rating").cast(pl.Float32),
            pl.lit(1).alias("label"),  # 모든 상호작용을 positive로 간주
            pl.lit(domain).alias("domain")
        ])
        
        # Polars DataFrame을 Python 객체로 변환 (필요시에만)
        records = []
        for row in df_processed.iter_rows(named=True):
            records.append(InteractionRecord(
                user_id=str(row["user_id"]),
                item_id=str(row["item_id"]),
                timestamp=int(row["timestamp"]),
                label=float(row["label"]),
                domain=row["domain"]
            ))
        
        return records
    
    def convert_items(self, df: pl.DataFrame, dataset_name: str) -> List[ItemRecord]:
        """Polars DataFrame을 ItemRecord 리스트로 변환"""
        
        # 필수 컬럼 확인 및 기본값 설정
        if "description" not in df.columns:
            df = df.with_columns(pl.col("title").alias("description"))
        
        if "categories" not in df.columns:
            df = df.with_columns(pl.lit("unknown").alias("categories"))
        
        # Python 객체로 변환
        records = []
        for row in df.iter_rows(named=True):
            categories = row["categories"]
            if isinstance(categories, str):
                categories = [cat.strip() for cat in categories.split("|") if cat.strip()]
            elif not isinstance(categories, list):
                categories = ["unknown"]
            
            records.append(ItemRecord(
                item_id=str(row["item_id"]),
                title=row["title"] or "",
                description=row["description"] or row["title"] or "",
                categories=categories
            ))
        
        return records
    
    # ===== HuggingFace Datasets 브릿지 =====
    
    def to_pandas_for_hf(self, polars_df: pl.DataFrame) -> "pd.DataFrame":
        """Polars DataFrame을 HuggingFace Datasets용 Pandas DataFrame으로 변환"""
        try:
            import pandas as pd
            return polars_df.to_pandas()
        except ImportError:
            raise ImportError("pandas is required for HuggingFace Datasets integration")
    
    # ===== 성능 최적화 유틸리티 =====
    
    def optimize_dtypes(self, df: pl.DataFrame) -> pl.DataFrame:
        """데이터 타입 최적화로 메모리 사용량 감소"""
        
        optimized_df = df
        
        for col in df.columns:
            dtype = df[col].dtype
            
            # 정수형 최적화
            if dtype == pl.Int64:
                max_val = df[col].max()
                min_val = df[col].min()
                
                if min_val >= 0:  # unsigned 가능
                    if max_val < 256:
                        optimized_df = optimized_df.cast({col: pl.UInt8})
                    elif max_val < 65536:
                        optimized_df = optimized_df.cast({col: pl.UInt16})
                    elif max_val < 4294967296:
                        optimized_df = optimized_df.cast({col: pl.UInt32})
                else:  # signed
                    if min_val >= -128 and max_val < 128:
                        optimized_df = optimized_df.cast({col: pl.Int8})
                    elif min_val >= -32768 and max_val < 32768:
                        optimized_df = optimized_df.cast({col: pl.Int16})
                    elif min_val >= -2147483648 and max_val < 2147483648:
                        optimized_df = optimized_df.cast({col: pl.Int32})
            
            # 부동소수점 최적화
            elif dtype == pl.Float64:
                # 대부분의 평점은 Float32로 충분
                optimized_df = optimized_df.cast({col: pl.Float32})
        
        return optimized_df
    
    def lazy_processing_example(self, df: pl.DataFrame) -> pl.LazyFrame:
        """Lazy evaluation 예시 - 대용량 데이터 처리 최적화"""
        
        return (
            df.lazy()
            .filter(pl.col("rating") >= 3.0)  # 높은 평점만
            .group_by("user_id")
            .agg([
                pl.count().alias("interaction_count"),
                pl.col("rating").mean().alias("avg_rating")
            ])
            .filter(pl.col("interaction_count") >= 5)  # 최소 상호작용 수
        )
        # .collect()를 호출해야 실제 실행됨
