from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict
from recbase.data.schema import InteractionRecord, ItemRecord, UnifiedSchema


class DataPreprocessor:
    """Convert raw datasets to the unified RecBase format.

    This implementation prefers pandas/pyarrow if available; otherwise it
    falls back to pure-Python and CSV outputs.
    """

    def __init__(self, config: Dict | None = None) -> None:
        self.config = config or {
            "max_sequence_length": 50,
            "min_interactions": 5,
            "text_max_length": 512,
        }
        
        # Polars 프로세서 초기화 (필수)
        try:
            from recbase.data.polars_processor import PolarsDataProcessor
            self.polars_processor = PolarsDataProcessor(config)
            print("🚀 RecBase Polars 고성능 엔진 초기화 완료")
        except ImportError as e:
            raise ImportError(
                "Polars is required for RecBase data processing. "
                "Install with: uv add 'polars[pyarrow,fsspec]>=0.20.0'"
            ) from e

    def preprocess_dataset(self, raw_dir: Path, dataset_name: str, output_dir: Path) -> Dict[str, Path]:
        """Polars 기반 고성능 데이터 전처리"""
        output_dir = Path(output_dir)
        raw_dir = Path(raw_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"🚀 Polars 고성능 모드로 {dataset_name} 전처리 중...")
        
        # Polars 로더 매핑 (실제 작동하는 데이터셋)
        polars_loaders = {
            # ✅ 검증완료 데이터셋 (기존)
            "movielens-1m": self.polars_processor.load_movielens_1m,
            "movielens-25m": self.polars_processor.load_movielens_25m,
            "last-fm": self.polars_processor.load_lastfm,
            
            # ⚠️ 수동 다운로드 데이터셋
            "amazon-books": lambda path: self.polars_processor.load_amazon_format(path / "Books_5.json"),
            
            # 🤗 HuggingFace 데이터셋 (새로 추가)
            "amazon-polarity": self.polars_processor.load_amazon_polarity,
            "yelp-reviews": self.polars_processor.load_yelp_reviews,
            "imdb-reviews": self.polars_processor.load_imdb_reviews,
            
            # 비활성화된 데이터셋들 (404 오류로 다운로드 불가)
            # "amazon-music": lambda path: self.polars_processor.load_amazon_format(path / "CDs_and_Vinyl.json"),
            # "amazon-electronics": lambda path: self.polars_processor.load_amazon_format(path / "Electronics_5.json"),
            # "amazon-games": lambda path: self.polars_processor.load_amazon_format(path / "Video_Games.json"),
            # "amazon-clothing": lambda path: self.polars_processor.load_amazon_format(path / "Clothing_Shoes_and_Jewelry.json"),
            # "amazon-food": lambda path: self.polars_processor.load_amazon_format(path / "Grocery_and_Gourmet_Food.json"),
        }
        
        if dataset_name not in polars_loaders:
            # 지원되지 않는 데이터셋의 경우 pandas 폴백 대신 에러
            available = list(polars_loaders.keys())
            raise NotImplementedError(
                f"Dataset '{dataset_name}' not supported. "
                f"Available datasets: {available}"
            )
        
        # Polars로 데이터 로드
        interactions_df, items_df = polars_loaders[dataset_name](raw_dir)
        
        # 메모리 최적화
        interactions_df = self.polars_processor.optimize_dtypes(interactions_df)
        items_df = self.polars_processor.optimize_dtypes(items_df)
        
        # 데이터 변환
        interactions = self.polars_processor.convert_interactions(interactions_df, dataset_name)
        items = self.polars_processor.convert_items(items_df, dataset_name)
        items = self._format_item_texts(items)
        sequences = self._build_user_sequences(interactions)
        
        # 저장
        paths = self._save_preprocessed_data(interactions, items, sequences, output_dir, dataset_name)
        print(f"✅ Polars로 {dataset_name} 전처리 완료!")
        return paths

    # 기존 pandas 로더들 제거됨 - Polars로 완전 대체

    # Converters
    def _convert_interactions(self, df, dataset_name: str) -> List[InteractionRecord]:
        interactions: List[InteractionRecord] = []
        for _, row in df.iterrows():  # type: ignore[attr-defined]
            record = InteractionRecord(
                user_id=str(row["user_id"]),
                item_id=str(row["item_id"]),
                timestamp=int(row["timestamp"]),
                label=1,
                domain=dataset_name.split("-")[0],
            )
            interactions.append(record)
        return interactions

    def _convert_items(self, df, dataset_name: str) -> List[ItemRecord]:
        items: List[ItemRecord] = []
        # iterrows use as above to keep consistent with pandas
        for _, row in df.iterrows():  # type: ignore[attr-defined]
            categories: List[str] = []
            genres = row.get("genres") if hasattr(row, "get") else row["genres"]
            if genres is not None:
                categories = str(genres).split("|")[:4]

            record = ItemRecord(
                item_id=str(row["item_id"]),
                title=str(row.get("title", f"Item_{row['item_id']}")) if hasattr(row, "get") else str(row["title"]),
                description=str(row.get("description", "")) if hasattr(row, "get") else "",
                categories=categories,
            )
            items.append(record)
        return items

    def _format_item_texts(self, items: List[ItemRecord]) -> List[ItemRecord]:
        for item in items:
            text = item.format_text()
            if len(text) > self.config["text_max_length"]:
                item.formatted_text = text[: self.config["text_max_length"]]
        return items

    def _build_user_sequences(self, interactions: List[InteractionRecord]) -> Dict[str, List[str]]:
        # Convert to list of dicts for grouping
        rows = [
            {"user_id": r.user_id, "item_id": r.item_id, "timestamp": r.timestamp}
            for r in interactions
        ]
        rows.sort(key=lambda x: (x["user_id"], x["timestamp"]))

        user_sequences: Dict[str, List[str]] = {}
        for row in rows:
            seq = user_sequences.setdefault(row["user_id"], [])
            seq.append(row["item_id"])

        # Apply length filters
        filtered: Dict[str, List[str]] = {}
        for user_id, seq in user_sequences.items():
            if len(seq) >= self.config["min_interactions"]:
                if len(seq) > self.config["max_sequence_length"]:
                    seq = seq[-self.config["max_sequence_length"] :]
                filtered[user_id] = seq
        return filtered

    # Persistence
    def _save_preprocessed_data(
        self,
        interactions: List[InteractionRecord],
        items: List[ItemRecord],
        sequences: Dict[str, List[str]],
        output_dir: Path,
        dataset_name: str,
    ) -> Dict[str, Path]:
        import json

        interactions_rows = [
            {
                "user_id": r.user_id,
                "item_id": r.item_id,
                "timestamp": r.timestamp,
                "label": r.label,
                "domain": r.domain,
            }
            for r in interactions
        ]
        items_rows = [
            {
                "item_id": r.item_id,
                "title": r.title,
                "description": r.description,
                "categories": "|".join(r.categories or []),
                "formatted_text": r.formatted_text or "",
            }
            for r in items
        ]
        sequences_rows = [
            {"user_id": user_id, "sequence": "|".join(seq)}
            for user_id, seq in sequences.items()
        ]

        paths: Dict[str, Path] = {}
        # Prefer Parquet via pandas if available; fall back to CSV
        try:
            import pandas as pd  # type: ignore

            interactions_df = pd.DataFrame(interactions_rows)
            items_df = pd.DataFrame(items_rows)
            sequences_df = pd.DataFrame(sequences_rows)

            paths["interactions"] = output_dir / f"{dataset_name}_interactions.parquet"
            paths["items"] = output_dir / f"{dataset_name}_items.parquet"
            paths["sequences"] = output_dir / f"{dataset_name}_sequences.parquet"

            interactions_df.to_parquet(paths["interactions"])  # requires pyarrow/fastparquet
            items_df.to_parquet(paths["items"])  # same
            sequences_df.to_parquet(paths["sequences"])  # same
        except Exception:
            # CSV fallback
            paths["interactions"] = output_dir / f"{dataset_name}_interactions.csv"
            paths["items"] = output_dir / f"{dataset_name}_items.csv"
            paths["sequences"] = output_dir / f"{dataset_name}_sequences.csv"

            self._write_csv(paths["interactions"], interactions_rows, [
                "user_id",
                "item_id",
                "timestamp",
                "label",
                "domain",
            ])
            self._write_csv(paths["items"], items_rows, [
                "item_id",
                "title",
                "description",
                "categories",
                "formatted_text",
            ])
            self._write_csv(paths["sequences"], sequences_rows, ["user_id", "sequence"])

        metadata = {
            "dataset_name": dataset_name,
            "num_users": len(sequences),
            "num_items": len(items),
            "num_interactions": len(interactions),
            "config": self.config,
        }
        meta_path = output_dir / f"{dataset_name}_metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2))
        paths["metadata"] = meta_path
        return paths

    def _write_csv(self, path: Path, rows: List[Dict[str, str]], headers: List[str]) -> None:
        import csv

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in headers})

    # 기존 pandas 기반 로더들 모두 제거됨
    # PolarsDataProcessor에서 모든 데이터셋 로딩 처리

