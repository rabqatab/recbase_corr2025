from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import os


class DatasetFetcher:
    """Fetch and cache public datasets used by RecBase.

    Network access may be restricted at runtime; this class provides the
    interface and basic implementation. If downloads fail due to environment
    constraints, users can manually place files under the cache directory and
    re-run; presence checks will succeed.
    """

    SUPPORTED_DATASETS: Dict[str, Dict[str, Any]] = {
        # ✅ 실제 다운로드 가능한 데이터셋만 포함 (2024년 12월 기준)
        # ⚠️ 알림: 논문 요구사항(4.5M 아이템, 35M 상호작용)과 차이 있음
        # 📋 목적: 개발/실험/학습용 (논문 완전 재현은 별도 작업 필요)
        
        # 🎬 영화 도메인 (검증됨)
        "movielens-1m": {
            "url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
            "files": ["ratings.dat", "movies.dat", "users.dat"],
            "domain": "movies",
            "description": "MovieLens 1M movie ratings",
            "stats": {"items": 3883, "interactions": 1000209, "users": 6040},
            "status": "✅ 검증완료"
        },
        "movielens-25m": {
            "url": "https://files.grouplens.org/datasets/movielens/ml-25m.zip",
            "files": ["ratings.csv", "movies.csv", "tags.csv"],
            "domain": "movies",
            "description": "MovieLens 25M movie ratings",
            "stats": {"items": 62423, "interactions": 25000095, "users": 162541},
            "status": "✅ 검증완료"
        },
        
        # 🎵 음악 도메인 (검증됨)
        "last-fm": {
            "url": "http://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip",
            "files": ["user_artists.dat", "artists.dat"],
            "domain": "music",
            "description": "Last.fm music listening data",
            "stats": {"items": 17632, "interactions": 92834, "users": 1892},
            "status": "✅ 검증완료"
        },
        
        # 📚 도서 도메인 
        "amazon-books": {
            "url": "MANUAL_DOWNLOAD",
            "files": ["Books_5.json"],
            "domain": "books",
            "description": "Amazon Books 5-core dataset (manual download required)",
            "manual_instructions": "Visit https://cseweb.ucsd.edu/~jmcauley/datasets.html#amazon_reviews and download Books_5.json.gz, then extract to data/raw/amazon-books/Books_5.json",
            "status": "⚠️ 수동다운로드"
        },
        "amazon-polarity": {
            "url": "HUGGINGFACE",
            "hf_dataset_name": "amazon_polarity",
            "files": ["train.parquet", "test.parquet"],
            "domain": "books",
            "description": "Amazon product reviews (4M reviews, positive/negative labels)",
            "stats": {"items": "~2M", "interactions": "4,000,000", "users": "가상생성"},
            "status": "✅ HF자동"
        },
        
        # 🍽️ 레스토랑/서비스 도메인
        "yelp-reviews": {
            "url": "HUGGINGFACE", 
            "hf_dataset_name": "yelp_review_full",
            "files": ["train.parquet", "test.parquet"],
            "domain": "restaurants",
            "description": "Yelp business reviews (700K reviews, 1-5 star ratings)",
            "stats": {"items": "~350K", "interactions": "700,000", "users": "가상생성"},
            "status": "✅ HF자동"
        },
        
        # 🎬 영화 도메인 (추가)
        "imdb-reviews": {
            "url": "HUGGINGFACE",
            "hf_dataset_name": "imdb", 
            "files": ["train.parquet", "test.parquet"],
            "domain": "movies",
            "description": "IMDb movie reviews (100K reviews, positive/negative labels)",
            "stats": {"items": "~50K", "interactions": "100,000", "users": "가상생성"},
            "status": "✅ HF자동"
        },
        
        # 🎮 게임 도메인 (논문 RecBench)
        "steam-reviews": {
            "url": "HUGGINGFACE",
            "hf_dataset_name": "FronkonGames/steam_reviews",
            "files": ["train.parquet"],
            "domain": "games",
            "description": "Steam game reviews (7.8M reviews, RecBench dataset)",
            "stats": {"items": "15,474", "interactions": "7,793,069", "users": "2,567,538"},
            "status": "✅ HF자동"
        },
        
        # 👗 패션 도메인 (논문 RecBench)
        "hm-fashion": {
            "url": "KAGGLE",
            "kaggle_dataset": "c/h-and-m-personalized-fashion-recommendations", 
            "files": ["transactions_train.csv", "articles.csv", "customers.csv"],
            "domain": "fashion",
            "description": "H&M Personalized Fashion Recommendations (31.8M interactions, RecBench)",
            "stats": {"items": "105,542", "interactions": "31,788,324", "users": "1,371,980"},
            "status": "⚠️ Kaggle수동"
        },
        
        # 🍽️ 레스토랑 도메인 (논문 RecBench - 업그레이드)
        "yelp-full": {
            "url": "YELP_OFFICIAL",
            "official_url": "https://www.yelp.com/dataset/download",
            "files": ["yelp_academic_dataset_review.json", "yelp_academic_dataset_business.json"],
            "domain": "restaurants", 
            "description": "Yelp Open Dataset (8M+ reviews, RecBench dataset)",
            "stats": {"items": "209,393", "interactions": "8,021,122", "users": "1,968,703"},
            "status": "⚠️ 공식수동"
        },
        
        # ❌ 비활성화된 데이터셋들 (404 오류 또는 접근 불가)
        # 향후 작동하는 URL을 찾으면 다시 활성화 예정
        
        # "goodreads": {  # 404 오류
        #     "url": "https://mengtingwan.github.io/data/goodreads.zip",
        #     "status": "❌ 404오류"
        # },
        # "amazon-music": {  # 404 오류
        #     "url": "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/categoryFiles/CDs_and_Vinyl.json.gz",
        #     "status": "❌ 404오류"
        # },
        # "steam": {  # 404 오류
        #     "url": "https://cseweb.ucsd.edu/~jmcauley/datasets/steam/steam_reviews.json.gz",
        #     "status": "❌ 404오류"
        # },
        # "amazon-electronics": {  # 404 오류
        #     "url": "https://jmcauley.ucsd.edu/data/amazon/categoryFilesSmall/Electronics_5.json.gz",
        #     "status": "❌ 404오류"
        # },
        # "amazon-games": {  # 404 오류
        #     "url": "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/categoryFiles/Video_Games.json.gz",
        #     "status": "❌ 404오류"
        # },
        # "amazon-clothing": {  # 404 오류
        #     "url": "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/categoryFiles/Clothing_Shoes_and_Jewelry.json.gz",
        #     "status": "❌ 404오류"
        # },
        # "amazon-food": {  # 404 오류
        #     "url": "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/categoryFiles/Grocery_and_Gourmet_Food.json.gz",
        #     "status": "❌ 404오류"
        # },
        # "mind": {  # 접근 제한
        #     "url": "https://mind201910small.blob.core.windows.net/release/MINDsmall_train.zip",
        #     "status": "❌ 접근제한"
        # },
        # "citeulike": {  # 404 오류
        #     "url": "https://github.com/js05212/citeulike-a/raw/master/citeulike-a.zip",
        #     "status": "❌ 404오류"
        # },
    }

    def __init__(self, cache_dir: str = "./data/raw") -> None:
        # 기본 데이터 디렉토리 설정 - 프로젝트 내 저장으로 충분함
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def list_available_datasets(self) -> Dict[str, Any]:
        return self.SUPPORTED_DATASETS

    def fetch_dataset(self, name: str) -> Path:
        """Fetch dataset and return the local directory path.

        If files already exist in the cache, this is a no-op.
        """
        if name not in self.SUPPORTED_DATASETS:
            raise ValueError(
                f"Dataset {name} not supported. Available: {list(self.SUPPORTED_DATASETS.keys())}"
            )

        config = self.SUPPORTED_DATASETS[name]
        dataset_dir = self.cache_dir / name
        dataset_dir.mkdir(parents=True, exist_ok=True)

        if self._all_files_present(dataset_dir, config["files"]):
            return dataset_dir

        url = config["url"]
        
        # 수동 다운로드가 필요한 경우
        if url == "MANUAL_DOWNLOAD":
            instructions = config.get("manual_instructions", "Manual download required")
            error_msg = f"❌ {name} requires manual download.\n\n"
            error_msg += f"📋 Instructions:\n{instructions}\n\n"
            error_msg += f"📁 Target directory: {dataset_dir}\n"
            error_msg += f"📄 Required files: {config['files']}"
            raise RuntimeError(error_msg)
        
        # HuggingFace 데이터셋 다운로드
        if url == "HUGGINGFACE":
            return self._download_huggingface_dataset(name, config, dataset_dir)
        
        # Kaggle 데이터셋 다운로드
        if url == "KAGGLE":
            return self._download_kaggle_dataset(name, config, dataset_dir)
        
        # Yelp 공식 데이터셋 다운로드
        if url == "YELP_OFFICIAL":
            return self._download_yelp_official_dataset(name, config, dataset_dir)
        
        try:
            self._download_and_extract(url, dataset_dir, config["files"])
        except Exception as e:
            # Best-effort: if network restricted, instruct to place files manually
            raise RuntimeError(
                f"Failed to download {name} from {url}. Place required files {config['files']} "
                f"in {dataset_dir} manually and re-run. Original error: {e}"
            )

        if not self._all_files_present(dataset_dir, config["files"]):
            raise FileNotFoundError(
                f"Missing files after download: {config['files']} in {dataset_dir}"
            )

        return dataset_dir

    def _all_files_present(self, root: Path, files: Any) -> bool:
        return all((root / f).exists() for f in files)
    
    def _download_huggingface_dataset(self, name: str, config: Dict[str, Any], dataset_dir: Path) -> Path:
        """HuggingFace 데이터셋 다운로드 및 변환"""
        try:
            from datasets import load_dataset
            import pandas as pd
            
            hf_name = config["hf_dataset_name"]
            print(f"🤗 HuggingFace에서 {hf_name} 다운로드 중...")
            
            # HuggingFace 데이터셋 로드
            dataset = load_dataset(hf_name)
            
            # train/test 분할로 저장
            for split_name, split_data in dataset.items():
                if split_name in ['train', 'test']:
                    # Pandas DataFrame으로 변환
                    df = split_data.to_pandas()
                    
                    # Parquet 형식으로 저장
                    output_file = dataset_dir / f"{split_name}.parquet"
                    df.to_parquet(output_file, index=False)
                    print(f"✅ {split_name} 분할 저장: {len(df):,}개 레코드 → {output_file}")
            
            print(f"🎉 HuggingFace 데이터셋 {name} 다운로드 완료!")
            return dataset_dir
            
        except ImportError:
            raise RuntimeError(
                f"HuggingFace datasets library required for {name}. "
                "Install with: uv add datasets"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to download HuggingFace dataset {name}: {e}")
    
    def _flatten_extracted_files(self, target_dir: Path, expected_files: list) -> None:
        """
        ZIP 압축 해제 후 중첩된 디렉토리에서 파일들을 최상위로 이동
        
        MovieLens와 같은 데이터셋은 ml-1m/ 디렉토리 안에 파일들이 들어있어서
        이를 target_dir 바로 아래로 이동시켜야 함
        """
        import shutil
        
        # 예상 파일들이 이미 올바른 위치에 있는지 확인
        if self._all_files_present(target_dir, expected_files):
            return
        
        # 하위 디렉토리에서 파일 찾기
        for item in target_dir.iterdir():
            if item.is_dir():
                # 하위 디렉토리에서 예상 파일들 찾기
                found_files = []
                for expected_file in expected_files:
                    file_path = item / expected_file
                    if file_path.exists():
                        found_files.append(file_path)
                
                # 모든 예상 파일이 하위 디렉토리에 있으면 이동
                if len(found_files) == len(expected_files):
                    for file_path in found_files:
                        target_path = target_dir / file_path.name
                        shutil.move(str(file_path), str(target_path))
                    
                    # 빈 디렉토리 제거 시도
                    try:
                        item.rmdir()
                    except OSError:
                        pass  # 디렉토리가 비어있지 않으면 그대로 둠
                    
                    break

    def _download_and_extract(self, url: str, target_dir: Path, expected_files: list) -> None:
        """Download a file/zip and extract when applicable.

        Uses only stdlib to avoid hard deps.
        """
        import urllib.request
        import shutil
        import zipfile

        target_dir.mkdir(parents=True, exist_ok=True)
        filename = url.split("/")[-1]
        tmp_path = target_dir / filename

        with urllib.request.urlopen(url) as resp, open(tmp_path, "wb") as f:
            shutil.copyfileobj(resp, f)

        # 압축 파일 처리
        if str(tmp_path).lower().endswith(".zip"):
            with zipfile.ZipFile(tmp_path, "r") as zf:
                zf.extractall(target_dir)
            
            # ZIP 압축 해제 후 파일들을 올바른 위치로 이동
            self._flatten_extracted_files(target_dir, expected_files)
            
        elif str(tmp_path).lower().endswith(".gz"):
            import gzip
            # .gz 파일 압축 해제
            output_file = target_dir / tmp_path.stem
            with gzip.open(tmp_path, 'rb') as f_in:
                with open(output_file, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
        
        elif str(tmp_path).lower().endswith((".tar", ".tar.gz", ".tgz")):
            import tarfile
            with tarfile.open(tmp_path, "r:*") as tf:
                tf.extractall(target_dir)
            
            # TAR 압축 해제 후 파일들을 올바른 위치로 이동
            self._flatten_extracted_files(target_dir, expected_files)
        
        # 압축 파일 정리
        try:
            os.remove(tmp_path)
        except OSError:
            pass

