# CLI Module for RecBase
# RecBase의 CLI 모듈: Typer 기반 현대적 CLI 인터페이스

from recbase.cli.main import app as cli
from recbase.cli.utils import setup_logging, validate_environment, create_default_configs

__all__ = [
    'cli',
    'setup_logging',
    'validate_environment', 
    'create_default_configs'
]

