"""RecBase package.

This package contains the core modules for the RecBase implementation:
- data: dataset fetching, preprocessing, unified schema
- tokenizer: CL-VAE tokenizer with curriculum learning
- models: autoregressive transformer for concept ID sequences

Modules are implemented with minimal viable functionality and import guards
to keep optional heavy dependencies (e.g., torch, transformers) from breaking
basic imports when not installed. Users should install required dependencies
to enable full functionality.
"""

__all__ = [
    "data",
    "tokenizer",
    "models",
]

