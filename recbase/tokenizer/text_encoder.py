from __future__ import annotations

from typing import List, Optional


class TextEncoder:  # lightweight wrapper with lazy backend
    """Convert formatted item text to continuous embeddings.

    By default uses Hugging Face Transformers. If the environment lacks
    transformers/torch, you can pass backend="dummy" to use a simple
    deterministic hashing-based encoder for testing.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim: int = 384,
        freeze_encoder: bool = True,
        backend: str = "hf",
    ) -> None:
        self.embedding_dim = embedding_dim
        self.backend = backend

        if backend == "hf":
            try:
                from transformers import AutoModel, AutoTokenizer  # type: ignore
                import torch  # type: ignore
            except Exception as e:  # pragma: no cover - import guard
                raise ImportError(
                    "Transformers and torch are required for TextEncoder backend='hf'"
                ) from e
            self._torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.encoder = AutoModel.from_pretrained(model_name)
            if freeze_encoder:
                for p in self.encoder.parameters():
                    p.requires_grad = False
            enc_dim = self.encoder.config.hidden_size
            if enc_dim != embedding_dim:
                import torch.nn as nn  # type: ignore

                self.projection = nn.Linear(enc_dim, embedding_dim)
            else:
                from torch.nn import Identity  # type: ignore

                self.projection = Identity()
        elif backend == "dummy":
            # No heavy deps; will use a simple hasher to map to R^d
            self._torch = None
            self.tokenizer = None
            self.encoder = None
            self.projection = None
        else:
            raise ValueError("backend must be one of {'hf','dummy'}")

    def _encode_hf(self, texts: List[str], max_length: int = 512):
        torch = self._torch  # type: ignore[assignment]
        encoded = self.tokenizer(
            texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        with torch.no_grad():
            outputs = self.encoder(**encoded)
        embeddings = outputs.last_hidden_state[:, 0]
        embeddings = self.projection(embeddings)
        return embeddings

    def _encode_dummy(self, texts: List[str]):
        # Deterministic hashing to a fixed-size vector using stdlib only
        import hashlib
        import math
        import array

        out = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            # Repeat hash bytes to fill embedding_dim, map to [-1,1]
            needed = self.embedding_dim
            buf = bytearray()
            while len(buf) < needed * 4:
                buf.extend(h)
            # Interpret as 32-bit integers
            ints = array.array("I")
            ints.frombytes(bytes(buf[: needed * 4]))
            vec = [((x / 2**32) * 2.0 - 1.0) for x in ints]
            out.append(vec)
        # Convert to torch tensor if available, else list of lists
        try:
            import torch  # type: ignore

            return torch.tensor(out, dtype=torch.float32)
        except Exception:
            return out  # type: ignore[return-value]

    def __call__(self, texts: List[str], max_length: int = 512):
        return self.forward(texts, max_length=max_length)

    def forward(self, texts: List[str], max_length: int = 512):
        if self.backend == "hf":
            return self._encode_hf(texts, max_length=max_length)
        return self._encode_dummy(texts)

    def encode_batch(self, texts: List[str], batch_size: int = 32):
        if self.backend == "hf":
            import torch  # type: ignore

            chunks = []
            for i in range(0, len(texts), batch_size):
                chunks.append(self._encode_hf(texts[i : i + batch_size]))
            return torch.cat(chunks, dim=0)
        # dummy backend, just process all
        return self._encode_dummy(texts)

