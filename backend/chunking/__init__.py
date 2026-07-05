from .base import Chunk
from .fixed_size import chunk_fixed_size
from .recursive import chunk_recursive
from .semantic import chunk_semantic

CHUNKING_STRATEGIES = {
    "fixed_size": chunk_fixed_size,
    "recursive": chunk_recursive,
    "semantic": chunk_semantic,
}

__all__ = [
    "Chunk",
    "chunk_fixed_size",
    "chunk_recursive",
    "chunk_semantic",
    "CHUNKING_STRATEGIES",
]
