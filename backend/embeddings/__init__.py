from .base import BaseEmbedder, EmbeddingModelInfo
from .local_models import BGEEmbedder, E5Embedder, InstructorEmbedder
from .openai_embedder import OpenAIEmbedder

__all__ = [
    "BaseEmbedder",
    "EmbeddingModelInfo",
    "BGEEmbedder",
    "E5Embedder",
    "InstructorEmbedder",
    "OpenAIEmbedder",
    "get_all_embedders",
]


def get_all_embedders() -> list[BaseEmbedder]:
    """Return all configured embedders (OpenAI included only when API key is set)."""
    embedders: list[BaseEmbedder] = [
        BGEEmbedder(),
        E5Embedder(),
        InstructorEmbedder(),
    ]
    openai = OpenAIEmbedder()
    if openai.available:
        embedders.append(openai)
    return embedders
