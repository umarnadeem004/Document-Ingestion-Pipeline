from .base import BaseVectorDB, QueryResult, VectorDBInfo
from .faiss_db import FaissVectorDB
from .chroma_db import ChromaVectorDB
from .milvus_db import MilvusVectorDB

__all__ = [
    "BaseVectorDB",
    "QueryResult",
    "VectorDBInfo",
    "FaissVectorDB",
    "ChromaVectorDB",
    "MilvusVectorDB",
    "create_vector_db",
]


def create_vector_db(name: str, dimension: int) -> BaseVectorDB:
    factories = {
        "faiss": FaissVectorDB,
        "chroma": ChromaVectorDB,
        "milvus": MilvusVectorDB,
    }
    key = name.lower()
    if key not in factories:
        raise ValueError(f"Unknown vector DB: {name}")
    return factories[key](dimension)
