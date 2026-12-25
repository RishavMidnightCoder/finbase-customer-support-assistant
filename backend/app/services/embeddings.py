"""all-MiniLM-L6-v2 running on ONNX, as bundled with ChromaDB."""
from functools import lru_cache

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_function() -> DefaultEmbeddingFunction:
    """Create the model once and reuse it for indexing and queries."""
    return DefaultEmbeddingFunction()