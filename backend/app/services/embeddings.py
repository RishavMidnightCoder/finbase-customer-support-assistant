"""all-MiniLM-L6-v2 running on ONNX, as bundled with ChromaDB."""
import os
from functools import lru_cache
from pathlib import Path

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

MODEL_NAME = "all-MiniLM-L6-v2"

# On a server, keep the model inside the project so it survives from build to run
if os.getenv("MODEL_DIR"):
    backend = Path(__file__).resolve().parents[2]
    ONNXMiniLM_L6_V2.DOWNLOAD_PATH = backend / os.environ["MODEL_DIR"] / MODEL_NAME


@lru_cache(maxsize=1)
def get_embedding_function() -> DefaultEmbeddingFunction:
    """Create the model once and reuse it for indexing and queries."""
    return DefaultEmbeddingFunction()