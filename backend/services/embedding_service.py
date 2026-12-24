import threading

from core.index_config import EMBEDDING_MODEL_NAME

_MODEL = None
_MODEL_LOCK = threading.Lock()


def get_embedding_model():
    """Lazily load and cache the embedding model in a thread-safe singleton."""
    global _MODEL

    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                from sentence_transformers import SentenceTransformer

                _MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)

    return _MODEL


def generate_embeddings(texts: list[str]):
    model = get_embedding_model()

    return model.encode(
        texts,
        normalize_embeddings=True,
    )