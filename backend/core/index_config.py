from core.chunking_config import DEFAULT_CHUNKING_CONFIG
from core.processing_versions import (
    PROCESSOR_VERSION,
    NORMALIZER_VERSION,
    CHUNKER_VERSION,
    EMBEDDING_VERSION,
)

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


def generate_index_version(
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
) -> str:

    config = DEFAULT_CHUNKING_CONFIG

    return (
        f"{PROCESSOR_VERSION}"
        f"-{NORMALIZER_VERSION}"
        f"-{CHUNKER_VERSION}"
        f"-{EMBEDDING_VERSION}"
        f"-{embedding_model_name}"
        f"-{config.target_tokens}t"
        f"-{config.overlap_tokens}o"
        f"-{config.max_tokens}m"
    )


INDEX_VERSION = generate_index_version()