from core.chunking_config import DEFAULT_CHUNKING_CONFIG

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


def generate_index_version(
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
) -> str:
    config = DEFAULT_CHUNKING_CONFIG

    return (
        f"structure-aware-v1"
        f"-{embedding_model_name}"
        f"-{config.target_tokens}t"
        f"-{config.overlap_tokens}o"
        f"-{config.max_tokens}m"
    )


INDEX_VERSION = generate_index_version()