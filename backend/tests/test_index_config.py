from core.index_config import (
    INDEX_VERSION,
    generate_index_version,
)


def test_index_version_contains_expected_configuration():
    assert "structure-aware-v1" in INDEX_VERSION
    assert "all-MiniLM-L6-v2" in INDEX_VERSION
    assert "500t" in INDEX_VERSION
    assert "80o" in INDEX_VERSION
    assert "700m" in INDEX_VERSION


def test_index_version_changes_with_embedding_model():
    version_a = generate_index_version("model-a")
    version_b = generate_index_version("model-b")

    assert version_a != version_b
    assert "model-a" in version_a
    assert "model-b" in version_b


from core.processing_versions import (
    PROCESSOR_VERSION,
    NORMALIZER_VERSION,
    CHUNKER_VERSION,
    EMBEDDING_VERSION,
)


def test_index_version_contains_processing_versions():
    assert PROCESSOR_VERSION in INDEX_VERSION
    assert NORMALIZER_VERSION in INDEX_VERSION
    assert CHUNKER_VERSION in INDEX_VERSION
    assert EMBEDDING_VERSION in INDEX_VERSION


def test_index_version_changes_when_chunker_version_changes():
    from core.index_config import generate_index_version

    original_version = generate_index_version()

    import core.index_config as config_module

    original_chunker_version = config_module.CHUNKER_VERSION

    try:
        config_module.CHUNKER_VERSION = "structure-aware-v2"

        updated_version = generate_index_version()

        assert updated_version != original_version

    finally:
        config_module.CHUNKER_VERSION = original_chunker_version