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