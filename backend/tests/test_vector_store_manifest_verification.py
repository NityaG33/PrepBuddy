import json

from services.vector_store_manifest_service import (
    create_manifest,
    save_manifest,
    verify_manifest,
)


def test_verify_manifest_valid_files(tmp_path):
    index_file = tmp_path / "faiss.index"
    metadata_file = tmp_path / "metadata.npy"
    manifest_file = tmp_path / "manifest.json"

    index_file.write_bytes(b"index data")
    metadata_file.write_bytes(b"metadata data")

    manifest = create_manifest(
        str(index_file),
        str(metadata_file),
    )
    save_manifest(manifest, str(manifest_file))

    assert verify_manifest(
        str(index_file),
        str(metadata_file),
        str(manifest_file),
    ) is True


def test_verify_manifest_detects_index_change(tmp_path):
    index_file = tmp_path / "faiss.index"
    metadata_file = tmp_path / "metadata.npy"
    manifest_file = tmp_path / "manifest.json"

    index_file.write_bytes(b"original index")
    metadata_file.write_bytes(b"metadata data")

    manifest = create_manifest(
        str(index_file),
        str(metadata_file),
    )
    save_manifest(manifest, str(manifest_file))

    index_file.write_bytes(b"modified index")

    assert verify_manifest(
        str(index_file),
        str(metadata_file),
        str(manifest_file),
    ) is False


def test_verify_manifest_detects_metadata_change(tmp_path):
    index_file = tmp_path / "faiss.index"
    metadata_file = tmp_path / "metadata.npy"
    manifest_file = tmp_path / "manifest.json"

    index_file.write_bytes(b"index data")
    metadata_file.write_bytes(b"original metadata")

    manifest = create_manifest(
        str(index_file),
        str(metadata_file),
    )
    save_manifest(manifest, str(manifest_file))

    metadata_file.write_bytes(b"modified metadata")

    assert verify_manifest(
        str(index_file),
        str(metadata_file),
        str(manifest_file),
    ) is False


def test_verify_manifest_missing_file(tmp_path):
    index_file = tmp_path / "faiss.index"
    metadata_file = tmp_path / "metadata.npy"
    manifest_file = tmp_path / "manifest.json"

    index_file.write_bytes(b"index data")
    # Metadata intentionally missing.

    manifest_file.write_text(
        json.dumps({
            "index_sha256": "a" * 64,
            "metadata_sha256": "b" * 64,
        }),
        encoding="utf-8",
    )

    assert verify_manifest(
        str(index_file),
        str(metadata_file),
        str(manifest_file),
    ) is False


def test_verify_manifest_missing_manifest(tmp_path):
    index_file = tmp_path / "faiss.index"
    metadata_file = tmp_path / "metadata.npy"
    manifest_file = tmp_path / "manifest.json"

    index_file.write_bytes(b"index data")
    metadata_file.write_bytes(b"metadata data")

    assert verify_manifest(
        str(index_file),
        str(metadata_file),
        str(manifest_file),
    ) is False


def test_verify_manifest_invalid_json(tmp_path):
    index_file = tmp_path / "faiss.index"
    metadata_file = tmp_path / "metadata.npy"
    manifest_file = tmp_path / "manifest.json"

    index_file.write_bytes(b"index data")
    metadata_file.write_bytes(b"metadata data")
    manifest_file.write_text(
        "invalid json",
        encoding="utf-8",
    )

    assert verify_manifest(
        str(index_file),
        str(metadata_file),
        str(manifest_file),
    ) is False