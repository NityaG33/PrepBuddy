import json

from services.vector_store_manifest_service import (
    create_manifest,
    save_manifest,
)


def test_create_manifest_contains_hashes(tmp_path):
    index_file = tmp_path / "faiss.index"
    metadata_file = tmp_path / "metadata.npy"

    index_file.write_bytes(b"fake index data")
    metadata_file.write_bytes(b"fake metadata data")

    manifest = create_manifest(
        str(index_file),
        str(metadata_file),
    )

    assert "index_sha256" in manifest
    assert "metadata_sha256" in manifest

    assert len(manifest["index_sha256"]) == 64
    assert len(manifest["metadata_sha256"]) == 64

    assert manifest["index_sha256"] != manifest["metadata_sha256"]


def test_save_manifest_writes_json(tmp_path):
    manifest = {
        "index_sha256": "a" * 64,
        "metadata_sha256": "b" * 64,
    }

    manifest_path = tmp_path / "manifest.json"

    save_manifest(manifest, str(manifest_path))

    assert manifest_path.exists()

    saved_manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    assert saved_manifest == manifest