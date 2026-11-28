import json
from pathlib import Path

from services.hash_service import calculate_file_hash


def create_manifest(
    index_path: str,
    metadata_path: str,
) -> dict:
    """Create a manifest containing hashes of index and metadata."""
    return {
        "index_sha256": calculate_file_hash(index_path),
        "metadata_sha256": calculate_file_hash(metadata_path),
    }


def save_manifest(
    manifest: dict,
    manifest_path: str,
) -> None:
    """Save manifest JSON to disk."""
    Path(manifest_path).write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def verify_manifest(
    index_path: str,
    metadata_path: str,
    manifest_path: str,
) -> bool:
    """Verify index and metadata against the saved manifest."""

    index_file = Path(index_path)
    metadata_file = Path(metadata_path)
    manifest_file = Path(manifest_path)

    if not index_file.exists() or not metadata_file.exists():
        return False

    if not manifest_file.exists():
        return False

    try:
        manifest = json.loads(
            manifest_file.read_text(encoding="utf-8")
        )

        actual_index_hash = calculate_file_hash(index_path)
        actual_metadata_hash = calculate_file_hash(metadata_path)

        return (
            manifest.get("index_sha256") == actual_index_hash
            and manifest.get("metadata_sha256") == actual_metadata_hash
        )

    except (json.JSONDecodeError, OSError, TypeError):
        return False