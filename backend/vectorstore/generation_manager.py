import os
import uuid
from pathlib import Path
import shutil
import time

from contextlib import contextmanager
from core.config import BASE_DIR
from vectorstore.faiss_store import FAISSStore
import threading
from filelock import FileLock


VECTOR_STORE_ROOT = BASE_DIR / "data" / "vector_store"
GENERATIONS_DIR = VECTOR_STORE_ROOT / "generations"
CURRENT_FILE = VECTOR_STORE_ROOT / "CURRENT"
PREVIOUS_FILE = VECTOR_STORE_ROOT / "PREVIOUS"
_GENERATION_LOCK = threading.RLock()

_GENERATION_FILE_LOCK = FileLock(
    str(VECTOR_STORE_ROOT / ".generation.lock")
)


class VectorStoreRecoveryError(RuntimeError):
    """Raised when existing vector-store data cannot be recovered."""


@contextmanager
def _generation_lock():
    # Ensure the lock file's parent directory exists.
    VECTOR_STORE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # First coordinate threads, then coordinate processes.
    with _GENERATION_LOCK:
        with _GENERATION_FILE_LOCK:
            yield


@contextmanager
def generation_write_lock():
    """
    Provides exclusive access while modifying the shared
    vector-store generation.
    """
    with _generation_lock():
        yield


def get_generation_paths(generation_id: str):
    if not generation_id.startswith("gen_"):
        raise ValueError("Invalid generation ID")

    if not all(
        character.isalnum() or character == "_"
        for character in generation_id
    ):
        raise ValueError("Invalid generation ID")

    generation_dir = GENERATIONS_DIR / generation_id

    return {
        "directory": generation_dir,
        "index": generation_dir / "faiss.index",
        "metadata": generation_dir / "metadata.npy",
        "manifest": generation_dir / "manifest.json",
    }



def create_generation_id():
    return f"gen_{uuid.uuid4().hex}"



def _write_pointer(pointer_file: Path, generation_id: str):
    VECTOR_STORE_ROOT.mkdir(parents=True, exist_ok=True)

    temp_file = pointer_file.with_suffix(
        pointer_file.suffix + ".tmp"
    )

    temp_file.write_text(
        generation_id,
        encoding="utf-8",
    )

    os.replace(temp_file, pointer_file)


def _read_pointer(pointer_file: Path):
    if not pointer_file.exists():
        return None

    generation_id = pointer_file.read_text(
        encoding="utf-8"
    ).strip()

    if not generation_id:
        return None

    # Validate the ID before trusting a pointer.
    get_generation_paths(generation_id)

    return generation_id


def get_current_generation():
    return _read_pointer(CURRENT_FILE)


def get_previous_generation():
    return _read_pointer(PREVIOUS_FILE)


def cleanup_orphan_generations(
    grace_period_seconds: int = 24 * 60 * 60,
):
    with _generation_lock():
        try:
            current_generation = get_current_generation()
            previous_generation = get_previous_generation()
        except (ValueError, OSError):
            # If pointers cannot be trusted, don't delete anything.
            return

        protected_generations = {
            generation
            for generation in (
                current_generation,
                previous_generation,
            )
            if generation is not None
        }

        if not GENERATIONS_DIR.exists():
            return

        now = time.time()

        for generation_dir in GENERATIONS_DIR.iterdir():
            if not generation_dir.is_dir():
                continue

            generation_id = generation_dir.name

            # Only consider directories using our generation naming convention.
            try:
                get_generation_paths(generation_id)
            except ValueError:
                continue

            # Never delete CURRENT or PREVIOUS.
            if generation_id in protected_generations:
                continue

            try:
                age_seconds = now - generation_dir.stat().st_mtime

                if age_seconds < grace_period_seconds:
                    continue

                shutil.rmtree(generation_dir)

            except OSError:
                # Cleanup is best-effort; don't break the application.
                continue


def activate_generation(generation_id: str):
    with _generation_lock():
        # Validate before writing any pointer.
        get_generation_paths(generation_id)

        current_generation = get_current_generation()

        # Preserve the generation that was active before this activation.
        if current_generation is not None:
            _write_pointer(PREVIOUS_FILE, current_generation)

        # Activation itself is the final commit step.
        _write_pointer(CURRENT_FILE, generation_id)


def rollback_to_generation(generation_id: str | None):
    """
    Restore CURRENT to a previously known good generation ID.

    Used as a compensating action when a FAISS generation write succeeds
    but the follow-up database commit fails.
    """
    with _generation_lock():
        if generation_id is None:
            if CURRENT_FILE.exists():
                CURRENT_FILE.unlink()
            return

        paths = get_generation_paths(generation_id)
        if not paths["directory"].exists():
            raise ValueError(
                f"Cannot roll back: generation {generation_id} does not exist"
            )

        _write_pointer(CURRENT_FILE, generation_id)


def save_generation(store: FAISSStore):
    with _generation_lock():
        GENERATIONS_DIR.mkdir(parents=True, exist_ok=True)

        generation_id = create_generation_id()
        paths = get_generation_paths(generation_id)

        paths["directory"].mkdir(parents=True, exist_ok=False)

        store.save(
            str(paths["index"]),
            str(paths["metadata"]),
            manifest_path=str(paths["manifest"]),
        )

        # Validate the complete generation before activating it.
        FAISSStore.load(
            str(paths["index"]),
            str(paths["metadata"]),
            manifest_path=str(paths["manifest"]),
        )

        # The active pointer changes only after validation.
        activate_generation(generation_id)

        cleanup_orphan_generations()

        return generation_id


def _load_generation(generation_id: str):
    paths = get_generation_paths(generation_id)

    if not paths["directory"].exists():
        raise ValueError(
            f"Generation {generation_id} does not exist"
        )

    return FAISSStore.load(
        str(paths["index"]),
        str(paths["metadata"]),
        manifest_path=str(paths["manifest"]),
    )



def load_current_generation_snapshot():
    """
    Loads the active vector-store generation and returns
    the FAISS store together with its generation ID.

    Both values are obtained under the same generation lock,
    ensuring that they always represent the same generation.

    Returns:
        tuple[FAISSStore | None, str | None]:
            The loaded store and its generation ID.

    Recovery:
        If CURRENT is corrupted, attempts recovery using PREVIOUS.
        If no generation exists, returns (None, None).
        If existing generations cannot be recovered, raises
        VectorStoreRecoveryError.
    """

    with _generation_lock():
        generation_state_exists = has_generation_state()

        # First attempt: load CURRENT.
        try:
            current_generation = get_current_generation()

            if current_generation is not None:
                current_store = _load_generation(current_generation)

                return current_store, current_generation

        except (ValueError, OSError):
            pass

        # Second attempt: recover using PREVIOUS.
        try:
            previous_generation = get_previous_generation()

            if previous_generation is not None:
                recovered_store = _load_generation(
                    previous_generation
                )

                # Restore CURRENT without changing PREVIOUS.
                _write_pointer(
                    CURRENT_FILE,
                    previous_generation,
                )

                return recovered_store, previous_generation

        except (ValueError, OSError):
            pass

        # No existing state means a fresh installation.
        if not generation_state_exists:
            return None, None

        # Existing state could not be recovered.
        raise VectorStoreRecoveryError(
            "Existing vector store generations could not be recovered"
        )


def load_current_generation():
    """
    Backward-compatible wrapper.

    Existing callers that expect only a FAISSStore
    can continue using this function.
    """

    store, _ = load_current_generation_snapshot()

    return store

    

def has_generation_state() -> bool:
    """
    Returns True if any generation state already exists.
    """
    return (
        CURRENT_FILE.exists()
        or PREVIOUS_FILE.exists()
        or GENERATIONS_DIR.exists()
        and any(GENERATIONS_DIR.iterdir())
    )