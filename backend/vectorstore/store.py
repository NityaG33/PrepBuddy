import os


from vectorstore.faiss_store import FAISSStore
from vectorstore.generation_manager import (
    save_generation,
    load_current_generation,
)

vector_store = None


def get_vector_store():
    return vector_store


def set_vector_store(store):
    global vector_store
    vector_store = store


def load_vector_store():
    global vector_store

    # Never retain a stale in-memory store if loading fails.
    vector_store = None

    try:
        vector_store = load_current_generation()
    except (ValueError, OSError):
        vector_store = None

    return vector_store


def save_vector_store():
    if vector_store is None:
        return None

    return save_generation(vector_store)
