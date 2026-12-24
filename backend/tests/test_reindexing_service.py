import numpy as np
import pytest

from services import reindexing_service
from services.document_processing.errors import (
    DocumentProcessingValidationError,
)
from services.document_version_service import get_current_processing_versions
from services.hash_service import calculate_file_hash
from vectorstore.faiss_store import FAISSStore


class FakeTokenCountService:
    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def get_last_tokens(self, text: str, num_tokens: int) -> str:
        return " ".join(text.split()[-num_tokens:])

    def split_text(self, text: str, max_tokens: int) -> list[str]:
        words = text.split()
        return [
            " ".join(words[i:i + max_tokens])
            for i in range(0, len(words), max_tokens)
        ]


class FakePipeline:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def process(self, file_path: str):
        self.calls.append(file_path)
        if self.error is not None:
            raise self.error
        return self.result


def sample_normalized_document():
    return {
        "pages": [
            {
                "page_number": 1,
                "blocks": [
                    {
                        "text": "Introduction",
                        "block_type": "heading",
                        "heading_level": 1,
                    },
                    {
                        "text": "Updated structured content for reindexing.",
                        "block_type": "paragraph",
                        "heading_level": None,
                    },
                ],
            },
            {
                "page_number": 2,
                "blocks": [
                    {
                        "text": "Details",
                        "block_type": "heading",
                        "heading_level": 1,
                    },
                    {
                        "text": "Second section content on page two.",
                        "block_type": "paragraph",
                        "heading_level": None,
                    },
                ],
            },
        ]
    }


def make_pdf(tmp_path, name="sample.pdf", content=b"%PDF-1.7\nhello"):
    pdf_path = tmp_path / name
    pdf_path.write_bytes(content)
    return pdf_path


def test_prepare_document_reindex_builds_validated_result(tmp_path):
    pdf_path = make_pdf(tmp_path)
    pipeline = FakePipeline(result=sample_normalized_document())
    embedded_texts = []

    def fake_embed(texts):
        embedded_texts.extend(texts)
        return np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype="float64",
        )

    result = reindexing_service.prepare_document_reindex(
        document_id=7,
        workspace_id=3,
        filename="sample.pdf",
        file_path=str(pdf_path),
        pipeline=pipeline,
        token_service=FakeTokenCountService(),
        embedding_fn=fake_embed,
        expected_embedding_dimension=3,
    )

    assert pipeline.calls == [str(pdf_path)]
    assert result.document_id == 7
    assert result.workspace_id == 3
    assert result.filename == "sample.pdf"
    assert result.file_path == str(pdf_path)
    assert result.content_hash == calculate_file_hash(str(pdf_path))
    assert result.page_count == 2
    assert result.chunk_count == 2
    assert len(result.chunks) == 2
    assert result.embeddings.dtype == np.float32
    assert result.embeddings.shape == (2, 3)

    expected_versions = get_current_processing_versions()
    assert result.versions == expected_versions

    assert embedded_texts == [
        "Updated structured content for reindexing.",
        "Second section content on page two.",
    ]

    first_chunk, second_chunk = result.chunks
    assert first_chunk["document_id"] == 7
    assert first_chunk["workspace_id"] == 3
    assert first_chunk["filename"] == "sample.pdf"
    assert first_chunk["chunk_id"] == "7_chunk_0"
    assert first_chunk["page"] == first_chunk["page_start"] == 1
    assert first_chunk["page_end"] == 1
    assert first_chunk["section_title"] == "Introduction"
    assert first_chunk["heading_path"] == ["Introduction"]

    assert second_chunk["page_start"] == second_chunk["page_end"] == 2
    assert second_chunk["section_title"] == "Details"

    for chunk in result.chunks:
        for key, value in expected_versions.items():
            assert chunk[key] == value


def test_prepared_result_works_with_faiss_replace_document(tmp_path):
    pdf_path = make_pdf(tmp_path)
    pipeline = FakePipeline(result=sample_normalized_document())

    store = FAISSStore(dimension=3)
    store.add(
        np.array(
            [
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
            ],
            dtype="float32",
        ),
        [
            {"document_id": 7, "text": "Old stale chunk"},
            {"document_id": 99, "text": "Untouched other document"},
        ],
    )

    result = reindexing_service.prepare_document_reindex(
        document_id=7,
        workspace_id=1,
        filename="sample.pdf",
        file_path=str(pdf_path),
        pipeline=pipeline,
        token_service=FakeTokenCountService(),
        embedding_fn=lambda texts: np.array(
            [[1.0, 0.0, 0.0] for _ in texts],
            dtype="float32",
        ),
        expected_embedding_dimension=3,
    )

    removed_count = store.replace_document(
        document_id=result.document_id,
        embeddings=result.embeddings,
        documents=result.chunks,
    )

    assert removed_count == 1
    assert store.index.ntotal == 3
    assert [doc["text"] for doc in store.documents] == [
        "Untouched other document",
        "Updated structured content for reindexing.",
        "Second section content on page two.",
    ]


def test_missing_pdf_file_raises_before_processing(tmp_path):
    missing_path = tmp_path / "does_not_exist.pdf"
    pipeline = FakePipeline(result=sample_normalized_document())
    embed_called = False

    def fake_embed(texts):
        nonlocal embed_called
        embed_called = True
        return np.zeros((len(texts), 3), dtype="float32")

    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        reindexing_service.prepare_document_reindex(
            document_id=1,
            workspace_id=1,
            filename="does_not_exist.pdf",
            file_path=str(missing_path),
            pipeline=pipeline,
            token_service=FakeTokenCountService(),
            embedding_fn=fake_embed,
            expected_embedding_dimension=3,
        )

    assert pipeline.calls == []
    assert embed_called is False


def test_directory_path_is_rejected_as_missing_file(tmp_path):
    pipeline = FakePipeline(result=sample_normalized_document())

    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        reindexing_service.prepare_document_reindex(
            document_id=1,
            workspace_id=1,
            filename="folder.pdf",
            file_path=str(tmp_path),
            pipeline=pipeline,
            token_service=FakeTokenCountService(),
            embedding_fn=lambda texts: np.zeros((len(texts), 3)),
            expected_embedding_dimension=3,
        )

    assert pipeline.calls == []


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"document_id": 0}, "document_id"),
        ({"document_id": True}, "document_id"),
        ({"workspace_id": -1}, "workspace_id"),
        ({"filename": "   "}, "filename"),
        ({"file_path": ""}, "file_path"),
        ({"expected_embedding_dimension": 0}, "expected_embedding_dimension"),
    ],
)
def test_invalid_inputs_raise_value_error(tmp_path, kwargs, match):
    pdf_path = make_pdf(tmp_path)
    params = {
        "document_id": 1,
        "workspace_id": 1,
        "filename": "sample.pdf",
        "file_path": str(pdf_path),
        "pipeline": FakePipeline(result=sample_normalized_document()),
        "token_service": FakeTokenCountService(),
        "embedding_fn": lambda texts: np.zeros((len(texts), 3)),
        "expected_embedding_dimension": 3,
    }
    params.update(kwargs)

    with pytest.raises(ValueError, match=match):
        reindexing_service.prepare_document_reindex(**params)


def test_no_extractable_text_raises_validation_error_and_skips_embedding(
    tmp_path,
):
    pdf_path = make_pdf(tmp_path)
    pipeline = FakePipeline(result={"pages": [{"page_number": 1, "blocks": []}]})
    embed_called = False

    def fake_embed(texts):
        nonlocal embed_called
        embed_called = True
        return np.zeros((len(texts), 3), dtype="float32")

    with pytest.raises(
        DocumentProcessingValidationError,
        match="No text could be extracted",
    ):
        reindexing_service.prepare_document_reindex(
            document_id=1,
            workspace_id=1,
            filename="sample.pdf",
            file_path=str(pdf_path),
            pipeline=pipeline,
            token_service=FakeTokenCountService(),
            embedding_fn=fake_embed,
            expected_embedding_dimension=3,
        )

    assert embed_called is False


@pytest.mark.parametrize(
    "bad_output",
    [
        None,
        {},
        {"pages": "not-a-list"},
    ],
)
def test_malformed_pipeline_output_raises_validation_error(
    tmp_path,
    bad_output,
):
    pdf_path = make_pdf(tmp_path)
    pipeline = FakePipeline(result=bad_output)

    with pytest.raises(
        DocumentProcessingValidationError,
        match="valid pages",
    ):
        reindexing_service.prepare_document_reindex(
            document_id=1,
            workspace_id=1,
            filename="sample.pdf",
            file_path=str(pdf_path),
            pipeline=pipeline,
            token_service=FakeTokenCountService(),
            embedding_fn=lambda texts: np.zeros((len(texts), 3)),
            expected_embedding_dimension=3,
        )


def test_pipeline_failure_propagates(tmp_path):
    pdf_path = make_pdf(tmp_path)
    pipeline = FakePipeline(error=RuntimeError("corrupt PDF stream"))

    with pytest.raises(RuntimeError, match="corrupt PDF stream"):
        reindexing_service.prepare_document_reindex(
            document_id=1,
            workspace_id=1,
            filename="sample.pdf",
            file_path=str(pdf_path),
            pipeline=pipeline,
            token_service=FakeTokenCountService(),
            embedding_fn=lambda texts: np.zeros((len(texts), 3)),
            expected_embedding_dimension=3,
        )


def test_embedding_failure_propagates(tmp_path):
    pdf_path = make_pdf(tmp_path)
    pipeline = FakePipeline(result=sample_normalized_document())

    def failing_embed(_texts):
        raise RuntimeError("embedding model unavailable")

    with pytest.raises(RuntimeError, match="embedding model unavailable"):
        reindexing_service.prepare_document_reindex(
            document_id=1,
            workspace_id=1,
            filename="sample.pdf",
            file_path=str(pdf_path),
            pipeline=pipeline,
            token_service=FakeTokenCountService(),
            embedding_fn=failing_embed,
            expected_embedding_dimension=3,
        )


@pytest.mark.parametrize(
    "bad_embeddings,match",
    [
        (np.array([1.0, 2.0, 3.0]), "2D array"),
        (np.array([[1.0, 0.0, 0.0]]), "Number of embeddings"),
        (np.array([[1.0, 0.0], [0.0, 1.0]]), "Embedding dimension"),
        (np.array([[np.nan, 0.0, 0.0], [0.0, 1.0, 0.0]]), "non-finite"),
        (np.array([[np.inf, 0.0, 0.0], [0.0, 1.0, 0.0]]), "non-finite"),
    ],
)
def test_invalid_embeddings_are_rejected(tmp_path, bad_embeddings, match):
    pdf_path = make_pdf(tmp_path)
    pipeline = FakePipeline(result=sample_normalized_document())

    with pytest.raises(ValueError, match=match):
        reindexing_service.prepare_document_reindex(
            document_id=1,
            workspace_id=1,
            filename="sample.pdf",
            file_path=str(pdf_path),
            pipeline=pipeline,
            token_service=FakeTokenCountService(),
            embedding_fn=lambda _texts: bad_embeddings,
            expected_embedding_dimension=3,
        )


def test_version_snapshot_is_consistent_across_result_and_chunks(
    tmp_path,
    monkeypatch,
):
    pdf_path = make_pdf(tmp_path)
    pipeline = FakePipeline(result=sample_normalized_document())
    custom_versions = {
        "processor_version": "pymupdf-v2",
        "normalizer_version": "normalizer-v2",
        "chunker_version": "structure-aware-v2",
        "embedding_version": "sentence-transformers-v2",
        "index_version": "index-v2",
    }

    calls = 0

    def fake_get_versions():
        nonlocal calls
        calls += 1
        return custom_versions.copy()

    monkeypatch.setattr(
        reindexing_service,
        "get_current_processing_versions",
        fake_get_versions,
    )

    result = reindexing_service.prepare_document_reindex(
        document_id=5,
        workspace_id=2,
        filename="sample.pdf",
        file_path=str(pdf_path),
        pipeline=pipeline,
        token_service=FakeTokenCountService(),
        embedding_fn=lambda texts: np.array(
            [[0.5, 0.5, 0.0] for _ in texts],
            dtype="float32",
        ),
        expected_embedding_dimension=3,
    )

    assert calls == 1
    assert result.versions == custom_versions
    for chunk in result.chunks:
        for key, value in custom_versions.items():
            assert chunk[key] == value
