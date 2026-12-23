import numpy as np

import services.indexing_service as indexing_service


def test_index_pdf_uses_structure_aware_chunks(monkeypatch):
    normalized_document = {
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
                        "text": "Structured document content.",
                        "block_type": "paragraph",
                        "heading_level": None,
                    },
                ],
            }
        ]
    }

    class FakePipeline:
        def process(self, file_path):
            assert file_path == "example.pdf"
            return normalized_document

    class FakeTokenCountService:
        def count_tokens(self, text):
            return len(text.split())

        def get_last_tokens(self, text, num_tokens):
            return " ".join(text.split()[-num_tokens:])

        def split_text(self, text, max_tokens):
            words = text.split()
            return [
                " ".join(words[index:index + max_tokens])
                for index in range(0, len(words), max_tokens)
            ]

    monkeypatch.setattr(
        indexing_service,
        "create_default_document_processing_pipeline",
        lambda: FakePipeline(),
    )
    monkeypatch.setattr(
        indexing_service,
        "TokenCountService",
        FakeTokenCountService,
    )
    monkeypatch.setattr(
        indexing_service,
        "generate_embeddings",
        lambda texts: np.array([[0.1, 0.2] for _ in texts]),
    )

    store, chunks = indexing_service.index_pdf("example.pdf")

    assert len(chunks) == 1
    assert chunks[0]["text"] == "Structured document content."
    assert chunks[0]["heading_path"] == ["Introduction"]
    assert chunks[0]["page"] == chunks[0]["page_start"] == 1
    assert chunks[0]["page_end"] == 1
    assert store.documents == chunks
