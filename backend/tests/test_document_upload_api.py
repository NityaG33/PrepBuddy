import numpy as np
import asyncio
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from starlette.datastructures import UploadFile
from services.hash_service import calculate_file_hash

from api import documents
from db.database import Base
from db.models import Document, Workspace
from schemas.document import Chunk
from core.index_config import INDEX_VERSION

from contextlib import contextmanager
from core.processing_versions import (
    PROCESSOR_VERSION,
    NORMALIZER_VERSION,
    CHUNKER_VERSION,
    EMBEDDING_VERSION,
)



class TestDocumentUploadFailures(unittest.TestCase):
    def setUp(self):
        self.temp_directory = TemporaryDirectory()
        self.upload_dir = Path(self.temp_directory.name) / "uploads"
        self.upload_dir.mkdir()
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.session = sessionmaker(bind=self.engine)()
        self.settings = patch.multiple(
            documents,
            UPLOAD_DIR=self.upload_dir,
            MAX_PDF_UPLOAD_BYTES=16,
            UPLOAD_READ_CHUNK_BYTES=4,
        )
        self.settings.start()
        self.addCleanup(self.settings.stop)

    def tearDown(self):
        self.session.close()
        self.engine.dispose()
        self.temp_directory.cleanup()


    def run_upload(self, filename: str, content: bytes) -> HTTPException:
        upload = UploadFile(filename=filename, file=BytesIO(content))

        with self.assertRaises(HTTPException) as raised:
            asyncio.run(documents.upload_document(upload, None, self.session))

        return raised.exception

    def test_size_failure_is_distinct_and_persisted(self):
        error = self.run_upload("large.pdf", b"%PDF-" + b"x" * 20)

        self.assertEqual(error.status_code, 400)
        self.assertEqual(
            error.detail,
            "Uploaded PDF exceeds the configured size limit",
        )
        self.assert_failed_document(error.detail)

    def test_signature_failure_is_distinct_and_persisted(self):
        error = self.run_upload("not-a-pdf.pdf", b"not a PDF")

        self.assertEqual(error.status_code, 400)
        self.assertEqual(
            error.detail,
            "Uploaded file does not have a valid PDF signature",
        )
        self.assert_failed_document(error.detail)

    def test_processing_error_does_not_expose_parser_details(self):
        class FailingPipeline:
            def process(self, _file_path):
                raise RuntimeError("internal parser diagnostic")

        with patch.object(
            documents,
            "document_processing_pipeline",
            FailingPipeline(),
        ):
            error = self.run_upload("valid.pdf", b"%PDF-1.7\n")

        self.assertEqual(error.status_code, 500)
        self.assertEqual(
            error.detail,
            "An unexpected error occurred while processing the document",
        )
        self.assertNotIn("internal parser diagnostic", error.detail)
        self.assert_failed_document(
            "internal parser diagnostic",
            file_exists=True,
        )

    def assert_failed_document(
        self,
        expected_error: str,
        *,
        file_exists: bool = False,
    ):
        document = self.session.query(Document).one()

        self.assertEqual(document.status, "failed")
        self.assertIn(expected_error, document.error_message)
        self.assertEqual(Path(document.file_path).exists(), file_exists)
        self.assertIsNone(document.index_version)
        self.assertIsNone(document.processor_version)
        self.assertIsNone(document.normalizer_version)
        self.assertIsNone(document.chunker_version)
        self.assertIsNone(document.embedding_version)


class TestDocumentUploadSuccess(unittest.TestCase):
    def setUp(self):
        self.temp_directory = TemporaryDirectory()
        self.upload_dir = Path(self.temp_directory.name) / "uploads"
        self.upload_dir.mkdir()

        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.session = sessionmaker(bind=self.engine)()

        self.settings = patch.multiple(
            documents,
            UPLOAD_DIR=self.upload_dir,
            MAX_PDF_UPLOAD_BYTES=16,
            UPLOAD_READ_CHUNK_BYTES=4,
        )
        self.settings.start()
        self.addCleanup(self.settings.stop)

    def tearDown(self):
        self.session.close()
        self.engine.dispose()
        self.temp_directory.cleanup()

    def create_fake_chunk(self):
        return Chunk(
            chunk_id="test_chunk_0",
            text="Sample document content",
            page_start=1,
            page_end=1,
            section_title="Introduction",
            metadata={
                "chunk_index": 0,
                "heading_path": ["Introduction"],
                "block_types": ["paragraph"],
                "overlap_tokens": 0,
                "overlap_pages": [],
                "token_count": 3,
            },
        )


    def test_successful_upload_persists_content_hash(self):
        pdf_content = b"%PDF-1.7\n"

        upload = UploadFile(
            filename="test.pdf",
            file=BytesIO(pdf_content),
        )

        class FakePipeline:
            def process(self, _file_path):
                return {
                    "pages": [
                        {
                            "page_number": 1,
                            "text": "Sample document content",
                            "blocks": [
                                {
                                    "text": "Sample document content",
                                    "block_type": "paragraph",
                                    "heading_level": None,
                                }
                            ],
                        }
                    ]
                }

        class FakeVectorStore:
            def __init__(self):
                self.add_calls = []

            def add(self, embeddings, chunks):
                self.add_calls.append((embeddings, chunks))

        fake_vector_store = FakeVectorStore()

        with (
            patch.object(
                documents,
                "document_processing_pipeline",
                FakePipeline(),
            ),
            patch.object(
                documents,
                "extract_block_contexts",
                return_value=[],
            ) as mock_extract_contexts,
            patch.object(
                documents,
                "assemble_chunks",
                return_value=[self.create_fake_chunk()],
            ) as mock_assemble_chunks,
            patch.object(
                documents,
                "generate_embeddings",
                return_value=np.array([[0.1, 0.2, 0.3]]),
            ) as mock_generate_embeddings,
            patch.object(
                documents,
                "vector_store_write",
                self.mock_vector_store_write(fake_vector_store),
            ),
        ):
            response = asyncio.run(
                documents.upload_document(
                    upload,
                    None,
                    self.session,
                )
            )

        # Verify API response
        self.assertEqual(response["status"], "indexed")
        self.assertEqual(response["filename"], "test.pdf")
        self.assertEqual(response["total_pages"], 1)
        self.assertEqual(response["total_chunks"], 1)
        

        mock_extract_contexts.assert_called_once()
        assembled_document = mock_extract_contexts.call_args.args[0]
        self.assertEqual(assembled_document["pages"][0]["page_number"], 1)

        mock_assemble_chunks.assert_called_once()
        assemble_kwargs = mock_assemble_chunks.call_args.kwargs
        self.assertEqual(assemble_kwargs["contexts"], [])
        self.assertIs(assemble_kwargs["token_service"], documents.token_count_service)
        self.assertEqual(assemble_kwargs["document_id"], response["document_id"])

        mock_generate_embeddings.assert_called_once_with(
            ["Sample document content"]
        )

        self.assertEqual(len(fake_vector_store.add_calls), 1)
        _, indexed_chunks = fake_vector_store.add_calls[0]
        self.assertEqual(len(indexed_chunks), 1)
        self.assertEqual(indexed_chunks[0]["text"], "Sample document content")
        self.assertEqual(indexed_chunks[0]["document_id"], response["document_id"])
        self.assertEqual(indexed_chunks[0]["workspace_id"], response["workspace_id"])
        self.assertEqual(indexed_chunks[0]["filename"], "test.pdf")
        self.assertEqual(indexed_chunks[0]["page_start"], 1)
        self.assertEqual(indexed_chunks[0]["page_end"], 1)
        self.assertEqual(indexed_chunks[0]["section_title"], "Introduction")
        self.assertEqual(
            indexed_chunks[0]["processor_version"],
            PROCESSOR_VERSION,
        )

        self.assertEqual(
            indexed_chunks[0]["normalizer_version"],
            NORMALIZER_VERSION,
        )

        self.assertEqual(
            indexed_chunks[0]["chunker_version"],
            CHUNKER_VERSION,
        )

        self.assertEqual(
            indexed_chunks[0]["embedding_version"],
            EMBEDDING_VERSION,
        )

        self.assertEqual(
            indexed_chunks[0]["index_version"],
            INDEX_VERSION,
        )

        # Verify the persisted database record
        document = self.session.query(Document).one()

        self.assertEqual(document.status, "indexed")
        self.assertEqual(document.filename, "test.pdf")
        self.assertEqual(document.document_version, 1)
        self.assertEqual(document.index_version, INDEX_VERSION)
        self.assertEqual(
            document.processor_version,
            PROCESSOR_VERSION,
        )

        self.assertEqual(
            document.normalizer_version,
            NORMALIZER_VERSION,
        )

        self.assertEqual(
            document.chunker_version,
            CHUNKER_VERSION,
        )

        self.assertEqual(
            document.embedding_version,
            EMBEDDING_VERSION,
        )

        # Verify the hash against the actual uploaded file
        expected_hash = calculate_file_hash(document.file_path)

        self.assertEqual(document.content_hash, expected_hash)
        self.assertEqual(len(document.content_hash), 64)

        # Verify the uploaded PDF exists
        self.assertTrue(Path(document.file_path).exists())


    def test_duplicate_upload_returns_409_and_skips_processing(self):
        pdf_content = b"%PDF-1.7\n"

        class FakePipeline:
            def process(self, _file_path):
                return {
                    "pages": [
                        {
                            "page_number": 1,
                            "text": "Sample document content",
                            "blocks": [
                                {
                                    "text": "Sample document content",
                                    "block_type": "paragraph",
                                    "heading_level": None,
                                }
                            ],
                        }
                    ]
                }

        class FakeVectorStore:
            def add(self, _embeddings, _chunks):
                pass

        fake_vector_store = FakeVectorStore()

        # First upload: successfully index the document.
        first_upload = UploadFile(
            filename="original.pdf",
            file=BytesIO(pdf_content),
        )

        with (
            patch.object(
                documents,
                "document_processing_pipeline",
                FakePipeline(),
            ),
            patch.object(
                documents,
                "extract_block_contexts",
                return_value=[],
            ),
            patch.object(
                documents,
                "assemble_chunks",
                return_value=[self.create_fake_chunk()],
            ),
            patch.object(
                documents,
                "generate_embeddings",
                return_value=np.array([[0.1, 0.2, 0.3]]),
            ),
            patch.object(
                documents,
                "vector_store_write",
                self.mock_vector_store_write(fake_vector_store),
            ),
        ):
            first_response = asyncio.run(
                documents.upload_document(
                    first_upload,
                    None,
                    self.session,
                )
            )

        self.assertEqual(first_response["status"], "indexed")

        # Second upload: same PDF content, same workspace.
        second_upload = UploadFile(
            filename="duplicate.pdf",
            file=BytesIO(pdf_content),
        )

        with (
            patch.object(
                documents,
                "document_processing_pipeline",
            ) as mock_pipeline,
            patch.object(
                documents,
                "extract_block_contexts",
            ) as mock_extract_contexts,
            patch.object(
                documents,
                "assemble_chunks",
            ) as mock_chunking,
            patch.object(
                documents,
                "generate_embeddings",
            ) as mock_embeddings,
            patch.object(
                documents,
                "vector_store_write",
                Mock(
                    side_effect=AssertionError(
                        "Vector store should not be accessed for duplicate uploads"
                    )
                ),
            ) as mock_vector_store_write,
        ):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(
                    documents.upload_document(
                        second_upload,
                        None,
                        self.session,
                    )
                )

        # Verify the duplicate API response.
        error = raised.exception

        self.assertEqual(error.status_code, 409)
        self.assertEqual(
            error.detail["message"],
            "Duplicate document detected in this workspace",
        )

        # Verify the original document is identified.
        original_document = (
            self.session.query(Document)
            .filter_by(filename="original.pdf")
            .one()
        )

        self.assertEqual(
            error.detail["duplicate_document_id"],
            original_document.id,
        )

        # Verify the duplicate record is persisted as failed.
        duplicate_document = (
            self.session.query(Document)
            .filter_by(filename="duplicate.pdf")
            .one()
        )

        self.assertEqual(duplicate_document.status, "failed")
        self.assertEqual(
            duplicate_document.error_message,
            "Duplicate document detected in this workspace",
        )
        self.assertEqual(
            duplicate_document.content_hash,
            original_document.content_hash,
        )

        # Verify downstream processing was skipped.
        mock_pipeline.process.assert_not_called()
        mock_extract_contexts.assert_not_called()
        mock_chunking.assert_not_called()
        mock_embeddings.assert_not_called()
        mock_vector_store_write.assert_not_called()


    def test_same_pdf_can_be_uploaded_to_different_workspaces(self):
        pdf_content = b"%PDF-1.7\n"

        # Create two separate workspaces.
        workspace_one = Workspace(name="Workspace 1")
        workspace_two = Workspace(name="Workspace 2")

        self.session.add_all([workspace_one, workspace_two])
        self.session.commit()

        self.session.refresh(workspace_one)
        self.session.refresh(workspace_two)

        class FakePipeline:
            def process(self, _file_path):
                return {
                    "pages": [
                        {
                            "page_number": 1,
                            "text": "Sample document content",
                            "blocks": [
                                {
                                    "text": "Sample document content",
                                    "block_type": "paragraph",
                                    "heading_level": None,
                                }
                            ],
                        }
                    ]
                }

        class FakeVectorStore:
            def add(self, _embeddings, _chunks):
                pass

        fake_vector_store = FakeVectorStore()

        def upload_to_workspace(filename, workspace_id):
            upload = UploadFile(
                filename=filename,
                file=BytesIO(pdf_content),
            )

            return asyncio.run(
                documents.upload_document(
                    upload,
                    workspace_id,
                    self.session,
                )
            )

        with (
            patch.object(
                documents,
                "document_processing_pipeline",
                FakePipeline(),
            ),
            patch.object(
                documents,
                "extract_block_contexts",
                return_value=[],
            ),
            patch.object(
                documents,
                "assemble_chunks",
                return_value=[self.create_fake_chunk()],
            ),
            patch.object(
                documents,
                "generate_embeddings",
                return_value=np.array([[0.1, 0.2, 0.3]]),
            ),
            patch.object(
                documents,
                "vector_store_write",
                self.mock_vector_store_write(fake_vector_store),
            ),
        ):
            # Upload identical bytes into Workspace 1.
            first_response = upload_to_workspace(
                "original.pdf",
                workspace_one.id,
            )

            # Upload identical bytes into Workspace 2.
            second_response = upload_to_workspace(
                "same_content.pdf",
                workspace_two.id,
            )

        # Both uploads should succeed.
        self.assertEqual(first_response["status"], "indexed")
        self.assertEqual(second_response["status"], "indexed")

        # Verify each upload belongs to the correct workspace.
        first_document = (
            self.session.query(Document)
            .filter_by(filename="original.pdf")
            .one()
        )

        second_document = (
            self.session.query(Document)
            .filter_by(filename="same_content.pdf")
            .one()
        )

        self.assertEqual(
            first_document.workspace_id,
            workspace_one.id,
        )

        self.assertEqual(
            second_document.workspace_id,
            workspace_two.id,
        )

        # Both files have identical content fingerprints.
        self.assertEqual(
            first_document.content_hash,
            second_document.content_hash,
        )

        # Both documents were independently indexed.
        self.assertEqual(first_document.status, "indexed")
        self.assertEqual(second_document.status, "indexed")


    
    def mock_vector_store_write(self, fake_vector_store):
        @contextmanager
        def fake_write():
            yield fake_vector_store

        return fake_write



if __name__ == "__main__":
    unittest.main()