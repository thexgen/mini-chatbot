from io import BytesIO
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from typing import cast
from uuid import UUID

from fastapi import HTTPException, Response, UploadFile
from qdrant_client import QdrantClient
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import database
from app.models import Document, DocumentVersion
from app.schemas import ChatResponse
from app.routers import documents as documents_router
from app.services import chat_service, document_service, rag_service


class FakeVector(list):
    def tolist(self) -> list[float]:
        return list(self)


class FakeEmbeddingModel:
    def encode(self, texts: object, **_: object) -> list[FakeVector] | FakeVector:
        if isinstance(texts, str):
            return FakeVector([0.1, 0.2])
        return [FakeVector([0.1, 0.2]) for _ in texts]  # type: ignore[union-attr]

    def get_embedding_dimension(self) -> int:
        return 2


class FakeQdrantClient:
    def __init__(self) -> None:
        self.created_collection = False
        self.upserted_points: list[object] = []
        self.delete_args: dict[str, object] | None = None
        self.scroll_points: list[object] = []
        self.scroll_calls: list[dict[str, object]] = []
        self.set_payload_calls: list[dict[str, object]] = []

    def collection_exists(self, _: str) -> bool:
        return self.created_collection

    def create_collection(self, **_: object) -> None:
        self.created_collection = True

    def upsert(self, *, points: list[object], **_: object) -> None:
        self.upserted_points.extend(points)
        self.scroll_points.extend(points)

    def delete(self, **kwargs: object) -> None:
        self.delete_args = kwargs
        selector = kwargs["points_selector"]
        if hasattr(selector, "points"):
            point_ids = set(selector.points)  # type: ignore[attr-defined]
            self.scroll_points = [
                point for point in self.scroll_points if point.id not in point_ids  # type: ignore[attr-defined]
            ]
            return
        filter_ = selector.filter  # type: ignore[attr-defined]
        self.scroll_points = [
            point for point in self.scroll_points if not self._matches(point, filter_)
        ]

    @staticmethod
    def _matches(point: object, filter_: object) -> bool:
        payload = point.payload or {}  # type: ignore[attr-defined]
        for condition in getattr(filter_, "must", None) or []:
            if payload.get(condition.key) != condition.match.value:
                return False
        for condition in getattr(filter_, "must_not", None) or []:
            if payload.get(condition.key) == condition.match.value:
                return False
        return True

    def scroll(
        self,
        *,
        limit: int,
        offset: int | None = None,
        scroll_filter: object | None = None,
        **kwargs: object,
    ) -> tuple[list[object], int | None]:
        self.scroll_calls.append(
            {"limit": limit, "offset": offset, "scroll_filter": scroll_filter, **kwargs}
        )
        points = self.scroll_points
        if scroll_filter is not None:
            points = [
                point for point in points if self._matches(point, scroll_filter)
            ]

        start = offset or 0
        page = points[start : start + limit]
        next_offset = start + len(page) if start + limit < len(points) else None
        return page, next_offset

    def set_payload(
        self, *, payload: dict[str, object], points: list[str | int], **kwargs: object
    ) -> None:
        self.set_payload_calls.append({"payload": payload, "points": points, **kwargs})
        for point in self.scroll_points:
            if point.id in points:  # type: ignore[attr-defined]
                point.payload.update(payload)  # type: ignore[attr-defined]


class FakeDocumentSession:
    def __init__(
        self,
        documents: list[Document] | None = None,
        race_document: Document | None = None,
        integrity_error_on_commit: bool = False,
    ) -> None:
        self.documents = documents or []
        self.race_document = race_document
        self.integrity_error_on_commit = integrity_error_on_commit
        self.added: list[Document] = []
        self.pending: Document | None = None
        self.commit_count = 0
        self.rollback_count = 0

    def scalar(self, statement: object) -> Document | None:
        where_clause = statement.whereclause  # type: ignore[attr-defined]
        file_hash = where_clause.right.value
        return next((document for document in self.documents if document.file_hash == file_hash), None)

    def add(self, instance: Document) -> None:
        self.added.append(instance)
        self.pending = instance

    def commit(self) -> None:
        self.commit_count += 1
        if self.pending is None:
            return
        if self.race_document is not None:
            self.documents.append(self.race_document)
            self.race_document = None
            raise IntegrityError("insert", {}, RuntimeError("duplicate hash"))
        if self.integrity_error_on_commit:
            self.integrity_error_on_commit = False
            raise IntegrityError("insert", {}, RuntimeError("unrelated integrity error"))
        self.documents.append(self.pending)
        self.pending = None

    def rollback(self) -> None:
        self.rollback_count += 1
        self.pending = None

    def delete(self, instance: Document) -> None:
        self.documents.remove(instance)


class FakeReplacementSession:
    def __init__(
        self,
        documents: list[Document] | None = None,
        fail_commit: bool = False,
    ) -> None:
        self.documents = documents or []
        self.versions: list[DocumentVersion] = []
        self.pending: list[object] = []
        self.fail_commit = fail_commit
        self.commit_count = 0
        self.rollback_count = 0
        self.snapshot: dict[str, tuple[str, str, str | None, str | None, str]] | None = None

    def scalar(self, statement: object) -> Document | DocumentVersion | None:
        sql = str(statement.whereclause)  # type: ignore[attr-defined]
        params = statement.compile().params  # type: ignore[attr-defined]
        if "document_versions.file_hash" in sql:
            file_hash = next(value for key, value in params.items() if "file_hash" in key)
            excluded_id = next(value for key, value in params.items() if "document_id" in key)
            return next(
                (
                    version
                    for version in self.versions
                    if version.file_hash == file_hash and version.document_id != excluded_id
                ),
                None,
            )
        if "documents.file_hash" in sql:
            file_hash = next(value for key, value in params.items() if "file_hash" in key)
            excluded_id = next(
                (value for key, value in params.items() if key.startswith("id_")),
                None,
            )
            return next(
                (
                    document
                    for document in self.documents
                    if document.file_hash == file_hash
                    and (excluded_id is None or document.id != excluded_id)
                ),
                None,
            )

        document_id = next(iter(params.values()))
        self.snapshot = {
            document.id: (
                document.stored_name,
                document.name,
                document.file_hash,
                document.active_version_id,
                document.status,
            )
            for document in self.documents
        }
        return next((doc for doc in self.documents if doc.id == document_id), None)

    def add(self, instance: object) -> None:
        self.pending.append(instance)

    def flush(self) -> None:
        pass

    def get(self, model: type[object], identifier: str) -> object | None:
        records = self.documents if model is Document else self.versions
        return next((record for record in records if record.id == identifier), None)

    def commit(self) -> None:
        self.commit_count += 1
        if self.fail_commit:
            self.fail_commit = False
            raise IntegrityError("update", {}, RuntimeError("activation failed"))
        for instance in self.pending:
            if isinstance(instance, DocumentVersion):
                self.versions.append(instance)
        self.pending.clear()
        self.snapshot = None

    def rollback(self) -> None:
        self.rollback_count += 1
        if self.snapshot is not None:
            for document in self.documents:
                state = self.snapshot.get(document.id)
                if state is not None:
                    (
                        document.stored_name,
                        document.name,
                        document.file_hash,
                        document.active_version_id,
                        document.status,
                    ) = state
        self.pending.clear()


def _document(file_hash: str, document_id: str = "existing-document") -> Document:
    return Document(
        id=document_id,
        name="original.pdf",
        stored_name=f"{document_id}.pdf",
        file_hash=file_hash,
        status="indexed",
        uploaded_at=datetime.now(timezone.utc),
    )


class RagPipelineTests(unittest.TestCase):
    def test_chunk_hash_is_deterministic_sha256_of_exact_utf8_text(self) -> None:
        text = "exact café chunk"
        expected_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

        self.assertEqual(rag_service._chunk_hash(text), expected_hash)
        self.assertEqual(rag_service._chunk_hash(text), expected_hash)

    def test_different_chunk_text_has_different_hash(self) -> None:
        self.assertNotEqual(
            rag_service._chunk_hash("first chunk"),
            rag_service._chunk_hash("second chunk"),
        )

    def test_chunking_applies_configured_overlap(self) -> None:
        with patch.dict(os.environ, {"CHUNK_SIZE": "10", "CHUNK_OVERLAP": "3"}):
            chunks = rag_service._chunk_text("abcdefghijABCDEFGHIJ")

        self.assertEqual(chunks, ["abcdefghij", "hijABCDEFG", "EFGHIJ"])

    def test_extracts_each_page_and_keeps_page_numbers(self) -> None:
        pages = [SimpleNamespace(extract_text=lambda: "first"), SimpleNamespace(extract_text=lambda: "second")]
        with patch.object(rag_service, "PdfReader", return_value=SimpleNamespace(pages=pages)):
            extracted = rag_service._extract_pdf_pages(Path("sample.pdf"))

        self.assertEqual(extracted, [(1, "first"), (2, "second")])

    def test_indexing_stores_document_and_page_metadata(self) -> None:
        client = FakeQdrantClient()
        pages = [(1, "first page text"), (2, "second page text")]
        with (
            patch.object(rag_service, "_extract_pdf_pages", return_value=pages),
            patch.object(rag_service, "_get_embedding_model", return_value=FakeEmbeddingModel()),
            patch.object(rag_service, "_get_qdrant_client", return_value=client),
            patch.dict(os.environ, {"CHUNK_SIZE": "100", "CHUNK_OVERLAP": "10"}),
        ):
            count = rag_service.index_pdf(Path("sample.pdf"), "doc-1", "sample.pdf")

        self.assertEqual(count, 2)
        first_payload = client.upserted_points[0].payload  # type: ignore[attr-defined]
        self.assertEqual(first_payload["document_id"], "doc-1")
        self.assertEqual(first_payload["page_number"], 1)
        self.assertEqual(first_payload["chunk_index"], 0)
        self.assertEqual(first_payload["source"], "sample.pdf")
        self.assertEqual(first_payload["text"], "first page text")
        self.assertEqual(client.upserted_points[1].payload["page_number"], 2)  # type: ignore[attr-defined]
        expected_payload_fields = {
            "document_id",
            "page_number",
            "chunk_index",
            "source",
            "text",
            "chunk_hash",
        }
        for point in client.upserted_points:
            payload = point.payload  # type: ignore[attr-defined]
            self.assertEqual(set(payload), expected_payload_fields)
            self.assertEqual(
                payload["chunk_hash"],
                hashlib.sha256(payload["text"].encode("utf-8")).hexdigest(),
            )

    def test_backfill_adds_missing_hash_and_preserves_payload_and_vector(self) -> None:
        original_payload = {
            "document_id": "doc-1",
            "page_number": 2,
            "chunk_index": 3,
            "source": "guide.pdf",
            "text": "legacy chunk",
        }
        vector = [0.1, 0.2]
        point = SimpleNamespace(id="point-1", payload=original_payload.copy(), vector=vector.copy())
        client = FakeQdrantClient()
        client.created_collection = True
        client.scroll_points = [point]
        expected_hash = hashlib.sha256(b"legacy chunk").hexdigest()

        with patch.object(rag_service, "_get_qdrant_client", return_value=client):
            updated_count = rag_service.backfill_chunk_hashes()

        self.assertEqual(updated_count, 1)
        self.assertEqual(
            point.payload,
            {**original_payload, "chunk_hash": expected_hash},
        )
        self.assertEqual(point.vector, vector)
        self.assertEqual(len(client.set_payload_calls), 1)
        self.assertEqual(
            client.set_payload_calls[0]["payload"], {"chunk_hash": expected_hash}
        )
        self.assertEqual(client.set_payload_calls[0]["points"], ["point-1"])
        self.assertFalse(client.scroll_calls[0]["with_vectors"])

    def test_backfill_corrects_incorrect_hash(self) -> None:
        text = "chunk with wrong hash"
        point = SimpleNamespace(
            id="point-1",
            payload={"document_id": "doc-1", "text": text, "chunk_hash": "incorrect"},
            vector=[0.1, 0.2],
        )
        client = FakeQdrantClient()
        client.created_collection = True
        client.scroll_points = [point]

        with patch.object(rag_service, "_get_qdrant_client", return_value=client):
            updated_count = rag_service.backfill_chunk_hashes("doc-1")

        self.assertEqual(updated_count, 1)
        self.assertEqual(point.payload["chunk_hash"], hashlib.sha256(text.encode("utf-8")).hexdigest())
        self.assertEqual(len(client.set_payload_calls), 1)
        scroll_filter = client.scroll_calls[0]["scroll_filter"]
        condition = scroll_filter.must[0]  # type: ignore[attr-defined]
        self.assertEqual(condition.key, "document_id")
        self.assertEqual(condition.match.value, "doc-1")

    def test_backfill_skips_already_correct_hash(self) -> None:
        text = "already hashed chunk"
        point = SimpleNamespace(
            id="point-1",
            payload={"text": text, "chunk_hash": hashlib.sha256(text.encode("utf-8")).hexdigest()},
            vector=[0.1, 0.2],
        )
        client = FakeQdrantClient()
        client.created_collection = True
        client.scroll_points = [point]

        with patch.object(rag_service, "_get_qdrant_client", return_value=client):
            updated_count = rag_service.backfill_chunk_hashes()

        self.assertEqual(updated_count, 0)
        self.assertEqual(client.set_payload_calls, [])

    def test_backfill_paginates_and_scopes_points_by_document(self) -> None:
        points = [
            SimpleNamespace(id="1", payload={"document_id": "doc-1", "text": "first"}, vector=[0.1]),
            SimpleNamespace(id="2", payload={"document_id": "doc-2", "text": "other"}, vector=[0.2]),
            SimpleNamespace(id="3", payload={"document_id": "doc-1", "text": "second", "chunk_hash": "bad"}, vector=[0.3]),
            SimpleNamespace(id="4", payload={"document_id": "doc-1", "text": "third"}, vector=[0.4]),
        ]
        client = FakeQdrantClient()
        client.created_collection = True
        client.scroll_points = points

        with (
            patch.object(rag_service, "_get_qdrant_client", return_value=client),
            patch.object(rag_service, "QDRANT_BATCH_SIZE", 2),
        ):
            updated_count = rag_service.backfill_chunk_hashes("doc-1")

        self.assertEqual(updated_count, 3)
        self.assertEqual(len(client.scroll_calls), 2)
        self.assertNotIn("chunk_hash", points[1].payload)
        self.assertTrue(all(call["scroll_filter"] is not None for call in client.scroll_calls))

    def test_search_returns_matching_source_and_page(self) -> None:
        point = SimpleNamespace(
            payload={"text": "relevant text", "source": "guide.pdf", "page_number": 4},
            score=0.82,
        )
        client = FakeQdrantClient()
        client.created_collection = True
        client.query_points = lambda **_: SimpleNamespace(points=[point])  # type: ignore[attr-defined]
        with (
            patch.object(rag_service, "_get_embedding_model", return_value=FakeEmbeddingModel()),
            patch.object(rag_service, "_get_qdrant_client", return_value=client),
            patch.dict(os.environ, {"RAG_TOP_K": "3", "RAG_SCORE_THRESHOLD": "0.35"}),
        ):
            chunks = rag_service.search_similar_chunks("question")

        self.assertEqual(
            chunks,
            [rag_service.RetrievedChunk("relevant text", "guide.pdf", 4, 0.82)],
        )

    def test_search_skips_embedding_when_collection_does_not_exist(self) -> None:
        client = FakeQdrantClient()
        with (
            patch.object(rag_service, "_get_embedding_model") as get_model,
            patch.object(rag_service, "_get_qdrant_client", return_value=client),
        ):
            chunks = rag_service.search_similar_chunks("question")

        self.assertEqual(chunks, [])
        get_model.assert_not_called()

    def test_search_filter_excludes_staged_points(self) -> None:
        client = FakeQdrantClient()
        client.created_collection = True
        captured: dict[str, object] = {}

        def query_points(**kwargs: object) -> SimpleNamespace:
            captured.update(kwargs)
            return SimpleNamespace(points=[])

        client.query_points = query_points  # type: ignore[attr-defined]
        with (
            patch.object(rag_service, "_get_embedding_model", return_value=FakeEmbeddingModel()),
            patch.object(rag_service, "_get_qdrant_client", return_value=client),
            patch.dict(os.environ, {"RAG_TOP_K": "3", "RAG_SCORE_THRESHOLD": "0.35"}),
        ):
            self.assertEqual(rag_service.search_similar_chunks("question"), [])

        query_filter = captured["query_filter"]
        condition = query_filter.must_not[0]  # type: ignore[attr-defined]
        self.assertEqual(condition.key, "is_staged")
        self.assertIs(condition.match.value, True)

    def test_deletion_filters_by_document_id(self) -> None:
        client = FakeQdrantClient()
        client.created_collection = True
        with patch.object(rag_service, "_get_qdrant_client", return_value=client):
            rag_service.delete_document_vectors("doc-1")

        selector = client.delete_args["points_selector"]  # type: ignore[index]
        condition = selector.filter.must[0]  # type: ignore[attr-defined]
        self.assertEqual(condition.key, "document_id")
        self.assertEqual(condition.match.value, "doc-1")

    def test_pipeline_indexes_searches_and_deletes_in_qdrant(self) -> None:
        client = QdrantClient(":memory:")
        pages = [(1, "first page text"), (2, "second page text")]
        try:
            with (
                patch.object(rag_service, "_extract_pdf_pages", return_value=pages),
                patch.object(rag_service, "_get_embedding_model", return_value=FakeEmbeddingModel()),
                patch.object(rag_service, "_get_qdrant_client", return_value=client),
                patch.dict(
                    os.environ,
                    {
                        "CHUNK_SIZE": "100",
                        "CHUNK_OVERLAP": "10",
                        "RAG_TOP_K": "5",
                        "RAG_SCORE_THRESHOLD": "0.35",
                    },
                ),
            ):
                self.assertEqual(rag_service.index_pdf(Path("sample.pdf"), "doc-1", "sample.pdf"), 2)
                retrieved = rag_service.search_similar_chunks("question")
                self.assertEqual({chunk.page_number for chunk in retrieved}, {1, 2})

                rag_service.delete_document_vectors("doc-1")
                self.assertEqual(rag_service.search_similar_chunks("question"), [])
        finally:
            client.close()

    def test_staging_reuses_a_chunk_moved_to_another_page(self) -> None:
        old_vector = [0.25, 0.75]
        old_point = SimpleNamespace(
            id="old-point",
            payload={"document_id": "doc-1", "text": "moved content", "page_number": 1},
            vector=old_vector,
        )
        client = FakeQdrantClient()
        client.created_collection = True
        client.scroll_points = [old_point]
        model = FakeEmbeddingModel()

        with (
            patch.object(rag_service, "_extract_pdf_pages", return_value=[(3, "moved content")]),
            patch.object(rag_service, "_get_qdrant_client", return_value=client),
            patch.object(rag_service, "_get_embedding_model", return_value=model),
            patch.dict(os.environ, {"CHUNK_SIZE": "100", "CHUNK_OVERLAP": "10"}),
        ):
            result = rag_service.stage_pdf_replacement(
                Path("replacement.pdf"), "doc-1", "version-1", "original.pdf"
            )

        self.assertEqual(result.reused_chunk_count, 1)
        self.assertEqual(len(client.upserted_points), 1)
        staged = client.upserted_points[0]
        self.assertEqual(staged.vector, old_vector)  # type: ignore[attr-defined]
        self.assertEqual(staged.payload["page_number"], 3)  # type: ignore[attr-defined]
        self.assertEqual(staged.payload["document_id"], "version-1")  # type: ignore[attr-defined]
        self.assertEqual(staged.payload["target_document_id"], "doc-1")  # type: ignore[attr-defined]
        self.assertIs(staged.payload["is_staged"], True)  # type: ignore[attr-defined]

    def test_staging_embeds_only_new_chunks_and_does_not_copy_removed_chunks(self) -> None:
        old_point = SimpleNamespace(
            id="old-point",
            payload={"document_id": "doc-1", "text": "removed content"},
            vector=[0.1, 0.2],
        )
        client = FakeQdrantClient()
        client.created_collection = True
        client.scroll_points = [old_point]

        class RecordingModel(FakeEmbeddingModel):
            encoded_texts: list[str] = []

            def encode(self, texts: object, **kwargs: object) -> list[FakeVector] | FakeVector:
                if not isinstance(texts, str):
                    self.encoded_texts = list(texts)  # type: ignore[arg-type]
                return super().encode(texts, **kwargs)

        model = RecordingModel()
        with (
            patch.object(rag_service, "_extract_pdf_pages", return_value=[(1, "new content")]),
            patch.object(rag_service, "_get_qdrant_client", return_value=client),
            patch.object(rag_service, "_get_embedding_model", return_value=model),
            patch.dict(os.environ, {"CHUNK_SIZE": "100", "CHUNK_OVERLAP": "10"}),
        ):
            result = rag_service.stage_pdf_replacement(
                Path("replacement.pdf"), "doc-1", "version-2", "original.pdf"
            )

        self.assertEqual(result.reused_chunk_count, 0)
        self.assertEqual(model.encoded_texts, ["new content"])
        self.assertEqual(
            [point.payload["text"] for point in client.upserted_points],  # type: ignore[attr-defined]
            ["new content"],
        )

    def test_staging_matches_repeated_identical_chunks_by_occurrence(self) -> None:
        old_points = [
            SimpleNamespace(
                id=f"old-{index}",
                payload={"document_id": "doc-1", "text": "repeated text"},
                vector=[float(index), 0.5],
            )
            for index in (1, 2)
        ]
        client = FakeQdrantClient()
        client.created_collection = True
        client.scroll_points = old_points
        model = FakeEmbeddingModel()
        with (
            patch.object(
                rag_service,
                "_extract_pdf_pages",
                return_value=[(1, "repeated text"), (2, "repeated text")],
            ),
            patch.object(rag_service, "_get_qdrant_client", return_value=client),
            patch.object(rag_service, "_get_embedding_model", return_value=model) as get_model,
            patch.dict(os.environ, {"CHUNK_SIZE": "100", "CHUNK_OVERLAP": "10"}),
        ):
            result = rag_service.stage_pdf_replacement(
                Path("replacement.pdf"), "doc-1", "version-3", "original.pdf"
            )

        self.assertEqual(result.reused_chunk_count, 2)
        self.assertEqual(
            [point.vector for point in client.upserted_points],  # type: ignore[attr-defined]
            [[1.0, 0.5], [2.0, 0.5]],
        )
        self.assertEqual(len({point.id for point in client.upserted_points}), 2)  # type: ignore[attr-defined]
        get_model.assert_not_called()

    def test_chat_does_not_call_llm_when_no_chunks_match(self) -> None:
        with (
            patch.object(chat_service, "search_similar_chunks", return_value=[]),
            patch.object(chat_service, "generate_llm_response") as generate,
        ):
            response = chat_service.get_chat_response("question")

        self.assertIsInstance(response, ChatResponse)
        self.assertIn("couldn't find relevant information", response.response)
        generate.assert_not_called()

    def test_chat_sends_retrieved_context_to_llm(self) -> None:
        chunks = [rag_service.RetrievedChunk("answer text", "guide.pdf", 4, 0.82)]
        with (
            patch.object(chat_service, "search_similar_chunks", return_value=chunks),
            patch.object(chat_service, "generate_llm_response", return_value="Grounded answer.") as generate,
        ):
            response = chat_service.get_chat_response("question")

        self.assertEqual(response.response, "Grounded answer.")
        generate.assert_called_once_with(
            "question",
            "[Source: guide.pdf, page 4]\nanswer text",
        )


class DocumentLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_upload_creates_document_with_sha256_hash(self) -> None:
        contents = b"%PDF-first document"
        session = FakeDocumentSession()

        with TemporaryDirectory() as temp_dir:
            upload_dir = Path(temp_dir)
            with (
                patch.object(document_service, "UPLOAD_DIR", upload_dir),
                patch.object(document_service, "index_pdf") as index_pdf,
            ):
                upload = UploadFile(filename="first.pdf", file=BytesIO(contents))
                response, created = await document_service.save_document(
                    upload, cast(Session, session)
                )

            self.assertTrue(created)
            self.assertEqual(response.name, "first.pdf")
            self.assertEqual(len(session.documents), 1)
            self.assertEqual(
                session.documents[0].file_hash, hashlib.sha256(contents).hexdigest()
            )
            self.assertEqual(
                (upload_dir / session.documents[0].stored_name).read_bytes(), contents
            )
            index_pdf.assert_called_once()

    async def test_same_pdf_with_different_filename_returns_existing_document(self) -> None:
        contents = b"%PDF-same bytes"
        file_hash = hashlib.sha256(contents).hexdigest()
        existing = _document(file_hash)
        session = FakeDocumentSession([existing])

        with TemporaryDirectory() as temp_dir:
            upload_dir = Path(temp_dir)
            with (
                patch.object(document_service, "UPLOAD_DIR", upload_dir),
                patch.object(document_service, "uuid4") as generate_uuid,
                patch.object(document_service, "index_pdf") as index_pdf,
            ):
                upload = UploadFile(filename="renamed.pdf", file=BytesIO(contents))
                response, created = await document_service.save_document(
                    upload, cast(Session, session)
                )

            self.assertFalse(created)
            self.assertEqual(response.id, existing.id)
            self.assertEqual(response.name, existing.name)
            self.assertEqual(len(session.documents), 1)
            self.assertEqual(session.added, [])
            self.assertEqual(session.commit_count, 0)
            self.assertEqual(list(upload_dir.glob("*.pdf")), [])
            generate_uuid.assert_not_called()
            index_pdf.assert_not_called()

    async def test_duplicate_upload_does_not_add_or_index_another_document(self) -> None:
        contents = b"%PDF-duplicate"
        existing = _document(hashlib.sha256(contents).hexdigest())
        session = FakeDocumentSession([existing])
        with (
            patch.object(document_service, "index_pdf") as index_pdf,
            patch.object(document_service, "UPLOAD_DIR", Path("/unused/upload/path")),
        ):
            upload = UploadFile(filename="duplicate.pdf", file=BytesIO(contents))
            await document_service.save_document(upload, cast(Session, session))

        self.assertEqual(len(session.documents), 1)
        self.assertEqual(session.added, [])
        index_pdf.assert_not_called()

    async def test_different_pdf_content_creates_a_new_document(self) -> None:
        old_contents = b"%PDF-old document"
        new_contents = b"%PDF-new document"
        existing = _document(hashlib.sha256(old_contents).hexdigest())
        session = FakeDocumentSession([existing])

        with TemporaryDirectory() as temp_dir:
            with (
                patch.object(document_service, "UPLOAD_DIR", Path(temp_dir)),
                patch.object(document_service, "index_pdf") as index_pdf,
            ):
                upload = UploadFile(filename="new.pdf", file=BytesIO(new_contents))
                response, created = await document_service.save_document(
                    upload, cast(Session, session)
                )

        self.assertTrue(created)
        self.assertNotEqual(response.id, existing.id)
        self.assertEqual(len(session.documents), 2)
        self.assertEqual(
            session.documents[-1].file_hash, hashlib.sha256(new_contents).hexdigest()
        )
        index_pdf.assert_called_once()

    async def test_hash_lookup_finds_an_existing_document(self) -> None:
        existing = _document("a" * 64)
        session = FakeDocumentSession([existing])

        self.assertIs(
            document_service._find_document_by_hash(cast(Session, session), "a" * 64),
            existing,
        )

    async def test_unique_hash_conflict_returns_winner_and_removes_losing_file(self) -> None:
        contents = b"%PDF-racing upload"
        file_hash = hashlib.sha256(contents).hexdigest()
        winner = _document(file_hash, "winning-document")
        session = FakeDocumentSession(race_document=winner)

        with TemporaryDirectory() as temp_dir:
            upload_dir = Path(temp_dir)
            with (
                patch.object(document_service, "UPLOAD_DIR", upload_dir),
                patch.object(document_service, "index_pdf") as index_pdf,
            ):
                upload = UploadFile(filename="racing.pdf", file=BytesIO(contents))
                response, created = await document_service.save_document(
                    upload, cast(Session, session)
                )

            self.assertFalse(created)
            self.assertEqual(response.id, winner.id)
            self.assertEqual(session.rollback_count, 1)
            self.assertEqual(len(session.documents), 1)
            self.assertEqual(list(upload_dir.glob("*.pdf")), [])
            index_pdf.assert_not_called()

    async def test_unrelated_integrity_error_is_not_treated_as_duplicate(self) -> None:
        contents = b"%PDF-unrelated constraint failure"
        session = FakeDocumentSession(integrity_error_on_commit=True)

        with TemporaryDirectory() as temp_dir:
            upload_dir = Path(temp_dir)
            with (
                patch.object(document_service, "UPLOAD_DIR", upload_dir),
                patch.object(document_service, "index_pdf"),
            ):
                upload = UploadFile(filename="failure.pdf", file=BytesIO(contents))
                with self.assertRaises(HTTPException) as error:
                    await document_service.save_document(upload, cast(Session, session))

            self.assertEqual(error.exception.status_code, 500)
            self.assertEqual(session.rollback_count, 2)
            self.assertEqual(session.documents, [])
            self.assertEqual(list(upload_dir.glob("*.pdf")), [])

    async def test_upload_endpoint_returns_201_for_new_and_200_for_duplicate(self) -> None:
        document_response = document_service._to_response(_document("b" * 64))
        with patch.object(
            document_service,
            "save_document",
            side_effect=[(document_response, True), (document_response, False)],
        ):
            new_response = Response(status_code=201)
            await documents_router.upload_document(
                new_response, cast(UploadFile, object()), cast(Session, object())
            )
            duplicate_response = Response(status_code=201)
            await documents_router.upload_document(
                duplicate_response, cast(UploadFile, object()), cast(Session, object())
            )

        self.assertEqual(new_response.status_code, 201)
        self.assertEqual(duplicate_response.status_code, 200)

    async def test_database_dependency_closes_session(self) -> None:
        class FakeSession:
            closed = False

            def close(self) -> None:
                self.closed = True

        session = FakeSession()
        with patch.object(database, "SessionLocal", return_value=session):
            dependency = database.get_db()
            self.assertIs(next(dependency), session)
            dependency.close()

        self.assertTrue(session.closed)

    async def test_upload_preserves_file_and_metadata_if_vector_rollback_fails(self) -> None:
        class FakeSession:
            def __init__(self) -> None:
                self.added: list[object] = []
                self.deleted: list[object] = []

            def add(self, instance: object) -> None:
                self.added.append(instance)

            def scalar(self, _: object) -> None:
                return None

            def commit(self) -> None:
                pass

            def rollback(self) -> None:
                pass

            def delete(self, instance: object) -> None:
                self.deleted.append(instance)

        session = FakeSession()

        with TemporaryDirectory() as temp_dir:
            upload_dir = Path(temp_dir)
            with (
                patch.object(document_service, "UPLOAD_DIR", upload_dir),
                patch.object(
                    document_service,
                    "index_pdf",
                    side_effect=HTTPException(status_code=503, detail="index failed"),
                ),
                patch.object(
                    document_service,
                    "delete_document_vectors",
                    side_effect=HTTPException(status_code=503, detail="rollback failed"),
                ),
            ):
                upload = UploadFile(filename="sample.pdf", file=BytesIO(b"%PDF-test"))
                with self.assertRaises(HTTPException):
                    await document_service.save_document(upload, cast(Session, session))

            self.assertEqual(len(list(upload_dir.glob("*.pdf"))), 1)
            self.assertEqual(len(session.added), 1)
            self.assertEqual(session.deleted, [])


class DocumentReplacementTests(unittest.IsolatedAsyncioTestCase):
    async def test_identical_pdf_replacement_is_a_no_op(self) -> None:
        contents = b"%PDF-current"
        document = _document(hashlib.sha256(contents).hexdigest())
        session = FakeReplacementSession([document])

        with (
            patch.object(document_service, "UPLOAD_DIR", Path("/unused/upload/path")),
            patch.object(document_service, "stage_pdf_replacement") as stage,
        ):
            response = await document_service.replace_document(
                document.id,
                UploadFile(filename="renamed.pdf", file=BytesIO(contents)),
                cast(Session, session),
            )

        self.assertEqual(response.id, document.id)
        self.assertEqual(session.commit_count, 0)
        stage.assert_not_called()

    async def test_modified_pdf_keeps_document_id_and_activates_version(self) -> None:
        old_contents = b"%PDF-old"
        new_contents = b"%PDF-new"
        document = _document(hashlib.sha256(old_contents).hexdigest())
        session = FakeReplacementSession([document])
        old_point = SimpleNamespace(
            id="old-point",
            payload={"document_id": document.id, "text": "old text"},
            vector=[0.25, 0.75],
        )
        client = FakeQdrantClient()
        client.created_collection = True
        client.scroll_points = [old_point]

        with TemporaryDirectory() as temp_dir:
            upload_dir = Path(temp_dir)
            old_path = upload_dir / document.stored_name
            old_path.write_bytes(old_contents)
            with (
                patch.object(document_service, "UPLOAD_DIR", upload_dir),
                patch.object(document_service, "uuid4", return_value=UUID(
                    "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
                )),
                patch.object(rag_service, "_extract_pdf_pages", return_value=[(1, "new text")]),
                patch.object(rag_service, "_get_qdrant_client", return_value=client),
                patch.object(rag_service, "_get_embedding_model", return_value=FakeEmbeddingModel()),
                patch.dict(os.environ, {"CHUNK_SIZE": "100", "CHUNK_OVERLAP": "10"}),
            ):
                response = await document_service.replace_document(
                    document.id,
                    UploadFile(filename="updated.pdf", file=BytesIO(new_contents)),
                    cast(Session, session),
                )

            self.assertEqual(response.id, document.id)
            self.assertEqual(document.name, "original.pdf")
            self.assertEqual(document.status, "indexed")
            self.assertEqual(document.file_hash, hashlib.sha256(new_contents).hexdigest())
            self.assertEqual(document.active_version_id, "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
            self.assertTrue((upload_dir / "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa.pdf").is_file())
            self.assertFalse(old_path.exists())
            self.assertEqual(len(session.versions), 1)
            self.assertEqual(session.versions[0].status, "active")
            self.assertEqual(session.versions[0].reused_chunk_count, 0)
            self.assertEqual(len(client.scroll_points), 1)
            active_point = client.scroll_points[0]
            self.assertEqual(active_point.payload["document_id"], document.id)
            self.assertEqual(
                active_point.payload["version_id"],
                "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            )
            self.assertIs(active_point.payload["is_staged"], False)

    async def test_hash_conflict_returns_409_without_staging(self) -> None:
        contents = b"%PDF-already-used"
        target = _document("a" * 64, "target-document")
        other = _document(hashlib.sha256(contents).hexdigest(), "other-document")
        session = FakeReplacementSession([target, other])

        with patch.object(document_service, "stage_pdf_replacement") as stage:
            with self.assertRaises(HTTPException) as error:
                await document_service.replace_document(
                    target.id,
                    UploadFile(filename="conflict.pdf", file=BytesIO(contents)),
                    cast(Session, session),
                )

        self.assertEqual(error.exception.status_code, 409)
        stage.assert_not_called()

    async def test_historical_hash_owned_by_another_document_conflicts(self) -> None:
        contents = b"%PDF-historical"
        target = _document("a" * 64, "target-document")
        previous_version = DocumentVersion(
            id="previous-version",
            document_id="other-document",
            uploaded_filename="old.pdf",
            stored_filename="previous-version.pdf",
            file_hash=hashlib.sha256(contents).hexdigest(),
            status="retired",
            chunk_count=1,
            reused_chunk_count=0,
        )
        session = FakeReplacementSession([target])
        session.versions.append(previous_version)

        with self.assertRaises(HTTPException) as error:
            await document_service.replace_document(
                target.id,
                UploadFile(filename="historical.pdf", file=BytesIO(contents)),
                cast(Session, session),
            )

        self.assertEqual(error.exception.status_code, 409)

    async def test_missing_document_returns_404(self) -> None:
        with self.assertRaises(HTTPException) as error:
            await document_service.replace_document(
                "missing",
                UploadFile(filename="replacement.pdf", file=BytesIO(b"%PDF-content")),
                cast(Session, FakeReplacementSession()),
            )

        self.assertEqual(error.exception.status_code, 404)

    async def test_staging_failure_preserves_existing_document_and_pdf(self) -> None:
        old_contents = b"%PDF-old"
        document = _document(hashlib.sha256(old_contents).hexdigest())
        session = FakeReplacementSession([document])

        with TemporaryDirectory() as temp_dir:
            upload_dir = Path(temp_dir)
            old_path = upload_dir / document.stored_name
            old_path.write_bytes(old_contents)
            with (
                patch.object(document_service, "UPLOAD_DIR", upload_dir),
                patch.object(
                    document_service,
                    "stage_pdf_replacement",
                    side_effect=HTTPException(status_code=503, detail="staging failed"),
                ),
                patch.object(document_service, "discard_version_points") as discard,
            ):
                with self.assertRaises(HTTPException) as error:
                    await document_service.replace_document(
                        document.id,
                        UploadFile(filename="replacement.pdf", file=BytesIO(b"%PDF-new")),
                        cast(Session, session),
                    )

            self.assertEqual(error.exception.status_code, 503)
            self.assertEqual(document.stored_name, f"{document.id}.pdf")
            self.assertTrue(old_path.is_file())
            self.assertEqual(list(upload_dir.glob("*.pdf")), [old_path])
            discard.assert_called_once()

    async def test_embedding_failure_preserves_existing_version_and_vectors(self) -> None:
        old_contents = b"%PDF-old"
        document = _document(hashlib.sha256(old_contents).hexdigest())
        session = FakeReplacementSession([document])
        old_point = SimpleNamespace(
            id="old-point",
            payload={"document_id": document.id, "text": "old chunk"},
            vector=[0.1, 0.2],
        )
        client = FakeQdrantClient()
        client.created_collection = True
        client.scroll_points = [old_point]

        class FailingEmbeddingModel:
            def encode(self, *_: object, **__: object) -> object:
                raise RuntimeError("embedding failed")

        with TemporaryDirectory() as temp_dir:
            upload_dir = Path(temp_dir)
            old_path = upload_dir / document.stored_name
            old_path.write_bytes(old_contents)
            with (
                patch.object(document_service, "UPLOAD_DIR", upload_dir),
                patch.object(rag_service, "_extract_pdf_pages", return_value=[(1, "new chunk")]),
                patch.object(rag_service, "_get_qdrant_client", return_value=client),
                patch.object(rag_service, "_get_embedding_model", return_value=FailingEmbeddingModel()),
                patch.object(document_service, "discard_version_points"),
                patch.dict(os.environ, {"CHUNK_SIZE": "100", "CHUNK_OVERLAP": "10"}),
            ):
                with self.assertRaises(HTTPException) as error:
                    await document_service.replace_document(
                        document.id,
                        UploadFile(filename="replacement.pdf", file=BytesIO(b"%PDF-new")),
                        cast(Session, session),
                    )

            self.assertEqual(error.exception.status_code, 503)
            self.assertEqual(document.stored_name, f"{document.id}.pdf")
            self.assertTrue(old_path.is_file())
            self.assertEqual(client.scroll_points, [old_point])
            self.assertEqual(session.versions, [])

    async def test_database_activation_failure_rolls_back_to_old_version(self) -> None:
        old_contents = b"%PDF-old"
        document = _document(hashlib.sha256(old_contents).hexdigest())
        session = FakeReplacementSession([document], fail_commit=True)
        staged = rag_service.StagedPdfIndex(["new-point"], 1, 0)

        with TemporaryDirectory() as temp_dir:
            upload_dir = Path(temp_dir)
            old_path = upload_dir / document.stored_name
            old_path.write_bytes(old_contents)
            with (
                patch.object(document_service, "UPLOAD_DIR", upload_dir),
                patch.object(document_service, "stage_pdf_replacement", return_value=staged),
                patch.object(document_service, "set_point_payload"),
                patch.object(document_service, "discard_version_points") as discard,
            ):
                with self.assertRaises(HTTPException) as error:
                    await document_service.replace_document(
                        document.id,
                        UploadFile(filename="replacement.pdf", file=BytesIO(b"%PDF-new")),
                        cast(Session, session),
                    )

            self.assertEqual(error.exception.status_code, 500)
            self.assertEqual(document.stored_name, f"{document.id}.pdf")
            self.assertIsNone(document.active_version_id)
            self.assertTrue(old_path.is_file())
            self.assertEqual(list(upload_dir.glob("*.pdf")), [old_path])
            self.assertEqual(session.versions, [])
            discard.assert_called_once()

    async def test_old_point_deletion_failure_can_be_retried_safely(self) -> None:
        old_contents = b"%PDF-old"
        new_contents = b"%PDF-new"
        document = _document(hashlib.sha256(old_contents).hexdigest())
        session = FakeReplacementSession([document])
        staged = rag_service.StagedPdfIndex(["new-point"], 1, 0)
        deletion_error = HTTPException(status_code=503, detail="delete failed")

        with TemporaryDirectory() as temp_dir:
            upload_dir = Path(temp_dir)
            old_path = upload_dir / document.stored_name
            old_path.write_bytes(old_contents)
            with (
                patch.object(document_service, "UPLOAD_DIR", upload_dir),
                patch.object(document_service, "uuid4", return_value=UUID(
                    "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
                )),
                patch.object(document_service, "stage_pdf_replacement", return_value=staged),
                patch.object(document_service, "get_version_point_ids", return_value=["new-point"]),
                patch.object(document_service, "get_stale_document_point_ids", return_value=["old-point"]),
                patch.object(document_service, "set_point_payload"),
                patch.object(
                    document_service,
                    "delete_point_ids",
                    side_effect=[deletion_error, None],
                ),
            ):
                with self.assertRaises(HTTPException) as error:
                    await document_service.replace_document(
                        document.id,
                        UploadFile(filename="replacement.pdf", file=BytesIO(new_contents)),
                        cast(Session, session),
                    )
                self.assertEqual(error.exception.status_code, 503)
                self.assertEqual(document.active_version_id, "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
                self.assertEqual(session.versions[0].status, "cleanup_pending")
                self.assertTrue(old_path.is_file())

                document_service.retry_pending_version_cleanup(
                    session.versions[0].id, cast(Session, session)
                )

            self.assertEqual(session.versions[0].status, "active")
            self.assertFalse(old_path.exists())

    async def test_pending_older_cleanup_waits_for_new_active_version(self) -> None:
        document = _document("a" * 64)
        document.active_version_id = "version-2"
        pending_version = DocumentVersion(
            id="version-1",
            document_id=document.id,
            uploaded_filename="one.pdf",
            stored_filename="version-1.pdf",
            file_hash="b" * 64,
            status="cleanup_pending",
            chunk_count=1,
            reused_chunk_count=0,
            previous_stored_name=document.stored_name,
        )
        current_version = DocumentVersion(
            id="version-2",
            document_id=document.id,
            uploaded_filename="two.pdf",
            stored_filename="version-2.pdf",
            file_hash="c" * 64,
            status="cleanup_pending",
            chunk_count=1,
            reused_chunk_count=0,
        )
        session = FakeReplacementSession([document])
        session.versions = [pending_version, current_version]

        with (
            TemporaryDirectory() as temp_dir,
            patch.object(document_service, "UPLOAD_DIR", Path(temp_dir)),
            patch.object(document_service, "discard_version_points") as discard,
        ):
            version_path = Path(temp_dir) / pending_version.stored_filename
            version_path.write_bytes(b"%PDF-old-version")
            document_service.retry_pending_version_cleanup(
                pending_version.id, cast(Session, session)
            )

            self.assertTrue(version_path.exists())
            self.assertEqual(pending_version.status, "cleanup_pending")
            discard.assert_not_called()

    async def test_cleanup_does_not_remove_a_version_superseded_during_activation(self) -> None:
        document = _document("a" * 64)
        document.active_version_id = "version-2"
        old_version = DocumentVersion(
            id="version-1",
            document_id=document.id,
            uploaded_filename="one.pdf",
            stored_filename="version-1.pdf",
            file_hash="b" * 64,
            status="cleanup_pending",
            chunk_count=1,
            reused_chunk_count=0,
        )
        session = FakeReplacementSession([document])

        with (
            patch.object(document_service, "get_version_point_ids") as get_points,
            patch.object(document_service, "delete_point_ids") as delete_points,
        ):
            document_service._finish_version_cleanup(
                cast(Session, session), document, old_version
            )

        get_points.assert_not_called()
        delete_points.assert_not_called()
        self.assertEqual(session.rollback_count, 1)

    async def test_replace_endpoint_defaults_to_http_200(self) -> None:
        route = next(
            route
            for route in documents_router.router.routes
            if getattr(route, "path", None) == "/api/documents/{document_id}"
            and "PUT" in getattr(route, "methods", set())
        )
        self.assertEqual(route.status_code, 200)


if __name__ == "__main__":
    unittest.main()
