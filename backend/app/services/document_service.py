from datetime import datetime, timezone
import hashlib
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import UPLOAD_DIR, SessionLocal
from app.models import Document, DocumentVersion
from app.schemas import DocumentResponse
from app.services.rag_service import (
    delete_document_vectors,
    delete_point_ids,
    discard_version_points,
    get_stale_document_point_ids,
    get_version_point_ids,
    index_pdf,
    set_point_payload,
    stage_pdf_replacement,
)

logger = logging.getLogger(__name__)


def _to_response(document: Document) -> DocumentResponse:
    return DocumentResponse(
        id=document.id,
        name=document.name,
        status=document.status,
        uploaded_at=document.uploaded_at.isoformat(),
    )


def _find_document_by_hash(db: Session, file_hash: str) -> Document | None:
    return db.scalar(select(Document).where(Document.file_hash == file_hash))


def _remove_pdf(path: Path, identifier: str) -> bool:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove PDF file for %s.", identifier)
        return False
    return True


def _record_staging_cleanup(
    db: Session,
    *,
    version_id: str,
    document_id: str,
    uploaded_filename: str,
    stored_filename: str,
    file_hash: str,
    chunk_count: int,
    reused_chunk_count: int,
    previous_stored_name: str,
    previous_version_id: str | None,
) -> None:
    try:
        db.rollback()
        db.add(
            DocumentVersion(
                id=version_id,
                document_id=document_id,
                uploaded_filename=uploaded_filename,
                stored_filename=stored_filename,
                file_hash=file_hash,
                status="staging_cleanup_pending",
                chunk_count=chunk_count,
                reused_chunk_count=reused_chunk_count,
                previous_stored_name=previous_stored_name,
                previous_version_id=previous_version_id,
            )
        )
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Could not record cleanup for staged version %s.", version_id)


def _discard_unactivated_version(
    db: Session,
    *,
    version_id: str,
    document_id: str,
    uploaded_filename: str,
    stored_filename: str,
    file_hash: str,
    chunk_count: int,
    reused_chunk_count: int,
    previous_stored_name: str,
    previous_version_id: str | None,
) -> None:
    points_removed = True
    try:
        discard_version_points(version_id)
    except Exception:
        points_removed = False
        logger.exception("Could not discard points for failed version %s.", version_id)

    file_removed = _remove_pdf(UPLOAD_DIR / stored_filename, version_id)
    if not points_removed or not file_removed:
        _record_staging_cleanup(
            db,
            version_id=version_id,
            document_id=document_id,
            uploaded_filename=uploaded_filename,
            stored_filename=stored_filename,
            file_hash=file_hash,
            chunk_count=chunk_count,
            reused_chunk_count=reused_chunk_count,
            previous_stored_name=previous_stored_name,
            previous_version_id=previous_version_id,
        )


def _finish_version_cleanup(
    db: Session, document: Document, version: DocumentVersion
) -> None:
    locked_document = db.scalar(
        select(Document)
        .where(Document.id == document.id)
        .with_for_update()
    )
    if locked_document is None:
        raise RuntimeError("Cannot finalize a version for a missing document.")
    if locked_document.active_version_id != version.id:
        db.rollback()
        return
    document = locked_document

    new_point_ids = get_version_point_ids(version.id)
    if len(new_point_ids) != version.chunk_count:
        raise RuntimeError("The active Qdrant point count does not match the staged version.")
    set_point_payload(new_point_ids, {"is_staged": False})

    old_point_ids = get_stale_document_point_ids(document.id, version.id)
    set_point_payload(old_point_ids, {"is_staged": True})
    delete_point_ids(old_point_ids)

    if version.previous_stored_name:
        old_pdf = UPLOAD_DIR / Path(version.previous_stored_name).name
        if not _remove_pdf(old_pdf, version.id):
            raise RuntimeError("Could not retire the previous PDF file.")

    if version.previous_version_id:
        previous_version = db.get(DocumentVersion, version.previous_version_id)
        if previous_version is not None:
            previous_version.status = "retired"
    version.status = "active"
    db.commit()


def retry_pending_version_cleanup(version_id: str, db: Session) -> None:
    version = db.get(DocumentVersion, version_id)
    if version is None:
        return

    if version.status == "staging_cleanup_pending":
        discard_version_points(version.id)
        if not _remove_pdf(UPLOAD_DIR / version.stored_filename, version.id):
            raise RuntimeError(f"Could not remove the failed PDF for version {version.id}.")
        version.status = "failed"
        db.commit()
        return

    if version.status != "cleanup_pending":
        return

    document = db.get(Document, version.document_id)
    if document is None:
        discard_version_points(version.id)
        _remove_pdf(UPLOAD_DIR / version.stored_filename, version.id)
        version.status = "failed"
        db.commit()
        return

    if document.active_version_id != version.id:
        active_version = (
            db.get(DocumentVersion, document.active_version_id)
            if document.active_version_id is not None
            else None
        )
        if active_version is None or active_version.status != "active":
            db.rollback()
            return
        discard_version_points(version.id)
        if document.stored_name != version.stored_filename:
            _remove_pdf(UPLOAD_DIR / version.stored_filename, version.id)
        if (
            version.previous_stored_name
            and document.stored_name != version.previous_stored_name
        ):
            _remove_pdf(UPLOAD_DIR / Path(version.previous_stored_name).name, version.id)
        version.status = "retired"
        db.commit()
        return

    _finish_version_cleanup(db, document, version)


def recover_pending_version_cleanup() -> None:
    with SessionLocal() as db:
        version_ids = list(
            db.scalars(
                select(DocumentVersion.id).where(
                    DocumentVersion.status.in_(
                        ["cleanup_pending", "staging_cleanup_pending"]
                    )
                )
            )
        )

    for version_id in version_ids:
        with SessionLocal() as db:
            try:
                retry_pending_version_cleanup(version_id, db)
            except Exception:
                db.rollback()
                logger.exception("Could not retry cleanup for version %s.", version_id)


def list_documents(db: Session) -> list[DocumentResponse]:
    documents = db.scalars(select(Document).order_by(Document.uploaded_at.desc())).all()
    return [_to_response(document) for document in documents]


def reindex_pending_documents() -> None:
    with SessionLocal() as db:
        pending_documents = [
            (document.id, document.name, document.stored_name)
            for document in db.scalars(
                select(Document)
                .where(Document.status != "indexed")
                .order_by(Document.uploaded_at)
            )
        ]

    for document_id, name, stored_name in pending_documents:
        pdf_path = UPLOAD_DIR / stored_name
        if not pdf_path.is_file():
            logger.error("Cannot reindex document %s: local PDF is missing.", document_id)
            continue
        try:
            delete_document_vectors(document_id)
            index_pdf(pdf_path, document_id, name)
            with SessionLocal.begin() as db:
                document = db.get(Document, document_id)
                if document is not None:
                    document.status = "indexed"
        except Exception:
            logger.exception("Could not reindex pending document %s.", document_id)


async def save_document(file: UploadFile, db: Session) -> tuple[DocumentResponse, bool]:
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    document_id: str | None = None
    destination: Path | None = None
    document: Document | None = None
    metadata_saved = False

    try:
        contents = await file.read()
        if not contents.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")

        file_hash = hashlib.sha256(contents).hexdigest()
        existing_document = _find_document_by_hash(db, file_hash)
        if existing_document is not None:
            return _to_response(existing_document), False

        document_id = str(uuid4())
        stored_name = f"{document_id}.pdf"
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        destination = UPLOAD_DIR / stored_name
        destination.write_bytes(contents)
        document = Document(
            id=document_id,
            name=Path(file.filename).name,
            stored_name=stored_name,
            file_hash=file_hash,
            status="indexing",
            uploaded_at=datetime.now(timezone.utc),
        )
        db.add(document)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            existing_document = _find_document_by_hash(db, file_hash)
            if existing_document is None:
                raise
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove duplicate upload %s.", document_id)
            return _to_response(existing_document), False

        metadata_saved = True
        index_pdf(destination, document_id, document.name)
        document.status = "indexed"
        db.commit()
    except Exception as exc:
        logger.exception("Could not save and index document %s.", document_id or "unknown")
        db.rollback()
        vectors_cleared = not metadata_saved or (
            isinstance(exc, HTTPException) and exc.status_code == 422
        )
        if metadata_saved and document_id is not None and not vectors_cleared:
            try:
                delete_document_vectors(document_id)
                vectors_cleared = True
            except Exception:
                logger.exception("Could not roll back Qdrant vectors for document %s.", document_id)
        if metadata_saved and vectors_cleared and document is not None:
            metadata_removed = False
            try:
                db.delete(document)
                db.commit()
                metadata_removed = True
            except Exception:
                db.rollback()
                logger.exception("Could not roll back PostgreSQL metadata for document %s.", document_id)
            if metadata_removed and destination is not None:
                try:
                    destination.unlink(missing_ok=True)
                except OSError:
                    logger.exception("Could not remove failed upload %s.", document_id)
        elif not metadata_saved and destination is not None:
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove failed upload %s.", document_id)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=500, detail="Document upload and indexing failed.") from exc
    finally:
        await file.close()

    if document is None:
        raise RuntimeError("Document upload completed without creating a database record.")
    return _to_response(document), True


async def replace_document(
    document_id: str, file: UploadFile, db: Session
) -> DocumentResponse:
    uploaded_filename = Path(file.filename or "").name
    version_id: str | None = None
    stored_filename: str | None = None
    file_hash: str | None = None
    chunk_count = 0
    reused_chunk_count = 0
    previous_stored_name: str | None = None
    previous_version_id: str | None = None
    cleanup_done = False
    activation_committed = False

    try:
        if not uploaded_filename or Path(uploaded_filename).suffix.lower() != ".pdf":
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")

        contents = await file.read()
        if not contents.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")
        file_hash = hashlib.sha256(contents).hexdigest()

        document = db.scalar(
            select(Document)
            .where(Document.id == document_id)
            .with_for_update()
        )
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        duplicate = db.scalar(
            select(Document).where(
                Document.file_hash == file_hash,
                Document.id != document_id,
            )
        )
        duplicate_version = db.scalar(
            select(DocumentVersion).where(
                DocumentVersion.file_hash == file_hash,
                DocumentVersion.document_id != document_id,
            )
        )
        if duplicate is not None or duplicate_version is not None:
            raise HTTPException(
                status_code=409,
                detail="This PDF is already stored as another document.",
            )
        if document.file_hash == file_hash:
            return _to_response(document)

        version_id = str(uuid4())
        stored_filename = f"{version_id}.pdf"
        previous_stored_name = document.stored_name
        previous_version_id = document.active_version_id
        version = DocumentVersion(
            id=version_id,
            document_id=document.id,
            uploaded_filename=uploaded_filename,
            stored_filename=stored_filename,
            file_hash=file_hash,
            status="staging",
            previous_stored_name=previous_stored_name,
            previous_version_id=previous_version_id,
        )

        try:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            staged_pdf = UPLOAD_DIR / stored_filename
            staged_pdf.write_bytes(contents)
            db.add(version)
            # Insert the version row before documents.active_version_id points to it;
            # otherwise SQLAlchemy can flush the documents UPDATE first and violate
            # the circular foreign key.
            db.flush()

            staged_index = stage_pdf_replacement(
                staged_pdf,
                document.id,
                version.id,
                document.name,
            )
            chunk_count = staged_index.chunk_count
            reused_chunk_count = staged_index.reused_chunk_count
            version.chunk_count = chunk_count
            version.reused_chunk_count = reused_chunk_count

            set_point_payload(
                staged_index.staged_point_ids,
                {"document_id": document.id},
            )
            document.stored_name = stored_filename
            document.file_hash = file_hash
            document.active_version_id = version.id
            version.status = "cleanup_pending"
            version.activated_at = datetime.now(timezone.utc)
            db.commit()
            activation_committed = True
        except Exception as exc:
            db.rollback()
            _discard_unactivated_version(
                db,
                version_id=version.id,
                document_id=document.id,
                uploaded_filename=uploaded_filename,
                stored_filename=stored_filename,
                file_hash=file_hash,
                chunk_count=chunk_count,
                reused_chunk_count=reused_chunk_count,
                previous_stored_name=previous_stored_name,
                previous_version_id=previous_version_id,
            )
            cleanup_done = True
            if isinstance(exc, IntegrityError):
                db.rollback()
                duplicate = _find_document_by_hash(db, file_hash)
                if duplicate is not None and duplicate.id != document_id:
                    raise HTTPException(
                        status_code=409,
                        detail="This PDF is already stored as another document.",
                    ) from exc
            if isinstance(exc, HTTPException):
                raise
            logger.exception("Could not stage replacement for document %s.", document_id)
            raise HTTPException(
                status_code=500, detail="Document replacement failed before activation."
            ) from exc

        try:
            _finish_version_cleanup(db, document, version)
        except Exception as exc:
            db.rollback()
            logger.exception(
                "Replacement for document %s is active but cleanup is pending.",
                document_id,
            )
            raise HTTPException(
                status_code=503,
                detail="The replacement is active, but old-version cleanup is pending.",
            ) from exc

        return _to_response(document)
    except HTTPException:
        if version_id is not None and not activation_committed and not cleanup_done:
            db.rollback()
            _discard_unactivated_version(
                db,
                version_id=version_id,
                document_id=document_id,
                uploaded_filename=uploaded_filename,
                stored_filename=stored_filename or f"{version_id}.pdf",
                file_hash=file_hash or "",
                chunk_count=chunk_count,
                reused_chunk_count=reused_chunk_count,
                previous_stored_name=previous_stored_name or "",
                previous_version_id=previous_version_id,
            )
        raise
    except Exception as exc:
        if version_id is not None and not activation_committed and not cleanup_done:
            db.rollback()
            _discard_unactivated_version(
                db,
                version_id=version_id,
                document_id=document_id,
                uploaded_filename=uploaded_filename,
                stored_filename=stored_filename or f"{version_id}.pdf",
                file_hash=file_hash or "",
                chunk_count=chunk_count,
                reused_chunk_count=reused_chunk_count,
                previous_stored_name=previous_stored_name or "",
                previous_version_id=previous_version_id,
            )
        db.rollback()
        logger.exception("Could not replace document %s.", document_id)
        raise HTTPException(status_code=500, detail="Document replacement failed.") from exc
    finally:
        await file.close()


def delete_document(document_id: str, db: Session) -> None:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    stored_name = document.stored_name

    delete_document_vectors(document_id)
    try:
        (UPLOAD_DIR / stored_name).unlink(missing_ok=True)
    except OSError as exc:
        logger.exception("Could not delete local PDF for document %s.", document_id)
        raise HTTPException(status_code=500, detail="Could not delete the local PDF file.") from exc

    try:
        db.delete(document)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception("Could not delete PostgreSQL metadata for document %s.", document_id)
        raise HTTPException(status_code=500, detail="Could not delete document metadata.") from exc

    logger.info("Deleted document %s and its vectors.", document_id)
