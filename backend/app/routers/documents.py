from fastapi import APIRouter, Depends, File, Response, UploadFile
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import DocumentResponse
from app.services import document_service

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post("", response_model=DocumentResponse, status_code=201)
async def upload_document(
    response: Response, file: UploadFile = File(...), db: Session = Depends(get_db)
) -> DocumentResponse:
    document, created = await document_service.save_document(file, db)
    if not created:
        response.status_code = 200
    return document


@router.get("", response_model=list[DocumentResponse])
def get_documents(db: Session = Depends(get_db)) -> list[DocumentResponse]:
    return document_service.list_documents(db)


@router.put("/{document_id}", response_model=DocumentResponse, status_code=200)
async def replace_document(
    document_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    return await document_service.replace_document(document_id, file, db)


@router.delete("/{document_id}", status_code=204)
def remove_document(document_id: str, db: Session = Depends(get_db)) -> None:
    document_service.delete_document(document_id, db)
