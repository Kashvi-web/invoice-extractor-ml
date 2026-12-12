"""FastAPI REST API for structured invoice & prescription extraction and SQL queries."""

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from src.config import DEFAULT_DB_PATH, DEFAULT_LINE_MODEL_PATH
from src.database import DocumentRepository
from src.extractor import DocumentExtractor


class TextExtractionRequest(BaseModel):
    raw_text: str = Field(..., min_length=1, description="Raw OCR or pasted document text")
    save: bool = Field(True, description="Whether to persist extracted fields to SQL")


class LineItemOut(BaseModel):
    id: Optional[int] = None
    description: str
    quantity: float
    unit_price: Optional[float] = None
    line_total: float


class DocumentOut(BaseModel):
    id: Optional[int] = None
    vendor: str
    document_type: str
    document_number: Optional[str] = None
    document_date: Optional[str] = None
    currency: str
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    total: float
    confidence: float
    skew_angle_deg: float = 0.0
    line_items: List[LineItemOut] = []


def create_app(
    db_path: Path | str = DEFAULT_DB_PATH,
    checkpoint_path: Path | str = DEFAULT_LINE_MODEL_PATH,
) -> FastAPI:
    """Create a FastAPI instance wired to a SQL DocumentRepository and DocumentExtractor."""
    app = FastAPI(
        title="Invoice & Prescription Extractor API",
        version="1.0.0",
        description="OpenCV + PyTorch + SQL structured document extraction service.",
    )
    repo = DocumentRepository(db_path=db_path)
    extractor = DocumentExtractor.from_checkpoint(checkpoint_path)

    app.state.repo = repo
    app.state.extractor = extractor

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_loaded": extractor.line_model is not None}

    @app.post("/documents/extract-text", response_model=DocumentOut, status_code=201)
    def extract_text(payload: TextExtractionRequest):
        try:
            extracted = extractor.extract_from_text(payload.raw_text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        doc_id: Optional[int] = None
        if payload.save:
            doc_id = repo.insert_document(extracted)
            stored = repo.get_document(doc_id)
            if stored is not None:
                return stored

        data = extracted.to_dict()
        data["id"] = doc_id
        return data

    @app.post("/documents/extract", response_model=DocumentOut, status_code=201)
    async def extract_image(
        file: UploadFile = File(...),
        fallback_text: str = Form(""),
        save: bool = Form(True),
    ):
        raw_bytes = await file.read()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")

        try:
            extracted, _ = extractor.extract_from_image(
                image_bgr, fallback_text=fallback_text
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        doc_id: Optional[int] = None
        if save:
            doc_id = repo.insert_document(extracted)
            stored = repo.get_document(doc_id)
            if stored is not None:
                return stored

        data = extracted.to_dict()
        data["id"] = doc_id
        return data

    @app.get("/documents")
    def list_documents(
        vendor: Optional[str] = Query(None),
        doc_type: Optional[str] = Query(None),
        min_total: Optional[float] = Query(None, ge=0),
        max_total: Optional[float] = Query(None, ge=0),
        limit: int = Query(50, ge=1, le=200),
    ):
        return repo.list_documents(
            vendor=vendor,
            doc_type=doc_type,
            min_total=min_total,
            max_total=max_total,
            limit=limit,
        )

    @app.get("/documents/{doc_id}", response_model=DocumentOut)
    def get_document(doc_id: int):
        doc = repo.get_document(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return doc

    @app.delete("/documents/{doc_id}")
    def delete_document(doc_id: int) -> dict:
        deleted = repo.delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True, "id": doc_id}

    @app.get("/analytics/summary")
    def analytics_summary() -> dict:
        return repo.get_analytics_summary()

    return app


app = create_app()
