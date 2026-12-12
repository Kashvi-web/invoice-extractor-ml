"""Tests for normalized SQLite schema, cascade deletes, and SQL analytics."""

import sqlite3

from src.database import DocumentRepository
from src.extractor import DocumentExtractor


def test_repository_crud_cascade_and_analytics(tmp_path):
    db_path = tmp_path / "test_docs.db"
    repo = DocumentRepository(db_path)
    extractor = DocumentExtractor()

    inv1 = extractor.extract_from_text(
        "Apollo Pharmacy\nRx No: RX-101\nParacetamol x2 Rs 100.00\nGST: Rs 5.00\nGrand Total: Rs 105.00"
    )
    inv2 = extractor.extract_from_text(
        "CloudScale Tech\nInvoice No: INV-202\nMouse x1 $40.00\nTotal: $40.00"
    )

    id1 = repo.insert_document(inv1)
    id2 = repo.insert_document(inv2)

    fetched = repo.get_document(id1)
    assert fetched is not None
    assert fetched["vendor"] == "Apollo Pharmacy"
    assert len(fetched["line_items"]) == 1

    filtered = repo.list_documents(vendor="apollo", min_total=50.0)
    assert len(filtered) == 1
    assert filtered[0]["id"] == id1

    summary = repo.get_analytics_summary()
    assert summary["document_count"] == 2
    assert summary["total_amount"] == 145.0
    assert summary["total_tax"] == 5.0

    # Verify ON DELETE CASCADE removes child line_items rows
    assert repo.delete_document(id1) is True
    assert repo.get_document(id1) is None

    conn = sqlite3.connect(db_path)
    remaining_items = conn.execute(
        "SELECT COUNT(*) FROM line_items WHERE document_id = ?", (id1,)
    ).fetchone()[0]
    conn.close()
    assert remaining_items == 0
    assert repo.get_document(id2) is not None
