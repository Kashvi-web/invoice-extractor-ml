"""Normalized SQLite SQL persistence layer for extracted documents and line items."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator, List, Optional

from src.config import DEFAULT_DB_PATH
from src.extractor import ExtractedDocument

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    vendor TEXT NOT NULL,
    document_type TEXT NOT NULL,
    document_number TEXT,
    document_date TEXT,
    currency TEXT NOT NULL DEFAULT 'INR',
    subtotal REAL,
    tax REAL,
    total REAL NOT NULL,
    confidence REAL NOT NULL,
    skew_angle_deg REAL NOT NULL DEFAULT 0.0,
    raw_text TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS line_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    description TEXT NOT NULL,
    quantity REAL NOT NULL DEFAULT 1.0,
    unit_price REAL,
    line_total REAL NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_documents_vendor ON documents(vendor);
CREATE INDEX IF NOT EXISTS idx_documents_type ON documents(document_type);
CREATE INDEX IF NOT EXISTS idx_documents_total ON documents(total);
CREATE INDEX IF NOT EXISTS idx_line_items_doc_id ON line_items(document_id);
"""


class DocumentRepository:
    """Manages normalized SQL storage and analytical queries for extracted documents."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def insert_document(self, doc: ExtractedDocument) -> int:
        """Insert a document and its child line items inside a single SQL transaction."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO documents (
                    vendor, document_type, document_number, document_date,
                    currency, subtotal, tax, total, confidence, skew_angle_deg, raw_text
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.vendor,
                    doc.document_type,
                    doc.document_number,
                    doc.document_date,
                    doc.currency,
                    doc.subtotal,
                    doc.tax,
                    doc.total,
                    doc.confidence,
                    doc.skew_angle_deg,
                    doc.raw_text,
                ),
            )
            doc_id = int(cursor.lastrowid)

            if doc.line_items:
                conn.executemany(
                    """
                    INSERT INTO line_items (
                        document_id, description, quantity, unit_price, line_total
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            doc_id,
                            item.description,
                            item.quantity,
                            item.unit_price,
                            item.line_total,
                        )
                        for item in doc.line_items
                    ],
                )
            return doc_id

    def get_document(self, doc_id: int) -> Optional[dict]:
        """Fetch a single document and its relational line items by primary key."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (doc_id,)
            ).fetchone()
            if row is None:
                return None

            items = conn.execute(
                "SELECT id, description, quantity, unit_price, line_total FROM line_items WHERE document_id = ? ORDER BY id",
                (doc_id,),
            ).fetchall()

            result = dict(row)
            result["line_items"] = [dict(item) for item in items]
            return result

    def list_documents(
        self,
        vendor: Optional[str] = None,
        doc_type: Optional[str] = None,
        min_total: Optional[float] = None,
        max_total: Optional[float] = None,
        limit: int = 50,
    ) -> List[dict]:
        """Query documents using parameterized SQL filters."""
        clauses: List[str] = []
        params: List[object] = []

        if vendor:
            clauses.append("LOWER(vendor) LIKE ?")
            params.append(f"%{vendor.strip().lower()}%")
        if doc_type:
            clauses.append("document_type = ?")
            params.append(doc_type.strip().lower())
        if min_total is not None:
            clauses.append("total >= ?")
            params.append(min_total)
        if max_total is not None:
            clauses.append("total <= ?")
            params.append(max_total)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT d.*, COUNT(li.id) AS item_count
            FROM documents d
            LEFT JOIN line_items li ON li.document_id = d.id
            {where_sql}
            GROUP BY d.id
            ORDER BY d.id DESC
            LIMIT ?
        """
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, doc_id: int) -> bool:
        """Delete a document (cascading to line_items); returns True if deleted."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return cursor.rowcount > 0

    def get_analytics_summary(self) -> dict:
        """Compute aggregate spending and document metrics using SQL aggregations."""
        with self._connect() as conn:
            totals_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS document_count,
                    COALESCE(SUM(total), 0.0) AS total_amount,
                    COALESCE(AVG(total), 0.0) AS avg_amount,
                    COALESCE(SUM(tax), 0.0) AS total_tax
                FROM documents
                """
            ).fetchone()

            by_type_rows = conn.execute(
                """
                SELECT document_type, COUNT(*) AS count, COALESCE(SUM(total), 0.0) AS spend
                FROM documents
                GROUP BY document_type
                ORDER BY spend DESC
                """
            ).fetchall()

            top_vendors_rows = conn.execute(
                """
                SELECT vendor, COUNT(*) AS count, COALESCE(SUM(total), 0.0) AS total_spend
                FROM documents
                GROUP BY vendor
                ORDER BY total_spend DESC
                LIMIT 5
                """
            ).fetchall()

            return {
                "document_count": int(totals_row["document_count"]),
                "total_amount": round(float(totals_row["total_amount"]), 2),
                "avg_amount": round(float(totals_row["avg_amount"]), 2),
                "total_tax": round(float(totals_row["total_tax"]), 2),
                "by_type": [dict(r) for r in by_type_rows],
                "top_vendors": [dict(r) for r in top_vendors_rows],
            }
