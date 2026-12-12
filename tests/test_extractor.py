"""Tests for structured invoice and prescription field extraction."""

import numpy as np

from src.extractor import DocumentExtractor


def test_extract_from_prescription_text():
    sample = """
    Apollo Pharmacy & Diagnostics
    Rx No: RX-2026-4821 Date: 2026-12-10
    Paracetamol 500mg Strip x2 Rs 90.00
    Vitamin D3 60k IU x1 Rs 195.00
    Subtotal: Rs 285.00
    GST (5%): Rs 14.25
    Grand Total: Rs 299.25
    """
    extractor = DocumentExtractor()
    doc = extractor.extract_from_text(sample)

    assert doc.vendor == "Apollo Pharmacy & Diagnostics"
    assert doc.document_type == "prescription"
    assert doc.document_number == "RX-2026-4821"
    assert doc.document_date == "2026-12-10"
    assert doc.currency == "INR"
    assert doc.subtotal == 285.0
    assert doc.tax == 14.25
    assert doc.total == 299.25
    assert len(doc.line_items) == 2
    assert doc.line_items[0].quantity == 2.0
    assert doc.line_items[0].unit_price == 45.0


def test_extract_from_image_with_fallback_text():
    blank_scan = np.full((180, 320, 3), 255, dtype=np.uint8)
    fallback = "CloudScale Tech Supplies\nInvoice No: INV-901\nUSB-C Hub x1 $49.50\nTotal: $49.50"

    extractor = DocumentExtractor()
    doc, prep = extractor.extract_from_image(blank_scan, fallback_text=fallback)

    assert prep.gray.shape == (180, 320)
    assert doc.document_type == "invoice"
    assert doc.currency == "USD"
    assert doc.total == 49.5
