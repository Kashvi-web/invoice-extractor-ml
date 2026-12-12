"""Structured field and line-item extraction combining PyTorch line roles and regex parsing."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import List, Optional

import numpy as np
import torch

from src.model import LineRoleClassifier, encode_batch, load_line_checkpoint
from src.preprocessing import PreprocessedDocument, preprocess_document

try:
    import pytesseract  # type: ignore
except ImportError:  # pragma: no cover - optional system OCR binding
    pytesseract = None


@dataclass
class ExtractedLineItem:
    """Single parsed line item from an invoice or prescription."""

    description: str
    quantity: float = 1.0
    unit_price: Optional[float] = None
    line_total: float = 0.0


@dataclass
class ExtractedDocument:
    """Structured representation of an extracted invoice, receipt, or prescription."""

    vendor: str
    document_type: str
    document_number: Optional[str]
    document_date: Optional[str]
    currency: str
    subtotal: Optional[float]
    tax: Optional[float]
    total: float
    confidence: float
    skew_angle_deg: float = 0.0
    raw_text: str = ""
    line_items: List[ExtractedLineItem] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


_AMOUNT_RE = r"(?:₹|Rs\.?|INR|\$|USD)?\s*([0-9][0-9,]*(?:\.\d{1,2})?)"
_DOC_NUM_PATTERNS = [
    re.compile(r"(?:invoice|inv|bill|rx|prescription)\s*(?:no|number|#|:)?\s*[:#-]?\s*([A-Z0-9-]{3,})", re.I),
]
_DATE_PATTERNS = [
    re.compile(r"\b(\d{4}-\d{2}-\d{2})\b"),
    re.compile(r"\b(\d{2}[/-]\d{2}[/-]\d{4})\b"),
]
_LINE_ITEM_PATTERNS = [
    # e.g. "Paracetamol 500mg Strip x2  Rs 90.00" or "USB-C Cable x3 $45.00"
    re.compile(rf"^(?P<desc>[A-Za-z0-9][A-Za-z0-9\s\-()/.,]+?)\s+[xX]\s*(?P<qty>\d+(?:\.\d+)?)\s+{_AMOUNT_RE}$"),
    # e.g. "2 Vitamin D3 @95.00 190.00"
    re.compile(rf"^(?P<qty>\d+(?:\.\d+)?)\s+(?P<desc>[A-Za-z][A-Za-z0-9\s\-()/.,]+?)\s+@\s*{_AMOUNT_RE}\s+{_AMOUNT_RE}$"),
    # e.g. "Amoxicillin 250mg | Qty: 2 | Amount: Rs 240.00"
    re.compile(rf"^(?P<desc>[A-Za-z0-9][A-Za-z0-9\s\-()/.,]+?)\s*\|\s*Qty:\s*(?P<qty>\d+(?:\.\d+)?)\s*\|\s*(?:Amount|Total):\s*{_AMOUNT_RE}$", re.I),
]


def _to_float(raw: str) -> float:
    return float(raw.replace(",", ""))


def _detect_currency(text: str) -> str:
    if "₹" in text or re.search(r"\b(?:Rs\.?|INR)\b", text, re.I):
        return "INR"
    if "$" in text or re.search(r"\bUSD\b", text, re.I):
        return "USD"
    return "INR"


def _detect_document_type(text: str) -> str:
    lower = text.lower()
    if any(tok in lower for tok in ("rx", "prescription", "dr.", "dosage", "tablet", "mg")):
        return "prescription"
    if any(tok in lower for tok in ("invoice", "gstin", "tax invoice", "bill to")):
        return "invoice"
    return "receipt"


def _extract_labeled_amount(line: str, keywords: tuple[str, ...]) -> Optional[float]:
    lower = line.lower()
    if not any(kw in lower for kw in keywords):
        return None
    matches = re.findall(_AMOUNT_RE, line)
    if not matches:
        return None
    return _to_float(matches[-1])


def _parse_line_item(line: str) -> Optional[ExtractedLineItem]:
    cleaned = line.strip()
    if not cleaned:
        return None

    for idx, pattern in enumerate(_LINE_ITEM_PATTERNS):
        match = pattern.match(cleaned)
        if not match:
            continue

        desc = match.group("desc").strip(" -|")
        qty = float(match.group("qty"))
        if idx == 1:
            unit_price = _to_float(match.group(3))
            line_total = _to_float(match.group(4))
        else:
            line_total = _to_float(match.group(3))
            unit_price = round(line_total / qty, 2) if qty > 0 else None

        return ExtractedLineItem(
            description=desc,
            quantity=qty,
            unit_price=unit_price,
            line_total=line_total,
        )
    return None


class DocumentExtractor:
    """Extracts structured fields & line items from document images or OCR text."""

    def __init__(
        self,
        line_model: Optional[LineRoleClassifier] = None,
        line_labels: tuple[str, ...] = (),
    ) -> None:
        self.line_model = line_model
        self.line_labels = line_labels

    @classmethod
    def from_checkpoint(cls, checkpoint_path: Path | str | None) -> "DocumentExtractor":
        if checkpoint_path and Path(checkpoint_path).exists():
            model, labels = load_line_checkpoint(checkpoint_path)
            return cls(line_model=model, line_labels=labels)
        return cls()

    def _classify_lines(self, lines: List[str]) -> List[tuple[str, float]]:
        if not lines or self.line_model is None:
            return [("unknown", 0.75) for _ in lines]

        tensor = encode_batch(lines)
        with torch.no_grad():
            probs = torch.softmax(self.line_model(tensor), dim=1)
            confs, preds = probs.max(dim=1)
        return [
            (self.line_labels[int(idx)], float(conf))
            for idx, conf in zip(preds.tolist(), confs.tolist())
        ]

    def run_ocr(self, preprocessed: PreprocessedDocument) -> str:
        """Extract text from a preprocessed document image using Tesseract if available."""
        if pytesseract is None:
            return ""
        try:
            return pytesseract.image_to_string(preprocessed.binary)
        except Exception:
            return ""

    def extract_from_text(
        self,
        raw_text: str,
        skew_angle_deg: float = 0.0,
    ) -> ExtractedDocument:
        """Parse raw OCR text into normalized structured fields and line items."""
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        if not lines:
            raise ValueError("Cannot extract fields from empty text.")

        role_preds = self._classify_lines(lines)

        vendor = ""
        doc_number: Optional[str] = None
        doc_date: Optional[str] = None
        subtotal: Optional[float] = None
        tax: Optional[float] = None
        total: Optional[float] = None
        line_items: List[ExtractedLineItem] = []

        for idx, (line, (role, _)) in enumerate(zip(lines, role_preds)):
            if not vendor and (
                role == "header_vendor"
                or (idx == 0 and not re.search(r"(?:invoice|date|total|qty)", line, re.I))
            ):
                vendor = line

            if doc_number is None:
                for pat in _DOC_NUM_PATTERNS:
                    m = pat.search(line)
                    if m:
                        doc_number = m.group(1)
                        break

            if doc_date is None:
                for pat in _DATE_PATTERNS:
                    m = pat.search(line)
                    if m:
                        doc_date = m.group(1)
                        break

            sub_val = _extract_labeled_amount(line, ("subtotal", "sub total", "sub-total"))
            if sub_val is not None:
                subtotal = sub_val
                continue

            tax_val = _extract_labeled_amount(line, ("gst", "tax", "vat", "cgst", "sgst"))
            if tax_val is not None:
                tax = (tax or 0.0) + tax_val
                continue

            tot_val = _extract_labeled_amount(line, ("grand total", "total", "net payable", "amount due"))
            if tot_val is not None:
                total = tot_val
                continue

            parsed_item = _parse_line_item(line)
            if parsed_item is not None:
                line_items.append(parsed_item)

        if not vendor:
            vendor = lines[0]

        if total is None:
            if subtotal is not None:
                total = round(subtotal + (tax or 0.0), 2)
            elif line_items:
                total = round(sum(item.line_total for item in line_items) + (tax or 0.0), 2)
            else:
                total = 0.0

        if subtotal is None and line_items:
            subtotal = round(sum(item.line_total for item in line_items), 2)

        model_confs = [conf for _, conf in role_preds]
        avg_conf = round(sum(model_confs) / len(model_confs), 4) if model_confs else 0.0

        return ExtractedDocument(
            vendor=vendor,
            document_type=_detect_document_type(raw_text),
            document_number=doc_number,
            document_date=doc_date,
            currency=_detect_currency(raw_text),
            subtotal=subtotal,
            tax=tax,
            total=round(total, 2),
            confidence=avg_conf,
            skew_angle_deg=round(skew_angle_deg, 2),
            raw_text=raw_text,
            line_items=line_items,
        )

    def extract_from_image(
        self,
        image_bgr: np.ndarray,
        fallback_text: str = "",
    ) -> tuple[ExtractedDocument, PreprocessedDocument]:
        """Preprocess document image via OpenCV and extract structured fields."""
        preprocessed = preprocess_document(image_bgr)
        ocr_text = self.run_ocr(preprocessed).strip() or fallback_text.strip()
        if not ocr_text:
            raise ValueError(
                "OCR produced no text (install Tesseract or provide text input)."
            )
        extracted = self.extract_from_text(
            ocr_text,
            skew_angle_deg=preprocessed.skew_angle_deg,
        )
        return extracted, preprocessed
