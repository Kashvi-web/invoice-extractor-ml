# Structured Invoice & Prescription Extractor (`PyTorch` + `OpenCV` + `SQL` + `FastAPI`)

An end-to-end document intelligence pipeline that preprocesses noisy/skewed invoice and prescription images with **OpenCV**, classifies document lines with a **PyTorch** neural network (`Conv1d + BiGRU`), parses structured fields and line items, persists normalized relational records in **SQLite (SQL)**, and exposes **FastAPI** REST endpoints plus a **Streamlit** dashboard.

---

## Architecture & Key Capabilities

- **OpenCV Image Preprocessing (`src/preprocessing.py`):** Converts images to grayscale, denoises with Gaussian blur, estimates skew angle via `cv2.minAreaRect` to deskew rotated scans, applies adaptive thresholding, and segments horizontal text-line regions.
- **PyTorch Deep Learning Models (`src/model.py`, `src/train.py`, `src/evaluate.py`):**
  - `LineRoleClassifier`: Character-level `Embedding → Conv1d → BatchNorm1d → Bidirectional GRU → MaxPool` classifying lines into `header_vendor`, `metadata`, `line_item`, `totals`, and `other`.
  - `DocumentTypeCNN`: 2D CNN (`Conv2d + BatchNorm2d + AdaptiveAvgPool2d`) for classifying document types (`invoice`, `prescription`, `receipt`).
  - Training & evaluation CLIs with `AdamW`, learning curves, `classification_report` (precision, recall, macro-F1), and confusion matrix PNG export.
- **Hybrid Structured Extractor (`src/extractor.py`):** Extracts `vendor`, `document_type`, `document_number`, `document_date`, `currency`, `subtotal`, `tax`, `total`, and multi-row `line_items` (supports optional `pytesseract` OCR when Tesseract is installed, or direct OCR text input).
- **Normalized Relational SQL Layer (`src/database.py`):** Stores `documents` and `line_items` with `FOREIGN KEY ... ON DELETE CASCADE`, secondary indexes, parameterized filtering (`vendor`, `doc_type`, `min_total`, `max_total`), and aggregate SQL analytics (`COUNT`, `SUM`, `AVG`, `GROUP BY`).
- **FastAPI REST Service & Streamlit UI (`src/api.py`, `app.py`):** Ready-to-run REST API with Pydantic v2 validation and an interactive web dashboard.

---

## Project Structure

```text
invoice-extractor-ml/
├── app.py                     # Streamlit UI for extraction & SQL analytics
├── pyproject.toml             # Pytest configuration
├── requirements.txt           # Python dependencies
├── src/
│   ├── config.py              # Labels, sequence lengths, DB & model paths
│   ├── preprocessing.py       # OpenCV grayscale, deskewing & line segmentation
│   ├── model.py               # PyTorch LineRoleClassifier & DocumentTypeCNN
│   ├── dataset.py             # PyTorch Dataset + JSONL / synthetic corpus loader
│   ├── train.py               # PyTorch training CLI + learning curve plots
│   ├── evaluate.py            # Evaluation CLI (F1 scores + confusion matrix)
│   ├── extractor.py           # Structured field & line-item extraction pipeline
│   ├── database.py            # Normalized SQLite SQL repository & aggregations
│   └── api.py                 # FastAPI REST endpoints
└── tests/
    ├── test_preprocessing.py  # OpenCV deskewing & line segmentation tests
    ├── test_model.py          # PyTorch forward, training, checkpoint & eval tests
    ├── test_extractor.py      # Field & line-item extraction tests
    ├── test_database.py       # Relational SQL CRUD, cascade & aggregation tests
    └── test_api.py            # FastAPI TestClient end-to-end tests
```

---

## Quick Start

### 1. Create a virtual environment & install dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Train & evaluate the PyTorch line-role classifier

```bash
python -m src.train --epochs 20 --output-model models/line_role_classifier.pt
python -m src.evaluate --model-path models/line_role_classifier.pt
```

### 3. Run the FastAPI service or Streamlit UI

```bash
# REST API (Swagger docs at http://127.0.0.1:8000/docs)
uvicorn src.api:app --reload

# Interactive Streamlit web dashboard
streamlit run app.py
```

### 4. Run tests

```bash
pytest
```

---

## Resume Bullet Points (Ready to Use)

> **Structured Invoice & Prescription Extractor** | *Python, PyTorch, OpenCV, SQLite (SQL), FastAPI, Streamlit* ([GitHub](https://github.com/Kashvi-web/invoice-extractor-ml))
> - Built an OpenCV + PyTorch document extraction pipeline that deskews noisy scans, classifies line roles via a character-level `Conv1d + BiGRU` network, and parses vendor, tax, total, and line-item fields into structured JSON.
> - Designed a normalized SQL schema (`documents` and `line_items` with `ON DELETE CASCADE` foreign keys and indexed queries) powering FastAPI REST endpoints and SQL spending analytics.
> - Implemented end-to-end PyTorch training/evaluation scripts (precision, recall, macro-F1, confusion matrix) and verified preprocessing, extraction, SQL persistence, and API endpoints with `pytest`.
