"""Configuration constants for document preprocessing, PyTorch models, and SQL storage."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "documents.db"

LINE_ROLE_LABELS = (
    "header_vendor",
    "metadata",
    "line_item",
    "totals",
    "other",
)

DOC_TYPE_LABELS = (
    "invoice",
    "prescription",
    "receipt",
)

MAX_LINE_LENGTH = 96
DOC_IMAGE_SIZE = (64, 64)
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 25
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_LINE_MODEL_PATH = DEFAULT_MODELS_DIR / "line_role_classifier.pt"
