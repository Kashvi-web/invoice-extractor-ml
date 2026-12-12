"""Tests for PyTorch models, training, checkpointing, and evaluation metrics."""

import torch

from src.config import DOC_TYPE_LABELS, LINE_ROLE_LABELS
from src.evaluate import evaluate_line_classifier
from src.model import (
    DocumentTypeCNN,
    LineRoleClassifier,
    encode_batch,
    load_line_checkpoint,
)
from src.train import train_line_classifier


def test_line_role_classifier_forward_shape():
    model = LineRoleClassifier()
    batch = encode_batch(["Apollo Pharmacy", "Total: Rs 299.00"])
    logits = model(batch)
    assert logits.shape == (2, len(LINE_ROLE_LABELS))


def test_document_type_cnn_forward_shape():
    model = DocumentTypeCNN()
    images = torch.randn(3, 1, 64, 64)
    logits = model(images)
    assert logits.shape == (3, len(DOC_TYPE_LABELS))


def test_train_checkpoint_and_evaluate_smoke(tmp_path):
    model_path = tmp_path / "models" / "line_role.pt"
    reports_dir = tmp_path / "reports"

    history = train_line_classifier(
        output_model=model_path,
        reports_dir=reports_dir,
        epochs=2,
        batch_size=16,
        samples_per_class=20,
    )
    assert len(history["train_loss"]) == 2
    assert model_path.exists()
    assert (reports_dir / "training_curves.png").exists()

    reloaded, labels = load_line_checkpoint(model_path)
    assert labels == LINE_ROLE_LABELS
    assert isinstance(reloaded, LineRoleClassifier)

    metrics = evaluate_line_classifier(
        model_path=model_path,
        reports_dir=reports_dir,
        samples_per_class=10,
    )
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert (reports_dir / "confusion_matrix.png").exists()
