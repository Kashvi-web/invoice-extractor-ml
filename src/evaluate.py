"""Evaluation CLI for PyTorch LineRoleClassifier producing F1 metrics and confusion matrix."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import DEFAULT_BATCH_SIZE, DEFAULT_LINE_MODEL_PATH, DEFAULT_REPORTS_DIR, LINE_ROLE_LABELS
from src.dataset import LineRoleDataset, build_synthetic_line_corpus, load_jsonl_corpus
from src.model import load_line_checkpoint


def save_confusion_matrix(cm: np.ndarray, labels: tuple[str, ...], output_path: Path) -> None:
    """Save a labeled confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ticks = np.arange(len(labels))
    ax.set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Role",
        ylabel="True Role",
        title="Document Line-Role Classification Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_line_classifier(
    model_path: Path = DEFAULT_LINE_MODEL_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    data_file: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    samples_per_class: int = 60,
    seed: int = 99,
) -> dict:
    """Evaluate a saved PyTorch LineRoleClassifier checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, labels = load_line_checkpoint(model_path, device=device)

    samples = (
        load_jsonl_corpus(data_file)
        if data_file is not None
        else build_synthetic_line_corpus(samples_per_class=samples_per_class, seed=seed)
    )
    loader = DataLoader(LineRoleDataset(samples), batch_size=batch_size, shuffle=False)

    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            logits = model(x_batch.to(device))
            preds = logits.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(y_batch.tolist())

    acc = float(accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        target_names=list(labels),
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))

    metrics = {
        "accuracy": acc,
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "classification_report": report,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    save_confusion_matrix(cm, labels, reports_dir / "confusion_matrix.png")
    print(f"Accuracy: {acc:.4f} | Macro F1: {metrics['macro_f1']:.4f}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PyTorch document line classifier")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_LINE_MODEL_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--data-file", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_line_classifier(
        model_path=args.model_path,
        reports_dir=args.reports_dir,
        data_file=args.data_file,
        batch_size=args.batch_size,
    )
