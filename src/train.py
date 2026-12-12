"""PyTorch training CLI for the document LineRoleClassifier."""

import argparse
import json
from pathlib import Path

import matplotlib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LINE_MODEL_PATH,
    DEFAULT_REPORTS_DIR,
)
from src.dataset import (
    LineRoleDataset,
    build_synthetic_line_corpus,
    load_jsonl_corpus,
)
from src.model import LineRoleClassifier, save_line_checkpoint


def save_training_curves(history: dict, output_path: Path) -> None:
    """Save training and validation accuracy/loss plots."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history["train_acc"], label="Train")
    axes[0].plot(history["val_acc"], label="Validation")
    axes[0].set_title("Line Classifier Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history["train_loss"], label="Train")
    axes[1].plot(history["val_loss"], label="Validation")
    axes[1].set_title("Line Classifier Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_line_classifier(
    output_model: Path = DEFAULT_LINE_MODEL_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    data_file: Path | None = None,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    samples_per_class: int = 120,
    seed: int = 42,
) -> dict:
    """Train LineRoleClassifier with AdamW and save best validation checkpoint."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = (
        load_jsonl_corpus(data_file)
        if data_file is not None
        else build_synthetic_line_corpus(samples_per_class=samples_per_class, seed=seed)
    )

    full_ds = LineRoleDataset(samples)
    val_size = max(1, int(0.2 * len(full_ds)))
    train_size = len(full_ds) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_ds, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = LineRoleClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * x_batch.size(0)
            train_correct += (logits.argmax(dim=1) == y_batch).sum().item()

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                logits = model(x_batch)
                loss = criterion(logits, y_batch)
                val_loss_sum += loss.item() * x_batch.size(0)
                val_correct += (logits.argmax(dim=1) == y_batch).sum().item()

        train_loss = train_loss_sum / train_size
        train_acc = train_correct / train_size
        val_loss = val_loss_sum / val_size
        val_acc = val_correct / val_size

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            save_line_checkpoint(model, output_model)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    save_training_curves(history, reports_dir / "training_curves.png")
    return history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch document line-role classifier")
    parser.add_argument("--data-file", type=Path, default=None)
    parser.add_argument("--output-model", type=Path, default=DEFAULT_LINE_MODEL_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--samples-per-class", type=int, default=120)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_line_classifier(
        output_model=args.output_model,
        reports_dir=args.reports_dir,
        data_file=args.data_file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        samples_per_class=args.samples_per_class,
    )
