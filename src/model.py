"""PyTorch neural models for document line-role classification and document-type CNN."""

from pathlib import Path
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn

from src.config import DOC_TYPE_LABELS, LINE_ROLE_LABELS, MAX_LINE_LENGTH

CHAR_VOCAB = "".join(
    dict.fromkeys("abcdefghijklmnopqrstuvwxyz0123456789.,:/-$₹%#()@&*+ ")
)
PAD_IDX = 0
UNK_IDX = 1
CHAR_TO_IDX = {ch: idx + 2 for idx, ch in enumerate(CHAR_VOCAB)}
VOCAB_SIZE = max(CHAR_TO_IDX.values()) + 1


def encode_line(text: str, max_len: int = MAX_LINE_LENGTH) -> List[int]:
    """Convert a text line into a fixed-length character ID sequence."""
    normalized = text.strip().lower()[:max_len]
    ids = [CHAR_TO_IDX.get(ch, UNK_IDX) for ch in normalized]
    if len(ids) < max_len:
        ids.extend([PAD_IDX] * (max_len - len(ids)))
    return ids


def encode_batch(lines: Iterable[str], max_len: int = MAX_LINE_LENGTH) -> torch.Tensor:
    """Encode an iterable of text lines into an int64 tensor of shape (B, max_len)."""
    encoded = [encode_line(line, max_len=max_len) for line in lines]
    return torch.tensor(encoded, dtype=torch.long)


class LineRoleClassifier(nn.Module):
    """Character-level 1D CNN + BiGRU classifier for document line roles."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        embed_dim: int = 32,
        conv_channels: int = 64,
        gru_hidden: int = 64,
        num_classes: int = len(LINE_ROLE_LABELS),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.conv = nn.Sequential(
            nn.Conv1d(embed_dim, conv_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            conv_channels,
            gru_hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(gru_hidden * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)  # (B, L, E)
        conv_in = emb.transpose(1, 2)  # (B, E, L)
        conv_out = self.conv(conv_in).transpose(1, 2)  # (B, L, C)
        gru_out, _ = self.gru(conv_out)  # (B, L, 2*H)
        pooled = gru_out.max(dim=1).values
        return self.head(pooled)


class DocumentTypeCNN(nn.Module):
    """Lightweight PyTorch 2D CNN classifying document images (invoice/prescription/receipt)."""

    def __init__(self, num_classes: int = len(DOC_TYPE_LABELS)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def save_line_checkpoint(
    model: LineRoleClassifier,
    checkpoint_path: Path | str,
    labels: Tuple[str, ...] = LINE_ROLE_LABELS,
) -> None:
    """Persist PyTorch model weights and metadata."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": list(labels),
            "vocab_size": VOCAB_SIZE,
        },
        path,
    )


def load_line_checkpoint(
    checkpoint_path: Path | str,
    device: str | torch.device = "cpu",
) -> Tuple[LineRoleClassifier, Tuple[str, ...]]:
    """Restore a LineRoleClassifier from a saved `.pt` checkpoint."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    payload = torch.load(path, map_location=device, weights_only=True)
    labels = tuple(payload.get("labels", LINE_ROLE_LABELS))
    model = LineRoleClassifier(
        vocab_size=payload.get("vocab_size", VOCAB_SIZE),
        num_classes=len(labels),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, labels
