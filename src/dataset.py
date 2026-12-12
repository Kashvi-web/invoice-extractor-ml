"""PyTorch Dataset and labeled line-role corpus loader/generator."""

import json
import random
from pathlib import Path
from typing import List, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from src.config import LINE_ROLE_LABELS
from src.model import encode_line

LABEL_TO_IDX = {label: idx for idx, label in enumerate(LINE_ROLE_LABELS)}


class LineRoleDataset(Dataset):
    """PyTorch Dataset mapping OCR text lines to integer role labels."""

    def __init__(self, samples: Sequence[Tuple[str, int]]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        text, label_idx = self.samples[idx]
        x = torch.tensor(encode_line(text), dtype=torch.long)
        y = torch.tensor(label_idx, dtype=torch.long)
        return x, y


def load_jsonl_corpus(path: Path | str) -> List[Tuple[str, int]]:
    """Load labeled lines from a JSONL file (`{"text": ..., "label": ...}`)."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    samples: List[Tuple[str, int]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        label = record["label"]
        if label not in LABEL_TO_IDX:
            raise ValueError(f"Unknown label '{label}' in {file_path}")
        samples.append((str(record["text"]), LABEL_TO_IDX[label]))
    return samples


def build_synthetic_line_corpus(
    samples_per_class: int = 80,
    seed: int = 42,
) -> List[Tuple[str, int]]:
    """Generate a diverse labeled corpus of invoice & prescription text lines."""
    rng = random.Random(seed)

    vendors = [
        "Apollo Pharmacy & Diagnostics",
        "MedPlus Health Services",
        "FreshMart Superstore Pvt Ltd",
        "CloudScale Tech Supplies",
        "GreenLeaf Organic Grocers",
        "CityCare Medical Center",
    ]
    items = [
        ("Paracetamol 500mg Strip", 2, 45.0),
        ("Amoxicillin 250mg Capsule", 1, 120.0),
        ("Vitamin D3 60k IU", 3, 95.0),
        ("USB-C Docking Station", 1, 2499.0),
        ("Ergonomic Wireless Mouse", 2, 799.0),
        ("Organic Almond Milk 1L", 4, 210.0),
        ("A4 Printer Paper Ream", 3, 320.0),
        ("Blood Glucose Test Strips", 1, 650.0),
    ]
    other_lines = [
        "Thank you for your business!",
        "Goods once sold will not be taken back",
        "Subject to local jurisdiction only",
        "Take 1 tablet twice daily after meals",
        "Keep out of reach of children",
        "Customer Care: support@example.com",
    ]

    dataset: List[Tuple[str, int]] = []
    for _ in range(samples_per_class):
        vendor = rng.choice(vendors)
        dataset.append((vendor, LABEL_TO_IDX["header_vendor"]))

        inv_no = rng.randint(1000, 99999)
        day = rng.randint(1, 28)
        month = rng.randint(1, 12)
        meta = rng.choice([
            f"Invoice No: INV-2026-{inv_no}",
            f"Rx No: RX-{inv_no} Date: {day:02d}/{month:02d}/2026",
            f"Bill Date: 2026-{month:02d}-{day:02d}",
            f"GSTIN: 07AABCU9603R1ZM | Order #{inv_no}",
        ])
        dataset.append((meta, LABEL_TO_IDX["metadata"]))

        name, qty, price = rng.choice(items)
        qty_var = max(1, qty + rng.randint(-1, 2))
        line_total = qty_var * price
        line_text = rng.choice([
            f"{name} x{qty_var}  Rs {line_total:.2f}",
            f"{qty_var} {name}  @{price:.2f}  {line_total:.2f}",
            f"{name} | Qty: {qty_var} | Amount: ${line_total:.2f}",
        ])
        dataset.append((line_text, LABEL_TO_IDX["line_item"]))

        val = round(rng.uniform(120.0, 9500.0), 2)
        tot_text = rng.choice([
            f"Subtotal: Rs {val:.2f}",
            f"GST (18%): Rs {val * 0.18:.2f}",
            f"Grand Total: Rs {val * 1.18:.2f}",
            f"Net Payable Amount: ${val:.2f}",
        ])
        dataset.append((tot_text, LABEL_TO_IDX["totals"]))

        dataset.append((rng.choice(other_lines), LABEL_TO_IDX["other"]))

    rng.shuffle(dataset)
    return dataset
