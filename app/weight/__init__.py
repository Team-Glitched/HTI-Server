"""HTI checkpoints. Only the production v4 checkpoint is tracked and shipped in the image."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V4_CHECKPOINT = ROOT / "humtrans-max-v4-factorized" / "vocal-v4-final.pt"
