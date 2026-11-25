"""The HTI vocal network (v1–v4), its features and post-processing, and its checkpoints."""
from app.models import weights_path

# Production v4 checkpoint, the only one tracked and shipped in the image.
V4_CHECKPOINT = weights_path("hti_vocal", "humtrans-max-v4-factorized/vocal-v4-final.pt")
