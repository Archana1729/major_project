import numpy as np
from src.logger import get_logger

logger = get_logger("FastEmbed")

def extract_deproberta_embedding(summary_path, out_path):
    """
    Lightweight embedding: convert summary into a simple numeric vector.
    Fast, no external models needed.
    """

    with open(summary_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Convert characters to numeric representation
    values = np.array([ord(c) % 50 for c in text[:500]])  # simple vector
    emb = np.pad(values, (0, 512 - len(values)), 'constant')[:512]

    np.save(out_path, emb)
    logger.info(f"Saved FAST embedding → {out_path}")

    return emb
