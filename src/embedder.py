"""
embedder.py — sentence-transformer embeddings for text, CLIP embeddings for text+image.
Lazy-loads models on first use.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.config import CLIP_MODEL, CLIP_PRETRAIN, SENTENCE_MODEL

# ── Lazy singletons ────────────────────────────────────────────────────────
_sentence_model = None
_clip_model = None
_clip_preprocess = None
_clip_tokenizer = None
_device = None


def _get_device() -> str:
    global _device
    if _device is None:
        _device = "cuda" if torch.cuda.is_available() else "cpu"
    return _device


def _get_sentence_model():
    global _sentence_model
    if _sentence_model is None:
        from sentence_transformers import SentenceTransformer
        print(f"Loading sentence-transformer: {SENTENCE_MODEL}")
        _sentence_model = SentenceTransformer(SENTENCE_MODEL)
    return _sentence_model


def _get_clip():
    global _clip_model, _clip_preprocess, _clip_tokenizer
    if _clip_model is None:
        import open_clip
        print(f"Loading CLIP: {CLIP_MODEL} ({CLIP_PRETRAIN})")
        _clip_model, _, _clip_preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=CLIP_PRETRAIN, device=_get_device()
        )
        _clip_tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
        _clip_model.eval()
    return _clip_model, _clip_preprocess, _clip_tokenizer


# ── Public API ─────────────────────────────────────────────────────────────

def embed_texts_sentence(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """
    Encode a list of strings using sentence-transformers.
    Returns float32 array of shape (N, D).
    """
    model = _get_sentence_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 100,
        normalize_embeddings=True,
    )
    return embeddings.astype(np.float32)


def embed_texts_clip(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """
    Encode text via CLIP text encoder.
    Returns float32 array of shape (N, D), L2-normalised.
    """
    model, _, tokenizer = _get_clip()
    device = _get_device()
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        tokens = tokenizer(batch).to(device)
        with torch.no_grad():
            feats = model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        all_embeddings.append(feats.cpu().numpy())

    return np.vstack(all_embeddings).astype(np.float32)


def embed_images_clip(image_paths: List[Path], batch_size: int = 32) -> np.ndarray:
    """
    Encode images via CLIP image encoder.
    Returns float32 array of shape (N, D), L2-normalised.
    """
    model, preprocess, _ = _get_clip()
    device = _get_device()
    all_embeddings = []

    for i in tqdm(range(0, len(image_paths), batch_size), desc="CLIP image embeddings"):
        batch_paths = image_paths[i : i + batch_size]
        images = []
        for p in batch_paths:
            try:
                img = preprocess(Image.open(p).convert("RGB"))
                images.append(img)
            except Exception as e:
                print(f"Warning: failed to load {p}: {e}")
                images.append(torch.zeros(3, 224, 224))

        imgs_tensor = torch.stack(images).to(device)
        with torch.no_grad():
            feats = model.encode_image(imgs_tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        all_embeddings.append(feats.cpu().numpy())

    return np.vstack(all_embeddings).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarity.
    a: (N, D), b: (M, D) → returns (N, M)
    Assumes both are already L2-normalised.
    """
    return a @ b.T
