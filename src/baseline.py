"""
baseline.py — the paper's original approach:
  1. Sample frames at fixed intervals (every N seconds)
  2. For each review, pick the frame with highest CLIP cosine similarity
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.config import BASELINE_SAMPLE_EVERY_N_SEC
from src.data_loader import Frame, Review
from src.embedder import cosine_similarity, embed_images_clip, embed_texts_clip


@dataclass
class BaselineResult:
    review_id: str
    selected_frame_id: str
    selected_frame_path: Path
    clip_score: float
    method: str = "baseline_fixed_interval_clip"


def run_baseline(
    reviews: List[Review],
    all_frames: List[Frame],
    sample_every_n_sec: float = BASELINE_SAMPLE_EVERY_N_SEC,
) -> Dict[str, BaselineResult]:
    """
    Baseline method: fixed-interval sampling + CLIP selection.

    Args:
        reviews:           List of Review objects
        all_frames:        All extracted frames for the movie
        sample_every_n_sec: Keep only 1 frame per N seconds

    Returns:
        Dict mapping review_id → BaselineResult
    """
    # Step 1: fixed-interval subsample
    sampled = _fixed_interval_sample(all_frames, sample_every_n_sec)
    print(f"Baseline: {len(all_frames)} total frames → {len(sampled)} after fixed-interval sampling")

    if not sampled:
        raise ValueError("No frames after sampling. Check frame directory and BASELINE_SAMPLE_EVERY_N_SEC.")

    # Step 2: CLIP-embed all sampled frames
    frame_paths = [f.path for f in sampled]
    frame_embeds = embed_images_clip(frame_paths)  # (M, D)

    # Step 3: CLIP-embed all reviews
    review_texts = [r.text for r in reviews]
    review_embeds = embed_texts_clip(review_texts)  # (N, D)

    # Step 4: for each review, find best-matching frame
    sim_matrix = cosine_similarity(review_embeds, frame_embeds)  # (N, M)

    results = {}
    for i, review in enumerate(reviews):
        best_j = int(np.argmax(sim_matrix[i]))
        best_frame = sampled[best_j]
        results[review.review_id] = BaselineResult(
            review_id=review.review_id,
            selected_frame_id=best_frame.frame_id,
            selected_frame_path=best_frame.path,
            clip_score=float(sim_matrix[i, best_j]),
        )

    return results


def _fixed_interval_sample(frames: List[Frame], every_n_sec: float) -> List[Frame]:
    """Keep at most one frame per `every_n_sec` seconds bucket."""
    if not frames:
        return []
    buckets: Dict[int, Frame] = {}
    for frame in frames:
        bucket = int(frame.timestamp_sec // every_n_sec)
        if bucket not in buckets:
            buckets[bucket] = frame
    return [buckets[k] for k in sorted(buckets)]
