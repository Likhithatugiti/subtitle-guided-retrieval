"""
subtitle_retrieval.py — narrative-guided frame selection:
  1. Embed subtitle segments with sentence-transformers
  2. Build a FAISS index over them
  3. For each review, retrieve top-K semantically similar subtitle segments
  4. Map subtitle timestamps → candidate frames
  5. Re-rank candidates with CLIP similarity
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from src.config import TOP_K_FRAMES_PER_SEG, TOP_K_SUBTITLES
from src.data_loader import Frame, Review, SubtitleSegment
from src.embedder import (
    cosine_similarity,
    embed_images_clip,
    embed_texts_clip,
    embed_texts_sentence,
)


@dataclass
class RetrievalResult:
    review_id: str
    selected_frame_id: str
    selected_frame_path: Path
    clip_score: float
    top_subtitle_segments: List[SubtitleSegment]
    candidate_frame_count: int
    retrieval_rank: int = 1          # rank of selected subtitle among top-K
    method: str = "subtitle_guided_clip"


class SubtitleIndex:
    """FAISS index over subtitle segment embeddings for fast semantic search."""

    def __init__(self, segments: List[SubtitleSegment]):
        self.segments = segments
        self._embeddings: Optional[np.ndarray] = None
        self._index: Optional[faiss.IndexFlatIP] = None

    def build(self):
        """Embed all segments and build FAISS flat inner-product index."""
        print(f"Building subtitle index over {len(self.segments)} segments...")
        texts = [s.text for s in self.segments]
        self._embeddings = embed_texts_sentence(texts)  # already L2-normalised
        D = self._embeddings.shape[1]
        self._index = faiss.IndexFlatIP(D)
        self._index.add(self._embeddings)
        print("Subtitle index ready.")
        return self

    def search(self, query_text: str, k: int = TOP_K_SUBTITLES) -> List[Tuple[SubtitleSegment, float]]:
        """Return top-k subtitle segments most similar to query_text."""
        if self._index is None:
            raise RuntimeError("Call .build() first.")
        q_embed = embed_texts_sentence([query_text])  # (1, D)
        scores, idxs = self._index.search(q_embed, k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx >= 0:
                results.append((self.segments[idx], float(score)))
        return results


def _get_frames_near_timestamp(
    frames: List[Frame],
    timestamp_sec: float,
    n: int = TOP_K_FRAMES_PER_SEG,
    sorted_timestamps: Optional[List[float]] = None,
) -> List[Frame]:
    """
    Return the n frames whose timestamps are closest to `timestamp_sec`.
    Uses binary search if sorted_timestamps is provided (fast).
    """
    if not frames:
        return []
    if sorted_timestamps is None:
        sorted_timestamps = sorted(f.timestamp_sec for f in frames)

    # binary search for insertion point
    pos = bisect.bisect_left(sorted_timestamps, timestamp_sec)
    # gather candidates around pos
    lo = max(0, pos - n)
    hi = min(len(frames), pos + n + 1)
    candidates_ts = set(sorted_timestamps[lo:hi])

    nearby = [f for f in frames if f.timestamp_sec in candidates_ts]
    # sort by proximity to target timestamp
    nearby.sort(key=lambda f: abs(f.timestamp_sec - timestamp_sec))
    return nearby[:n]


def run_subtitle_guided_retrieval(
    reviews: List[Review],
    subtitle_index: SubtitleIndex,
    all_frames: List[Frame],
    top_k_subtitles: int = TOP_K_SUBTITLES,
    top_k_frames_per_seg: int = TOP_K_FRAMES_PER_SEG,
) -> Dict[str, RetrievalResult]:
    """
    Core retrieval: for each review, find candidate frames via subtitle similarity,
    then re-rank with CLIP.

    Returns:
        Dict mapping review_id → RetrievalResult
    """
    if not all_frames:
        raise ValueError("No frames provided.")

    # Pre-sort frame timestamps for fast nearest-frame lookup
    frames_sorted_by_ts = sorted(all_frames, key=lambda f: f.timestamp_sec)
    sorted_timestamps = [f.timestamp_sec for f in frames_sorted_by_ts]
    frames_by_ts_map = {f.timestamp_sec: f for f in frames_sorted_by_ts}

    # Pre-embed all reviews with CLIP (batched)
    print("CLIP-embedding reviews...")
    review_texts = [r.text for r in reviews]
    review_clip_embeds = embed_texts_clip(review_texts)  # (N, D)

    results: Dict[str, RetrievalResult] = {}

    for i, review in enumerate(reviews):
        # Step 1: retrieve top-K subtitle segments
        top_segs = subtitle_index.search(review.text, k=top_k_subtitles)

        # Step 2: collect candidate frames near each subtitle segment's timestamp
        candidate_frames: List[Frame] = []
        seen_ids = set()
        for rank, (seg, _) in enumerate(top_segs):
            nearby = _get_frames_near_timestamp(
                frames_sorted_by_ts, seg.mid_sec, top_k_frames_per_seg, sorted_timestamps
            )
            for f in nearby:
                if f.frame_id not in seen_ids:
                    candidate_frames.append(f)
                    seen_ids.add(f.frame_id)

        if not candidate_frames:
            # fallback: just use all frames (shouldn't happen in practice)
            candidate_frames = all_frames[:50]

        # Step 3: CLIP re-rank candidates
        cand_paths = [f.path for f in candidate_frames]
        cand_embeds = embed_images_clip(cand_paths)  # (C, D)
        review_embed = review_clip_embeds[i : i + 1]  # (1, D)
        sim_scores = cosine_similarity(review_embed, cand_embeds)[0]  # (C,)

        best_c = int(np.argmax(sim_scores))
        best_frame = candidate_frames[best_c]

        # Retrieval rank = which subtitle's timestamp produced the best frame
        retrieval_rank = _find_retrieval_rank(best_frame, top_segs, frames_sorted_by_ts, sorted_timestamps, top_k_frames_per_seg)

        results[review.review_id] = RetrievalResult(
            review_id=review.review_id,
            selected_frame_id=best_frame.frame_id,
            selected_frame_path=best_frame.path,
            clip_score=float(sim_scores[best_c]),
            top_subtitle_segments=[seg for seg, _ in top_segs],
            candidate_frame_count=len(candidate_frames),
            retrieval_rank=retrieval_rank,
        )

    return results


def _find_retrieval_rank(
    selected_frame: Frame,
    top_segs: List[Tuple[SubtitleSegment, float]],
    frames_sorted: List[Frame],
    sorted_timestamps: List[float],
    top_k_frames_per_seg: int,
) -> int:
    """Find which subtitle rank (1-indexed) first 'contributed' the selected frame."""
    for rank, (seg, _) in enumerate(top_segs, start=1):
        nearby = _get_frames_near_timestamp(
            frames_sorted, seg.mid_sec, top_k_frames_per_seg, sorted_timestamps
        )
        if any(f.frame_id == selected_frame.frame_id for f in nearby):
            return rank
    return len(top_segs)  # fallback
