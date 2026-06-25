"""
tests/test_pipeline.py — unit tests for core components.
Run: pytest tests/
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import Review, SubtitleSegment, _parse_timestamp_from_filename
from src.baseline import _fixed_interval_sample
from src.subtitle_retrieval import _get_frames_near_timestamp
from src.weak_labeler import compute_rank_score, clip_only_label, WeakLabel


# ── data_loader ─────────────────────────────────────────────────────────────

def test_review_helpfulness_score():
    r = Review("1", "great film", helpful_votes=12, total_votes=15)
    assert abs(r.helpfulness_score - 0.8) < 1e-6

def test_review_is_helpful_threshold():
    r_helpful = Review("1", "text", helpful_votes=8, total_votes=10)  # 0.8 > 0.54
    r_not = Review("2", "text", helpful_votes=3, total_votes=10)       # 0.3 < 0.54
    assert r_helpful.is_helpful
    assert not r_not.is_helpful

def test_review_zero_votes():
    r = Review("1", "text", helpful_votes=0, total_votes=0)
    assert r.helpfulness_score == 0.0
    assert not r.is_helpful

def test_parse_timestamp_frame_number():
    # frame_000042.jpg → index 42, fallback 42 * 2.0 = 84.0
    ts = _parse_timestamp_from_filename("frame_000042.jpg", 0)
    assert ts == 42.0

def test_parse_timestamp_fallback():
    ts = _parse_timestamp_from_filename("img.jpg", 5)
    assert ts == 10.0  # 5 * 2.0


# ── baseline ────────────────────────────────────────────────────────────────

def _make_frames(timestamps):
    from src.data_loader import Frame
    return [Frame(f"f{i}", Path(f"frame_{i:06d}.jpg"), ts, "test") for i, ts in enumerate(timestamps)]

def test_fixed_interval_sample_basic():
    frames = _make_frames([0, 1, 2, 5, 6, 10, 11, 15])
    sampled = _fixed_interval_sample(frames, every_n_sec=2.0)
    # buckets: 0 → [0,1], 1 → [2], 2 → [5], 3 → [6], 5 → [10,11], 7 → [15]
    assert len(sampled) == 6

def test_fixed_interval_sample_empty():
    assert _fixed_interval_sample([], 2.0) == []


# ── subtitle_retrieval ──────────────────────────────────────────────────────

def test_get_frames_near_timestamp():
    frames = _make_frames([0, 5, 10, 15, 20, 25, 30])
    sorted_ts = [f.timestamp_sec for f in sorted(frames, key=lambda f: f.timestamp_sec)]
    nearby = _get_frames_near_timestamp(frames, 12.0, n=3, sorted_timestamps=sorted_ts)
    timestamps = [f.timestamp_sec for f in nearby]
    assert 10 in timestamps  # closest frame to 12.0

def test_get_frames_near_timestamp_empty():
    result = _get_frames_near_timestamp([], 10.0)
    assert result == []


# ── weak_labeler ─────────────────────────────────────────────────────────────

def test_rank_score():
    assert compute_rank_score(1) == 1.0
    assert compute_rank_score(5) == 0.2

def test_clip_only_label():
    assert clip_only_label(0.3)   # above default threshold 0.25
    assert not clip_only_label(0.1)

def test_weak_label_combined_score_range():
    # NER overlap and rank score are both in [0,1]; result should be in [0,1]
    from src.weak_labeler import generate_weak_labels
    segs = [SubtitleSegment("s0", "The hero fights the villain.", 10.0, 15.0)]
    wl = generate_weak_labels(
        review_id="r1",
        frame_id="f1",
        review_text="The hero is incredible.",
        clip_score=0.5,
        subtitle_segments=segs,
        retrieval_rank=1,
    )
    assert 0.0 <= wl.combined_score <= 1.0
    assert isinstance(wl.is_aligned, bool)
