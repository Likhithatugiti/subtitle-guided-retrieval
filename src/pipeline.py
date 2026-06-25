"""
pipeline.py — end-to-end: load data, run baseline + our method, save results.

Usage:
  python src/pipeline.py \
    --movie interstellar \
    --reviews data/raw_reviews/reviews.csv \
    --srt data/subtitles/interstellar.srt \
    --frames_dir data/frames/interstellar/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.baseline import run_baseline
from src.config import PROCESSED_DIR, TOP_K_SUBTITLES
from src.data_loader import load_frames, load_reviews, load_subtitles
from src.subtitle_retrieval import SubtitleIndex, run_subtitle_guided_retrieval
from src.weak_labeler import clip_only_label, generate_weak_labels


def run(
    reviews_csv: Path,
    srt_path: Path,
    frames_dir: Path,
    movie: str,
    output_path: Path | None = None,
    max_reviews: int | None = None,
) -> dict:
    """
    Full pipeline run.

    Returns:
        Dict of results keyed by review_id.
    """
    print(f"\n{'='*50}")
    print(f"Pipeline: {movie}")
    print(f"{'='*50}\n")

    # ── Load data ──────────────────────────────────────────────────────────
    print("Loading reviews...")
    reviews = load_reviews(reviews_csv, movie_filter=movie)
    if not reviews:
        # try without filter
        reviews = load_reviews(reviews_csv)
    if max_reviews:
        reviews = reviews[:max_reviews]
    print(f"  {len(reviews)} reviews loaded")

    print("Loading subtitles...")
    segments = load_subtitles(srt_path)
    print(f"  {len(segments)} subtitle segments")

    print("Loading frames...")
    frames = load_frames(frames_dir, movie=movie)
    print(f"  {len(frames)} frames")

    if not frames:
        raise RuntimeError(f"No frames found in {frames_dir}. Run frame extraction first.")

    # ── Baseline ───────────────────────────────────────────────────────────
    print("\n--- Running baseline (fixed-interval + CLIP) ---")
    baseline_results = run_baseline(reviews, frames)

    # ── Subtitle-guided ────────────────────────────────────────────────────
    print("\n--- Building subtitle index ---")
    sub_index = SubtitleIndex(segments).build()

    print("\n--- Running subtitle-guided retrieval ---")
    our_results = run_subtitle_guided_retrieval(reviews, sub_index, frames)

    # ── Weak labeling ──────────────────────────────────────────────────────
    print("\n--- Generating weak-supervision labels ---")
    combined_results = {}
    for review in reviews:
        rid = review.review_id
        br = baseline_results[rid]
        or_ = our_results[rid]

        wl = generate_weak_labels(
            review_id=rid,
            frame_id=or_.selected_frame_id,
            review_text=review.text,
            clip_score=or_.clip_score,
            subtitle_segments=or_.top_subtitle_segments,
            retrieval_rank=or_.retrieval_rank,
        )

        combined_results[rid] = {
            "review_text": review.text[:300],
            "helpfulness_score": review.helpfulness_score,
            "is_helpful": review.is_helpful,
            "baseline": {
                "selected_frame_id": br.selected_frame_id,
                "selected_frame_path": str(br.selected_frame_path),
                "clip_score": br.clip_score,
            },
            "ours": {
                "selected_frame_id": or_.selected_frame_id,
                "selected_frame_path": str(or_.selected_frame_path),
                "clip_score": or_.clip_score,
                "candidate_frame_count": or_.candidate_frame_count,
                "retrieval_rank": or_.retrieval_rank,
                "top_subtitles": [
                    {"text": s.text, "start_sec": s.start_sec}
                    for s in or_.top_subtitle_segments[:3]
                ],
                "weak_label_is_aligned": wl.is_aligned,
                "weak_label_score": round(wl.combined_score, 4),
                "clip_only_label_is_aligned": clip_only_label(or_.clip_score),
                "ner_overlap": round(wl.ner_overlap, 4),
            },
        }

    # ── Save ───────────────────────────────────────────────────────────────
    if output_path is None:
        output_path = PROCESSED_DIR / f"results_{movie}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(combined_results, f, indent=2)
    print(f"\nResults saved → {output_path}")

    return combined_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--srt", type=Path, required=True)
    parser.add_argument("--frames_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max_reviews", type=int, default=None)
    args = parser.parse_args()

    run(
        reviews_csv=args.reviews,
        srt_path=args.srt,
        frames_dir=args.frames_dir,
        movie=args.movie,
        output_path=args.output,
        max_reviews=args.max_reviews,
    )
