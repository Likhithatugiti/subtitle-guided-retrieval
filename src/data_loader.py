"""
data_loader.py — load reviews, subtitles, and frames into clean structures.
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd
import pysrt

from src.config import HELPFULNESS_THRESHOLD, SUBTITLE_WINDOW_SEC


@dataclass
class Review:
    review_id: str
    text: str
    helpful_votes: int
    total_votes: int
    movie: str = ""

    @property
    def helpfulness_score(self) -> float:
        if self.total_votes == 0:
            return 0.0
        return self.helpful_votes / self.total_votes

    @property
    def is_helpful(self) -> bool:
        return self.helpfulness_score > HELPFULNESS_THRESHOLD


@dataclass
class SubtitleSegment:
    segment_id: str
    text: str
    start_sec: float
    end_sec: float

    @property
    def mid_sec(self) -> float:
        return (self.start_sec + self.end_sec) / 2


@dataclass
class Frame:
    frame_id: str
    path: Path
    timestamp_sec: float
    movie: str


def load_reviews(csv_path: Path, movie_filter: Optional[str] = None) -> List[Review]:
    """
    Load reviews from a CSV. Expected columns: review_text, helpful_votes, total_votes.
    Optional: movie (str).
    """
    df = pd.read_csv(csv_path)

    # normalise column names (handle slight variations)
    df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]

    col_map = {
        "review": "review_text",
        "text": "review_text",
        "helpful": "helpful_votes",
        "unhelpful": "unhelpful_votes",
        "total": "total_votes",
    }
    for old, new in col_map.items():
        if old in df.columns and new not in df.columns:
            df.rename(columns={old: new}, inplace=True)

    if "review_text" not in df.columns:
        raise ValueError("CSV must have a 'review_text' column.")

    if "helpful_votes" not in df.columns:
        df["helpful_votes"] = 0
    if "total_votes" not in df.columns:
        if "unhelpful_votes" in df.columns:
            df["total_votes"] = df["helpful_votes"] + df["unhelpful_votes"]
        else:
            df["total_votes"] = 0

    if "movie" not in df.columns:
        df["movie"] = movie_filter or "unknown"

    if movie_filter:
        df = df[df["movie"].str.lower() == movie_filter.lower()]

    reviews = []
    for idx, row in df.iterrows():
        reviews.append(Review(
            review_id=str(idx),
            text=str(row["review_text"]),
            helpful_votes=int(row.get("helpful_votes", 0)),
            total_votes=int(row.get("total_votes", 0)),
            movie=str(row.get("movie", "")),
        ))
    return reviews


def _srt_time_to_sec(t) -> float:
    """Convert pysrt SubRipTime to seconds."""
    return t.hours * 3600 + t.minutes * 60 + t.seconds + t.milliseconds / 1000


def load_subtitles(srt_path: Path, window_sec: float = SUBTITLE_WINDOW_SEC) -> List[SubtitleSegment]:
    """
    Load an SRT file and group lines into fixed-length windows.
    Returns a list of SubtitleSegments.
    """
    subs = pysrt.open(str(srt_path), encoding="utf-8")

    segments: List[SubtitleSegment] = []
    current_texts = []
    current_start = None
    current_end = None
    seg_idx = 0

    for sub in subs:
        start = _srt_time_to_sec(sub.start)
        end = _srt_time_to_sec(sub.end)
        text = re.sub(r"<[^>]+>", "", sub.text).strip()  # strip HTML tags

        if current_start is None:
            current_start = start

        if end - current_start <= window_sec:
            current_texts.append(text)
            current_end = end
        else:
            if current_texts:
                segments.append(SubtitleSegment(
                    segment_id=f"seg_{seg_idx:04d}",
                    text=" ".join(current_texts),
                    start_sec=current_start,
                    end_sec=current_end,
                ))
                seg_idx += 1
            current_texts = [text]
            current_start = start
            current_end = end

    # flush last window
    if current_texts:
        segments.append(SubtitleSegment(
            segment_id=f"seg_{seg_idx:04d}",
            text=" ".join(current_texts),
            start_sec=current_start,
            end_sec=current_end,
        ))

    return segments


def load_frames(frames_dir: Path, movie: str = "") -> List[Frame]:
    """
    Load all frame image paths from a directory.
    Frame filenames must encode timestamp as: frame_NNNNNN.jpg or frame_SS.SSs.jpg
    (ffmpeg default: frame_%06d.jpg — we map by index * (1/fps)).
    """
    frames_dir = Path(frames_dir)
    image_files = sorted(frames_dir.glob("*.jpg")) + sorted(frames_dir.glob("*.png"))

    frames = []
    for i, path in enumerate(image_files):
        # Try to parse timestamp from filename: e.g. frame_000001.jpg
        ts = _parse_timestamp_from_filename(path.name, i)
        frames.append(Frame(
            frame_id=path.stem,
            path=path,
            timestamp_sec=ts,
            movie=movie,
        ))
    return frames


def _parse_timestamp_from_filename(name: str, index: int) -> float:
    """
    Parse timestamp from filenames like:
    - frame_000042.jpg  → 42nd frame (needs fps to convert, default assume 0.5fps → 84.0s)
    - t_042.50.jpg      → 42.50 seconds
    Falls back to index * 2.0 (assuming 0.5fps extraction).
    """
    # Pattern: any digits after underscore or 't'
    match = re.search(r"[_t](\d+)(?:\.(\d+))?", name)
    if match:
        secs = float(match.group(1))
        if match.group(2):
            secs += float("0." + match.group(2))
        return secs
    # fallback: index-based at 0.5fps
    return index * 2.0


def load_human_labels(labels_path: Path) -> dict:
    """Load human-annotated review-frame labels (JSON)."""
    with open(labels_path) as f:
        return json.load(f)
