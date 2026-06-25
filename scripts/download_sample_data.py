"""
scripts/download_sample_data.py

Downloads a small public IMDb reviews sample from HuggingFace datasets
and creates a minimal synthetic SRT file for testing.

Usage: python scripts/download_sample_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import RAW_REVIEWS_DIR, SUBTITLES_DIR


def download_imdb_reviews():
    """Pull a small slice of IMDb reviews from HuggingFace."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("Install `datasets`: pip install datasets")
        return

    print("Downloading IMDb dataset from HuggingFace (this may take a moment)...")
    dataset = load_dataset("imdb", split="test[:500]", trust_remote_code=True)

    import pandas as pd

    df = pd.DataFrame({
        "review_text": dataset["text"],
        "label": dataset["label"],
        "movie": "sample_movie",
    })

    # Synthetic helpfulness: positive reviews tend to be more helpful
    import numpy as np
    np.random.seed(42)
    df["helpful_votes"] = np.where(
        df["label"] == 1,
        np.random.randint(5, 20, len(df)),
        np.random.randint(0, 8, len(df)),
    )
    df["total_votes"] = df["helpful_votes"] + np.random.randint(1, 10, len(df))
    df.drop(columns=["label"], inplace=True)

    out_path = RAW_REVIEWS_DIR / "sample_reviews.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} reviews → {out_path}")
    return out_path


def create_sample_srt():
    """Create a synthetic SRT file that loosely matches movie content."""
    SUBTITLES_DIR.mkdir(parents=True, exist_ok=True)
    srt_path = SUBTITLES_DIR / "sample_movie.srt"

    # Generic movie-like dialogue for testing
    sample_lines = [
        (1, "00:00:01,000", "00:00:04,000", "In the beginning, there was nothing."),
        (2, "00:00:05,000", "00:00:08,000", "The opening shot was breathtaking."),
        (3, "00:00:09,000", "00:00:12,000", "A lone figure stood against the horizon."),
        (4, "00:00:30,000", "00:00:34,000", "The cinematography captured raw emotion."),
        (5, "00:00:45,000", "00:00:49,000", "We see the protagonist struggle with loss."),
        (6, "00:01:00,000", "00:01:04,000", "The symbolism in this scene is undeniable."),
        (7, "00:01:20,000", "00:01:24,000", "Darkness falls over the city."),
        (8, "00:01:40,000", "00:01:44,000", "The chase begins through narrow streets."),
        (9, "00:02:00,000", "00:02:05,000", "A final confrontation between two characters."),
        (10, "00:02:30,000", "00:02:35,000", "The climax was visually stunning."),
        (11, "00:03:00,000", "00:03:05,000", "Light pierces through the darkness."),
        (12, "00:03:30,000", "00:03:35,000", "The hero makes a choice that changes everything."),
        (13, "00:04:00,000", "00:04:05,000", "A beautiful, haunting score plays."),
        (14, "00:04:30,000", "00:04:35,000", "The villain reveals their true nature."),
        (15, "00:05:00,000", "00:05:05,000", "Rain falls as the credits roll."),
    ]

    srt_content = ""
    for idx, start, end, text in sample_lines:
        srt_content += f"{idx}\n{start} --> {end}\n{text}\n\n"

    with open(srt_path, "w") as f:
        f.write(srt_content)

    print(f"Created sample SRT → {srt_path}")
    return srt_path


def create_sample_frames():
    """Create placeholder frame images for testing without an actual movie."""
    from PIL import Image, ImageDraw
    import numpy as np

    frames_dir = Path("data/frames/sample_movie")
    frames_dir.mkdir(parents=True, exist_ok=True)

    colors = [
        (20, 20, 80),   # dark blue
        (80, 20, 20),   # dark red
        (20, 80, 20),   # dark green
        (80, 80, 20),   # dark yellow
        (60, 20, 80),   # dark purple
        (20, 60, 80),   # dark cyan
    ]

    n_frames = 30
    for i in range(n_frames):
        ts = i * 10  # 1 frame every 10 seconds for sample
        color = colors[i % len(colors)]
        img = Image.new("RGB", (640, 360), color=color)
        draw = ImageDraw.Draw(img)
        draw.text((20, 160), f"Frame {i+1} — t={ts}s", fill=(200, 200, 200))
        draw.rectangle([50, 50, 590, 310], outline=(100, 100, 100), width=2)
        img.save(frames_dir / f"frame_{i+1:06d}.jpg")

    print(f"Created {n_frames} placeholder frames → {frames_dir}")
    return frames_dir


if __name__ == "__main__":
    print("=== Downloading sample data ===\n")
    reviews_path = download_imdb_reviews()
    srt_path = create_sample_srt()
    frames_dir = create_sample_frames()

    print("\n=== Done! Now run the pipeline: ===")
    print(f"""
python src/pipeline.py \\
  --movie sample_movie \\
  --reviews {reviews_path} \\
  --srt {srt_path} \\
  --frames_dir {frames_dir} \\
  --max_reviews 20
""")
