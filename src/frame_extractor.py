"""
frame_extractor.py — ffmpeg wrapper for extracting frames from a movie file.
"""
import subprocess
from pathlib import Path

from src.config import FRAME_EXTRACTION_FPS, FRAMES_DIR


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path | None = None,
    fps: float = FRAME_EXTRACTION_FPS,
    movie_name: str | None = None,
) -> Path:
    """
    Extract frames from a video file using ffmpeg.

    Args:
        video_path:  Path to the source video (mp4, mkv, avi, etc.)
        output_dir:  Where to save frames. Defaults to data/frames/{movie_name}/
        fps:         Frames per second to extract. Default 0.5 = 1 frame every 2 seconds.
        movie_name:  Used to create subfolder if output_dir not specified.

    Returns:
        Path to the output directory.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if output_dir is None:
        name = movie_name or video_path.stem
        output_dir = FRAMES_DIR / name
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_pattern = str(output_dir / "frame_%06d.jpg")

    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vf", f"fps={fps}",
        "-q:v", "2",         # JPEG quality (2 = high quality)
        output_pattern,
        "-y",                # overwrite if exists
    ]

    print(f"Extracting frames at {fps}fps → {output_dir}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr}")

    n_frames = len(list(output_dir.glob("*.jpg")))
    print(f"Extracted {n_frames} frames to {output_dir}")
    return output_dir


def check_ffmpeg() -> bool:
    """Check if ffmpeg is available on PATH."""
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False
