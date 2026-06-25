"""
config.py — all paths, model names, and hyperparameters in one place.
Change things here; don't scatter magic numbers through the codebase.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"

RAW_REVIEWS_DIR   = DATA / "raw_reviews"
SUBTITLES_DIR     = DATA / "subtitles"
FRAMES_DIR        = DATA / "frames"
PROCESSED_DIR     = DATA / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ── Models ─────────────────────────────────────────────────────────────────
SENTENCE_MODEL = "all-MiniLM-L6-v2"          # fast, good quality
CLIP_MODEL     = "ViT-B-32"                   # open_clip model name
CLIP_PRETRAIN  = "openai"                     # open_clip pretrain tag
SPACY_MODEL    = "en_core_web_sm"

# ── Data processing ────────────────────────────────────────────────────────
HELPFULNESS_THRESHOLD = 0.54                  # matches the paper
SUBTITLE_WINDOW_SEC   = 5.0                   # group SRT lines into N-second windows
TOP_K_SUBTITLES       = 5                     # how many subtitle segments to retrieve per review
TOP_K_FRAMES_PER_SEG  = 3                     # how many frames around each subtitle timestamp
FRAME_EXTRACTION_FPS  = 0.5                   # frames per second to extract (1 every 2s)

# ── Weak supervision weights ───────────────────────────────────────────────
WS_WEIGHT_CLIP = 0.5
WS_WEIGHT_NER  = 0.3
WS_WEIGHT_RANK = 0.2                          # weight for 1/rank (retrieval rank signal)
WS_THRESHOLD   = 0.5                          # score above this → label as aligned

# ── Baseline ───────────────────────────────────────────────────────────────
BASELINE_SAMPLE_EVERY_N_SEC = 2.0             # fixed-interval sampling (paper's method)
