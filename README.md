# Subtitle-Guided Frame Retrieval for Multimodal Review Helpfulness

A prototype implementation of **narrative-guided dynamic frame selection** as proposed in the research proposal extending Hamza, Rai & Sarkar (2026). This addresses Gap 2 from the proposal: *Static Keyframe Extraction and CLIP Pseudo-Labeling Introduce Systematic Alignment Noise*.

## What This Does

Given a movie review, instead of picking the "best" frame from uniformly-sampled keyframes using CLIP alone, this system:

1. **Embeds the review** using `sentence-transformers`
2. **Retrieves subtitle segments** whose timestamp-aligned dialogue is semantically close to the review (FAISS similarity search)
3. **Maps those timestamps → candidate frames** (a much smaller, relevant pool)
4. **Re-ranks candidates** using CLIP cosine similarity
5. **Labels pairs** using a weak-supervision score combining CLIP + NER overlap + retrieval rank

This is compared against the **baseline** (fixed-interval sampling + CLIP-only selection) using a small human-labeled validation set.

---

## Project Structure

```
subtitle-guided-retrieval/
├── data/
│   ├── raw_reviews/        # IMDb reviews (CSV)
│   ├── subtitles/          # SRT files
│   ├── frames/             # Extracted frames (ffmpeg output)
│   └── processed/          # Embeddings, indexes, labels
├── src/
│   ├── config.py           # All paths and hyperparameters
│   ├── data_loader.py      # Load reviews, subtitles, frames
│   ├── frame_extractor.py  # ffmpeg wrapper
│   ├── embedder.py         # Sentence-transformer + CLIP embeddings
│   ├── baseline.py         # Fixed-interval CLIP selection (paper's method)
│   ├── subtitle_retrieval.py  # FAISS-based subtitle → frame retrieval
│   ├── weak_labeler.py     # Combine CLIP + NER + rank into weak label
│   ├── evaluator.py        # Precision@1, agreement rate
│   └── pipeline.py         # End-to-end run
├── demo/
│   └── app.py              # Streamlit visual demo
├── notebooks/
│   └── exploration.ipynb   # EDA and quick experiments
├── scripts/
│   ├── download_sample_data.py   # Pull Kaggle IMDb reviews + sample SRT
│   └── label_tool.py             # Simple CLI to label review-frame pairs
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── setup.py
└── .gitignore
```

---

## Quickstart

### 1. Install

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Add your data

**Option A — Use the sample downloader (recommended for first run):**
```bash
python scripts/download_sample_data.py
```
This pulls a small public IMDb reviews CSV from HuggingFace datasets and a sample SRT file.

**Option B — Bring your own:**
- Put IMDb reviews CSV in `data/raw_reviews/` (needs columns: `review_text`, `helpful_votes`, `total_votes`, optionally `movie`)
- Put `.srt` subtitle file in `data/subtitles/`
- Put a movie file (mp4/mkv) in `data/raw_reviews/` OR pre-extract frames into `data/frames/{movie_name}/`

### 3. Extract frames (skip if you have them already)

```bash
python -c "from src.frame_extractor import extract_frames; extract_frames('data/raw_reviews/movie.mp4', 'data/frames/movie/', fps=0.5)"
```

### 4. Run the pipeline

```bash
python src/pipeline.py --movie interstellar --reviews data/raw_reviews/reviews.csv --srt data/subtitles/interstellar.srt --frames_dir data/frames/interstellar/
```

### 5. Label a small validation set

```bash
python scripts/label_tool.py --output data/processed/human_labels.json
```

### 6. Evaluate

```bash
python src/evaluator.py --labels data/processed/human_labels.json --results data/processed/pipeline_results.json
```

### 7. Run the demo

```bash
streamlit run demo/app.py
```

---

## Results Format

The evaluator outputs:

| Metric | Description |
|--------|-------------|
| `precision_at_1_baseline` | % of time fixed-interval CLIP picks the correct frame |
| `precision_at_1_ours` | % of time subtitle-guided retrieval picks the correct frame |
| `agreement_clip_only` | CLIP-only label vs. human ground truth agreement rate |
| `agreement_weak_supervision` | Combined weak-supervision label vs. human ground truth |

---

## Key Design Decisions

- **Subtitle segmentation**: SRT lines are grouped into 5-second windows before embedding (configurable via `config.py`)
- **FAISS index**: Flat L2 index, sufficient for datasets under ~100k segments. Swap to `IndexIVFFlat` for scale.
- **Weak supervision weights**: Default is `0.5 * CLIP_score + 0.3 * NER_overlap + 0.2 * (1 / retrieval_rank)`. Tune in `config.py`.
- **Helpfulness threshold**: 0.54 (matching the paper). Reviews with `helpful_votes / total_votes > 0.54` are labeled helpful.

---

## Citation

```bibtex
@inproceedings{hamza2026movie,
  title={Movie Review Helpfulness Prediction using Semantic Alignment and Evidential Fusion-based Multimodal Approach},
  author={Hamza, Muhammad and Rai, Krishna and Sarkar, Sobhan},
  booktitle={ICCECE 2026},
  doi={10.1109/ICCECE69715.2026.11492803}
}
```
