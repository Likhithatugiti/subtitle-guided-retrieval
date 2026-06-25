"""
demo/app.py — Streamlit visual demo.
Shows side-by-side: review text | baseline frame | our frame | subtitles retrieved.

Run: streamlit run demo/app.py
"""
import json
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

# allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

st.set_page_config(
    page_title="Subtitle-Guided Frame Retrieval",
    layout="wide",
    page_icon="🎬",
)

st.title("🎬 Subtitle-Guided Frame Retrieval")
st.caption(
    "Comparing fixed-interval CLIP selection (baseline) vs. "
    "narrative-guided subtitle retrieval (ours) for movie review-frame alignment."
)

# ── Load results ───────────────────────────────────────────────────────────
PROCESSED_DIR = Path("data/processed")
result_files = list(PROCESSED_DIR.glob("results_*.json"))

if not result_files:
    st.warning("No results found. Run `python src/pipeline.py ...` first.")
    st.stop()

selected_file = st.selectbox(
    "Select results file",
    result_files,
    format_func=lambda p: p.stem.replace("results_", "").title(),
)

with open(selected_file) as f:
    results = json.load(f)

review_ids = list(results.keys())

# ── Filters ────────────────────────────────────────────────────────────────
col_f1, col_f2, col_f3 = st.columns(3)
with col_f1:
    show_helpful_only = st.checkbox("Show helpful reviews only", value=False)
with col_f2:
    show_aligned_only = st.checkbox("Show weak-labeled aligned only", value=False)
with col_f3:
    show_diff_only = st.checkbox("Show cases where methods diverge", value=False)

filtered_ids = []
for rid in review_ids:
    r = results[rid]
    if show_helpful_only and not r["is_helpful"]:
        continue
    if show_aligned_only and not r["ours"]["weak_label_is_aligned"]:
        continue
    if show_diff_only:
        if r["baseline"]["selected_frame_id"] == r["ours"]["selected_frame_id"]:
            continue
    filtered_ids.append(rid)

st.markdown(f"**{len(filtered_ids)} reviews** match filters (total: {len(review_ids)})")

if not filtered_ids:
    st.info("No reviews match the current filters.")
    st.stop()

# Pagination
PAGE_SIZE = 5
total_pages = max(1, (len(filtered_ids) + PAGE_SIZE - 1) // PAGE_SIZE)
page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
page_ids = filtered_ids[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]

st.divider()

# ── Per-review cards ───────────────────────────────────────────────────────
for rid in page_ids:
    r = results[rid]
    baseline = r["baseline"]
    ours = r["ours"]

    with st.container():
        st.subheader(f"Review ID: `{rid}`")

        # Review text + scores
        col_meta1, col_meta2, col_meta3, col_meta4 = st.columns(4)
        with col_meta1:
            helpful_badge = "✅ Helpful" if r["is_helpful"] else "❌ Not helpful"
            st.metric("Helpfulness", helpful_badge)
        with col_meta2:
            st.metric("Helpfulness Score", f"{r['helpfulness_score']:.2f}")
        with col_meta3:
            aligned_badge = "🔗 Aligned" if ours["weak_label_is_aligned"] else "🔗 Not aligned"
            st.metric("Weak-sup label", aligned_badge)
        with col_meta4:
            st.metric("Weak-sup score", f"{ours['weak_label_score']:.3f}")

        st.markdown(f"> {r['review_text'][:400]}{'...' if len(r['review_text']) > 400 else ''}")

        # Side-by-side frames
        col_b, col_o, col_subs = st.columns([1, 1, 1])

        with col_b:
            st.markdown("**Baseline frame** (fixed-interval CLIP)")
            baseline_path = Path(baseline["selected_frame_path"])
            if baseline_path.exists():
                st.image(Image.open(baseline_path), use_column_width=True)
            else:
                st.info(f"Frame not found:\n`{baseline_path.name}`")
            st.caption(f"CLIP score: `{baseline['clip_score']:.4f}`")

        with col_o:
            st.markdown("**Our frame** (subtitle-guided + CLIP re-rank)")
            ours_path = Path(ours["selected_frame_path"])
            if ours_path.exists():
                st.image(Image.open(ours_path), use_column_width=True)
            else:
                st.info(f"Frame not found:\n`{ours_path.name}`")
            st.caption(
                f"CLIP score: `{ours['clip_score']:.4f}` | "
                f"Candidates: `{ours['candidate_frame_count']}` | "
                f"Rank: `{ours['retrieval_rank']}`"
            )
            same = baseline["selected_frame_id"] == ours["selected_frame_id"]
            if same:
                st.success("Both methods chose the same frame.")
            else:
                st.warning("Methods diverged — different frames selected.")

        with col_subs:
            st.markdown("**Top retrieved subtitle segments**")
            for i, sub in enumerate(ours.get("top_subtitles", []), 1):
                st.markdown(
                    f"`{i}.` `{sub['start_sec']:.1f}s` — {sub['text'][:120]}"
                )
            st.markdown(f"**NER overlap:** `{ours['ner_overlap']:.3f}`")
            st.markdown(
                f"**CLIP-only label:** {'aligned' if ours['clip_only_label_is_aligned'] else 'not aligned'}"
            )

        st.divider()

# ── Aggregate stats sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Aggregate Stats")

    all_r = list(results.values())
    n = len(all_r)

    n_helpful = sum(1 for r in all_r if r["is_helpful"])
    n_ws_aligned = sum(1 for r in all_r if r["ours"]["weak_label_is_aligned"])
    n_clip_aligned = sum(1 for r in all_r if r["ours"]["clip_only_label_is_aligned"])
    n_diverge = sum(
        1 for r in all_r
        if r["baseline"]["selected_frame_id"] != r["ours"]["selected_frame_id"]
    )
    avg_candidates = sum(r["ours"]["candidate_frame_count"] for r in all_r) / n
    avg_clip_ours = sum(r["ours"]["clip_score"] for r in all_r) / n
    avg_clip_base = sum(r["baseline"]["clip_score"] for r in all_r) / n

    st.metric("Total reviews", n)
    st.metric("Helpful reviews", f"{n_helpful} ({100*n_helpful//n}%)")
    st.metric("Weak-sup aligned", f"{n_ws_aligned} ({100*n_ws_aligned//n}%)")
    st.metric("CLIP-only aligned", f"{n_clip_aligned} ({100*n_clip_aligned//n}%)")
    st.metric("Methods diverge", f"{n_diverge} ({100*n_diverge//n}%)")
    st.metric("Avg candidates (ours)", f"{avg_candidates:.1f}")
    st.metric("Avg CLIP score (ours)", f"{avg_clip_ours:.4f}")
    st.metric("Avg CLIP score (base)", f"{avg_clip_base:.4f}")

    st.markdown("---")
    st.caption("Built as prototype for research proposal extending Hamza, Rai & Sarkar (ICCECE 2026)")
