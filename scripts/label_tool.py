"""
scripts/label_tool.py — CLI tool for labeling review-frame pairs.

For each review, shows:
  - The review text
  - Both candidate frames (baseline and ours)
  - Asks which frame is more relevant, and whether the review references visuals

Usage:
  python scripts/label_tool.py --results data/processed/results_interstellar.json \
                                 --output data/processed/human_labels.json \
                                 --n 50
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def label(results_path: Path, output_path: Path, n: int = 50):
    with open(results_path) as f:
        results = json.load(f)

    # Load existing labels if file exists
    existing_labels = {}
    if output_path.exists():
        with open(output_path) as f:
            existing_labels = json.load(f)
        print(f"Loaded {len(existing_labels)} existing labels from {output_path}")

    review_ids = [rid for rid in list(results.keys())[:n] if rid not in existing_labels]
    print(f"\n{len(review_ids)} reviews to label (out of {n} requested)\n")

    labels = dict(existing_labels)

    for i, rid in enumerate(review_ids):
        r = results[rid]
        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(review_ids)}] Review ID: {rid}")
        print(f"Helpfulness score: {r['helpfulness_score']:.2f} | Helpful: {r['is_helpful']}")
        print(f"\nREVIEW TEXT:\n{r['review_text'][:600]}\n")
        print(f"[A] BASELINE frame: {Path(r['baseline']['selected_frame_path']).name}  (CLIP: {r['baseline']['clip_score']:.4f})")
        print(f"[B] OUR frame:      {Path(r['ours']['selected_frame_path']).name}  (CLIP: {r['ours']['clip_score']:.4f})")
        print(f"\nTop subtitle retrieved: {r['ours']['top_subtitles'][0]['text'] if r['ours']['top_subtitles'] else 'N/A'}")

        # Frame choice
        while True:
            choice = input("\nWhich frame is more relevant? [a/b/skip/quit]: ").strip().lower()
            if choice in ("a", "b", "skip", "quit", "q"):
                break
            print("Enter a, b, skip, or quit.")

        if choice in ("quit", "q"):
            print("Stopping early.")
            break
        if choice == "skip":
            continue

        correct_frame_id = (
            r["baseline"]["selected_frame_id"] if choice == "a"
            else r["ours"]["selected_frame_id"]
        )

        # Alignment question
        while True:
            aligned = input("Does this review reference specific visuals from the film? [y/n]: ").strip().lower()
            if aligned in ("y", "n"):
                break

        labels[rid] = {
            "correct_frame_id": correct_frame_id,
            "chosen_method": "baseline" if choice == "a" else "ours",
            "is_aligned": aligned == "y",
        }

        # Save incrementally
        with open(output_path, "w") as f:
            json.dump(labels, f, indent=2)

    print(f"\nSaved {len(labels)} labels → {output_path}")
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True, help="pipeline results JSON")
    parser.add_argument("--output", type=Path, required=True, help="output labels JSON")
    parser.add_argument("--n", type=int, default=50, help="max reviews to label")
    args = parser.parse_args()
    label(args.results, args.output, args.n)
