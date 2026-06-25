"""
evaluator.py — compute Precision@1 and agreement rate for both methods.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np


def evaluate(
    human_labels: Dict,
    pipeline_results: Dict,
) -> Dict[str, float]:
    """
    Compare baseline and our method against human-annotated ground truth.

    human_labels format (from label_tool.py):
    {
        "review_id": {
            "correct_frame_id": "frame_000042",    # human-chosen best frame
            "is_aligned": true,                     # human says this review references visuals
        },
        ...
    }

    pipeline_results format (from pipeline.py):
    {
        "review_id": {
            "baseline": {
                "selected_frame_id": ...,
                "clip_score": ...,
            },
            "ours": {
                "selected_frame_id": ...,
                "clip_score": ...,
                "weak_label_is_aligned": ...,
                "clip_only_label_is_aligned": ...,
            }
        },
        ...
    }
    """
    common_ids = [rid for rid in human_labels if rid in pipeline_results]
    if not common_ids:
        print("Warning: no overlap between human labels and pipeline results.")
        return {}

    n = len(common_ids)

    # Precision@1: does our selected frame match the human-labeled correct frame?
    baseline_correct = 0
    ours_correct = 0

    # Agreement: does the alignment label match human's is_aligned judgment?
    clip_only_agree = 0
    weak_sup_agree = 0

    for rid in common_ids:
        human = human_labels[rid]
        result = pipeline_results[rid]

        correct_frame = human.get("correct_frame_id")
        human_aligned = human.get("is_aligned", None)

        # Precision@1
        if correct_frame:
            if result["baseline"]["selected_frame_id"] == correct_frame:
                baseline_correct += 1
            if result["ours"]["selected_frame_id"] == correct_frame:
                ours_correct += 1

        # Agreement
        if human_aligned is not None:
            clip_label = result["ours"].get("clip_only_label_is_aligned")
            ws_label = result["ours"].get("weak_label_is_aligned")
            if clip_label is not None and clip_label == human_aligned:
                clip_only_agree += 1
            if ws_label is not None and ws_label == human_aligned:
                weak_sup_agree += 1

    metrics = {
        "n_evaluated": n,
        "precision_at_1_baseline": round(baseline_correct / n, 4),
        "precision_at_1_ours": round(ours_correct / n, 4),
        "precision_improvement": round((ours_correct - baseline_correct) / max(baseline_correct, 1), 4),
        "agreement_clip_only": round(clip_only_agree / n, 4),
        "agreement_weak_supervision": round(weak_sup_agree / n, 4),
    }

    print("\n── Evaluation Results ─────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<40} {v}")
    print("────────────────────────────────────────────\n")

    return metrics


def load_and_evaluate(labels_path: Path, results_path: Path) -> Dict[str, float]:
    with open(labels_path) as f:
        human_labels = json.load(f)
    with open(results_path) as f:
        pipeline_results = json.load(f)
    return evaluate(human_labels, pipeline_results)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    load_and_evaluate(args.labels, args.results)
