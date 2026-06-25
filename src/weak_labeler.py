"""
weak_labeler.py — combine CLIP score + NER overlap + retrieval rank
into a single weak-supervision alignment label.

This is the alternative to CLIP-only pseudo-labeling from the paper.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import spacy

from src.config import (
    SPACY_MODEL,
    WS_THRESHOLD,
    WS_WEIGHT_CLIP,
    WS_WEIGHT_NER,
    WS_WEIGHT_RANK,
)
from src.data_loader import SubtitleSegment

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        print(f"Loading spaCy model: {SPACY_MODEL}")
        _nlp = spacy.load(SPACY_MODEL)
    return _nlp


@dataclass
class WeakLabel:
    review_id: str
    frame_id: str
    clip_score: float
    ner_overlap: float
    rank_score: float
    combined_score: float
    is_aligned: bool        # final binary label


def compute_ner_overlap(review_text: str, subtitle_segments: List[SubtitleSegment]) -> float:
    """
    Compute named-entity overlap between review text and retrieved subtitle segments.

    Returns a score in [0, 1]: proportion of review entities that appear in subtitles.
    """
    if not subtitle_segments:
        return 0.0

    nlp = _get_nlp()
    review_doc = nlp(review_text)
    review_entities = {ent.text.lower() for ent in review_doc.ents}

    if not review_entities:
        return 0.0  # no entities to match

    combined_subtitle = " ".join(s.text for s in subtitle_segments)
    sub_doc = nlp(combined_subtitle)
    sub_entities = {ent.text.lower() for ent in sub_doc.ents}

    overlap = len(review_entities & sub_entities)
    return overlap / len(review_entities)


def compute_rank_score(retrieval_rank: int, top_k: int = 5) -> float:
    """
    Convert retrieval rank to a [0,1] score.
    Rank 1 → 1.0, rank top_k → near 0.
    """
    return 1.0 / retrieval_rank


def generate_weak_labels(
    review_id: str,
    frame_id: str,
    review_text: str,
    clip_score: float,
    subtitle_segments: List[SubtitleSegment],
    retrieval_rank: int,
    w_clip: float = WS_WEIGHT_CLIP,
    w_ner: float = WS_WEIGHT_NER,
    w_rank: float = WS_WEIGHT_RANK,
    threshold: float = WS_THRESHOLD,
) -> WeakLabel:
    """
    Compute a weak-supervision alignment label for a review-frame pair.

    combined_score = w_clip * clip_score + w_ner * ner_overlap + w_rank * rank_score
    """
    ner_score = compute_ner_overlap(review_text, subtitle_segments)
    rank_score = compute_rank_score(retrieval_rank)

    combined = w_clip * clip_score + w_ner * ner_score + w_rank * rank_score

    return WeakLabel(
        review_id=review_id,
        frame_id=frame_id,
        clip_score=clip_score,
        ner_overlap=ner_score,
        rank_score=rank_score,
        combined_score=combined,
        is_aligned=combined >= threshold,
    )


def clip_only_label(clip_score: float, threshold: float = 0.25) -> bool:
    """
    The paper's original pseudo-labeling: threshold CLIP score directly.
    Used as comparison baseline in evaluation.
    """
    return clip_score >= threshold
