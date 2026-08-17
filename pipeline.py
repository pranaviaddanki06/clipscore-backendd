from __future__ import annotations

from pathlib import Path
from typing import List

import joblib
import numpy as np

from app.features import (
    TranscriptSegment,
    ClipCandidate,
    build_candidate_windows,
    extract_features,
)
from app.rationale import template_rationale, build_clip_label
from app.train import FEATURE_COLS, train, MODEL_PATH

_model = None


def _get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            train()
        _model = joblib.load(MODEL_PATH)
    return _model


def _dedupe_overlaps(candidates: List[ClipCandidate], max_results: int, min_gap: float = 15.0) -> List[ClipCandidate]:
    """Greedy non-max suppression so we don't return 6 near-identical overlapping windows."""
    ranked = sorted(candidates, key=lambda c: -c.score)
    kept: List[ClipCandidate] = []
    for c in ranked:
        if all(abs(c.start - k.start) >= min_gap for k in kept):
            kept.append(c)
        if len(kept) >= max_results:
            break
    return kept


def analyze_transcript(
    segments: List[TranscriptSegment],
    window_seconds: float = 30.0,
    stride_seconds: float = 10.0,
    top_k: int = 5,
) -> dict:
    model = _get_model()

    candidates = build_candidate_windows(segments, window_seconds, stride_seconds)
    candidates = extract_features(candidates, segments)

    if not candidates:
        return {"clips": [], "source_duration": 0}

    import pandas as pd
    X = pd.DataFrame([[c.features[col] for col in FEATURE_COLS] for c in candidates], columns=FEATURE_COLS)
    scores = model.predict(X)

    for c, s in zip(candidates, scores):
        c.score = float(np.clip(s, 0, 1))
        c.rationale = template_rationale(c.features, c.score)

    top = _dedupe_overlaps(candidates, top_k)
    top.sort(key=lambda c: -c.score)

    source_duration = segments[-1].end - segments[0].start

    return {
        "source_duration": source_duration,
        "clips": [
            {
                "label": build_clip_label(c.start, c.end),
                "start": c.start,
                "end": c.end,
                "text": c.text,
                "score": round(c.score, 3),
                "rationale": c.rationale,
                "features": c.features,
            }
            for c in top
        ],
        "all_candidates": [
            {"start": c.start, "end": c.end, "score": round(c.score, 3)}
            for c in sorted(candidates, key=lambda c: c.start)
        ],
    }
