"""
ClipScore — model training

HONEST METHODOLOGY NOTE (read this before treating the numbers as gospel):
ClipScore's real training strategy — the one described in the WLDD research
brief this project was built for — is *weak supervision from paired data*:
take creators/channels that publish both long-form source content and their
own hand-cut Shorts/Reels derived from it, and use "was this timestamp range
turned into a published clip by a human editor?" as the positive label.
That is the methodology a production version of this should use once wired
up to a real content library (e.g. WLDD's Memed pipeline).

This repo ships a *synthetic bootstrap* of that same idea so the project is
runnable, testable, and demoable without needing scraped or private data:
we simulate the editorial *decision function* a human clipper applies
(hook density up, moderate-to-high emotional volatility, a pace change
relative to baseline, an audio energy spike, low filler-word ratio, topic
novelty) with realistic noise, and train a gradient-boosted ranker to
recover that function from the noisy signal. This proves the pipeline
end-to-end — feature engineering, ranking, calibration, evaluation — and
is designed to be a drop-in replacement target: point `train.py` at real
paired (long-form, published-clip) data and nothing else in the system
needs to change.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import ndcg_score
from sklearn.model_selection import train_test_split
import joblib

RNG = np.random.default_rng(42)
random.seed(42)

FEATURE_COLS = [
    "hook_density",
    "sentiment_volatility",
    "pace_delta",
    "audio_energy_peak",
    "filler_ratio",
    "keyword_novelty",
    "duration",
    "sentence_count",
]

MODEL_PATH = Path(__file__).parent / "clipscore_model.joblib"
METRICS_PATH = Path(__file__).parent / "training_metrics.json"


def _simulate_dataset(n_videos: int = 220, windows_per_video: int = 14) -> pd.DataFrame:
    """
    Simulate (video, window) feature rows plus a latent "editorial decision"
    label built from a fixed, documented weighting of the features, with
    heavy noise injected to mimic real-world label imperfection.
    """
    rows = []
    true_weights = {
        "hook_density": 0.9,
        "sentiment_volatility": 0.55,
        "pace_delta": 0.35,
        "audio_energy_peak": 0.7,
        "filler_ratio": -0.6,
        "keyword_novelty": 0.4,
    }

    for v in range(n_videos):
        # every simulated "video" has its own baseline noise level, to
        # mimic the fact that real content varies a lot in production
        # quality / genre
        genre_noise = RNG.normal(0, 0.15)
        for w in range(windows_per_video):
            hook_density = float(np.clip(RNG.gamma(2.0, 1.3), 0, 12))
            sentiment_volatility = float(np.clip(RNG.gamma(1.5, 0.12), 0, 0.9))
            pace_delta = float(np.clip(abs(RNG.normal(0.25, 0.2)), 0, 1.5))
            audio_energy_peak = float(np.clip(RNG.beta(2, 2), 0, 1))
            filler_ratio = float(np.clip(RNG.beta(1.2, 6), 0, 0.4))
            keyword_novelty = float(np.clip(RNG.normal(4.2, 1.1), 0, 9))
            duration = float(RNG.choice([20, 30, 40, 45, 60]))
            sentence_count = int(np.clip(RNG.normal(6, 2), 1, 16))

            latent = (
                true_weights["hook_density"] * (hook_density / 12)
                + true_weights["sentiment_volatility"] * (sentiment_volatility / 0.9)
                + true_weights["pace_delta"] * (pace_delta / 1.5)
                + true_weights["audio_energy_peak"] * audio_energy_peak
                + true_weights["filler_ratio"] * (filler_ratio / 0.4)
                + true_weights["keyword_novelty"] * (keyword_novelty / 9)
                + genre_noise
                + RNG.normal(0, 0.35)  # label noise: editors aren't perfectly consistent either
            )
            label = float(1 / (1 + np.exp(-2.2 * (latent - 1.1))))  # squashed to a 0-1 "virality proxy"

            rows.append(
                {
                    "video_id": v,
                    "hook_density": round(hook_density, 3),
                    "sentiment_volatility": round(sentiment_volatility, 3),
                    "pace_delta": round(pace_delta, 3),
                    "audio_energy_peak": round(audio_energy_peak, 3),
                    "filler_ratio": round(filler_ratio, 3),
                    "keyword_novelty": round(keyword_novelty, 3),
                    "duration": duration,
                    "sentence_count": sentence_count,
                    "label": round(label, 4),
                }
            )
    return pd.DataFrame(rows)


def train() -> dict:
    df = _simulate_dataset()
    video_ids = df["video_id"].unique()
    train_ids, test_ids = train_test_split(video_ids, test_size=0.2, random_state=42)

    train_df = df[df.video_id.isin(train_ids)]
    test_df = df[df.video_id.isin(test_ids)]

    X_train, y_train = train_df[FEATURE_COLS], train_df["label"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["label"]

    model = GradientBoostingRegressor(
        n_estimators=180,
        max_depth=3,
        learning_rate=0.06,
        subsample=0.85,
        random_state=42,
    )
    model.fit(X_train, y_train)

    # ---- Evaluation: per-video ranking quality (Precision@3, NDCG@5) ----
    precisions, ndcgs = [], []
    for vid in test_ids:
        sub = test_df[test_df.video_id == vid]
        if len(sub) < 5:
            continue
        preds = model.predict(sub[FEATURE_COLS])
        true = sub["label"].values

        top3_pred_idx = np.argsort(-preds)[:3]
        top3_true_idx = set(np.argsort(-true)[:3])
        precisions.append(len(set(top3_pred_idx) & top3_true_idx) / 3)

        ndcgs.append(ndcg_score([true], [preds], k=5))

    metrics = {
        "precision_at_3": round(float(np.mean(precisions)), 4),
        "ndcg_at_5": round(float(np.mean(ndcgs)), 4),
        "r2_holdout": round(float(model.score(X_test, y_test)), 4),
        "n_train_videos": int(len(train_ids)),
        "n_test_videos": int(len(test_ids)),
        "feature_importances": {
            col: round(float(imp), 4)
            for col, imp in sorted(
                zip(FEATURE_COLS, model.feature_importances_), key=lambda x: -x[1]
            )
        },
    }

    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    m = train()
    print(json.dumps(m, indent=2))
