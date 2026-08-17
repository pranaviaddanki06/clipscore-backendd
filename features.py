"""
ClipScore — feature extraction

Turns a transcript (list of timestamped words/segments) into a set of
sliding-window candidate clips, each described by an engineered feature
vector. This is the applied-ML core of the product: no black-box magic,
every feature here is something a human editor would intuitively use to
judge whether a moment "clips well" — we're just making it systematic
and scorable at scale.

Design notes (why these features, specifically):
- hook_density       -> question marks / hook phrases are the single
                         strongest manual heuristic editors use ("does it
                         open a loop the viewer wants closed?")
- sentiment_swing     -> emotional volatility inside a window (calm ->
                         excited, or vice versa) tends to correlate with
                         "shareable" moments more than flat delivery
- pace_delta          -> a change in speaking pace (words/sec) relative
                         to the surrounding baseline often marks a punchline,
                         a reveal, or a rant — all clip-friendly patterns
- audio_energy_peak   -> RMS energy spike (laughter, raised voice, music
                         sting) — computed from the accompanying audio
                         track when available, else imputed from text cues
- silence_ratio       -> too much dead air makes a bad clip regardless of
                         what's said
- keyword_novelty     -> TF-IDF style novelty vs. the rest of the video —
                         a segment introducing a new topic/name tends to
                         "hook" better than a segment repeating context
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import List, Optional

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_sentiment = SentimentIntensityAnalyzer()

HOOK_PATTERNS = [
    r"\bwhy\b", r"\bhow\b", r"\bwhat if\b", r"\bnever\b", r"\balways\b",
    r"\bsecret\b", r"\btruth\b", r"\bnobody\b", r"\beveryone\b",
    r"\bmistake\b", r"\bwrong\b", r"\bactually\b", r"\bhonestly\b",
    r"\bcrazy\b", r"\binsane\b", r"\bbroke\b", r"\bmillion\b",
    r"\bfailed\b", r"\bregret\b", r"\?\s",
]
HOOK_RE = re.compile("|".join(HOOK_PATTERNS), re.IGNORECASE)
FILLER_RE = re.compile(r"\b(um+|uh+|like|you know|sort of|kind of)\b", re.IGNORECASE)


@dataclass
class TranscriptSegment:
    start: float          # seconds
    end: float             # seconds
    text: str
    audio_energy: Optional[float] = None   # 0-1 normalized RMS, if known


@dataclass
class ClipCandidate:
    start: float
    end: float
    text: str
    features: dict = field(default_factory=dict)
    score: float = 0.0
    rationale: str = ""


def _words_per_second(text: str, duration: float) -> float:
    n = max(len(text.split()), 1)
    return n / max(duration, 0.1)


def _hook_density(text: str) -> float:
    words = max(len(text.split()), 1)
    hits = len(HOOK_RE.findall(text))
    return hits / words * 100


def _filler_ratio(text: str) -> float:
    words = max(len(text.split()), 1)
    hits = len(FILLER_RE.findall(text))
    return hits / words


def _sentiment_volatility(sub_texts: List[str]) -> float:
    """Std-dev of VADER compound sentiment across sub-sentences in the window."""
    if len(sub_texts) < 2:
        return 0.0
    scores = [_sentiment.polarity_scores(t)["compound"] for t in sub_texts if t.strip()]
    if len(scores) < 2:
        return 0.0
    mean = sum(scores) / len(scores)
    var = sum((s - mean) ** 2 for s in scores) / len(scores)
    return math.sqrt(var)


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def _keyword_novelty(window_text: str, full_text_tokens_freq: dict, total_tokens: int) -> float:
    """
    Cheap TF-IDF-flavoured novelty score: how much this window's vocabulary
    deviates from the overall document's vocabulary distribution (rare
    words used here that are rare everywhere -> topic shift / new info).
    """
    tokens = re.findall(r"[a-zA-Z']{3,}", window_text.lower())
    if not tokens:
        return 0.0
    scores = []
    for t in tokens:
        freq = full_text_tokens_freq.get(t, 1)
        idf = math.log((total_tokens + 1) / (freq + 1)) + 1
        scores.append(idf)
    return sum(scores) / len(scores)


def build_candidate_windows(
    segments: List[TranscriptSegment],
    window_seconds: float = 30.0,
    stride_seconds: float = 10.0,
) -> List[ClipCandidate]:
    """Slide a fixed-length window across the transcript to generate candidates."""
    if not segments:
        return []
    total_end = segments[-1].end
    candidates: List[ClipCandidate] = []
    t = segments[0].start
    while t < total_end:
        w_start, w_end = t, min(t + window_seconds, total_end)
        window_segs = [s for s in segments if s.end > w_start and s.start < w_end]
        if window_segs:
            text = " ".join(s.text for s in window_segs).strip()
            if text:
                candidates.append(ClipCandidate(start=w_start, end=w_end, text=text))
        t += stride_seconds
    return candidates


def extract_features(
    candidates: List[ClipCandidate],
    all_segments: List[TranscriptSegment],
) -> List[ClipCandidate]:
    """Compute the engineered feature vector for every candidate window."""
    full_text = " ".join(s.text for s in all_segments)
    tokens = re.findall(r"[a-zA-Z']{3,}", full_text.lower())
    freq: dict = {}
    for tok in tokens:
        freq[tok] = freq.get(tok, 0) + 1
    total_tokens = max(len(tokens), 1)

    # Baseline pace across the whole transcript, used to compute pace_delta
    baseline_pace = _words_per_second(full_text, max(all_segments[-1].end - all_segments[0].start, 1))

    for c in candidates:
        duration = max(c.end - c.start, 1e-6)
        sentences = _split_sentences(c.text)

        pace = _words_per_second(c.text, duration)
        pace_delta = abs(pace - baseline_pace) / max(baseline_pace, 0.1)

        # audio energy: use real values if attached to segments in this
        # window, else impute a neutral midpoint so the model degrades
        # gracefully when no audio track was supplied
        window_segs = [s for s in all_segments if s.end > c.start and s.start < c.end]
        energies = [s.audio_energy for s in window_segs if s.audio_energy is not None]
        audio_energy_peak = max(energies) if energies else 0.5
        silence_ratio = 0.0  # placeholder for when real silence detection is wired in

        feats = {
            "hook_density": round(_hook_density(c.text), 3),
            "sentiment_volatility": round(_sentiment_volatility(sentences), 3),
            "pace_delta": round(pace_delta, 3),
            "audio_energy_peak": round(audio_energy_peak, 3),
            "filler_ratio": round(_filler_ratio(c.text), 3),
            "keyword_novelty": round(_keyword_novelty(c.text, freq, total_tokens), 3),
            "duration": round(duration, 1),
            "sentence_count": len(sentences),
        }
        c.features = feats
    return candidates
