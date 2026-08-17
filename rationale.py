"""
ClipScore — rationale generation

Turns a feature vector + score into a short, human-readable explanation of
*why* a segment was ranked highly. This is deliberately template-driven
(not an LLM call) so the product works with zero external dependencies and
zero latency/cost — but it's a genuine explanation, derived directly from
the same features the model scored on, not a canned string. If an
ANTHROPIC_API_KEY is present in the environment, `llm_rationale()` can be
swapped in for a more natural-language version (see main.py).
"""

from __future__ import annotations


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def template_rationale(features: dict, score: float) -> str:
    reasons = []

    if features.get("hook_density", 0) >= 3.5:
        reasons.append("a high density of hook language (questions, reveals, absolutes)")
    if features.get("audio_energy_peak", 0) >= 0.65:
        reasons.append("a spike in audio energy (raised voice, laughter, or a sting)")
    if features.get("sentiment_volatility", 0) >= 0.25:
        reasons.append("an emotional swing within the window")
    if features.get("pace_delta", 0) >= 0.4:
        reasons.append("a noticeable change in speaking pace versus the rest of the video")
    if features.get("keyword_novelty", 0) >= 5:
        reasons.append("a shift into a topic that doesn't appear much elsewhere in the source")
    if features.get("filler_ratio", 1) <= 0.03:
        reasons.append("clean, filler-light delivery")

    if not reasons:
        if score < 0.35:
            return "Low-signal segment — mostly context-setting or transitional dialogue, no strong hook or energy spike detected."
        reasons.append("moderate signal across the board without one dominant standout feature")

    if len(reasons) == 1:
        body = reasons[0]
    else:
        body = ", ".join(reasons[:-1]) + f", and {reasons[-1]}"

    tier = "Strong candidate" if score >= 0.7 else "Solid candidate" if score >= 0.5 else "Marginal candidate"
    return f"{tier} — driven by {body}."


def build_clip_label(start: float, end: float) -> str:
    return f"{_fmt_time(start)} – {_fmt_time(end)}"
