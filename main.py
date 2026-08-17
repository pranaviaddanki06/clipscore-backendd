from __future__ import annotations

import re
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.features import TranscriptSegment
from app.pipeline import analyze_transcript
from app.sample_transcripts import get_sample, SAMPLE_IDS
from app.train import MODEL_PATH, METRICS_PATH
import json

app = FastAPI(
    title="ClipScore API",
    description="Applied ML service that ranks the most clip-worthy moments in long-form video transcripts.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # demo project — lock this down to your Vercel domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)


class SegmentIn(BaseModel):
    start: float
    end: float
    text: str
    audio_energy: Optional[float] = None


class AnalyzeRequest(BaseModel):
    segments: Optional[List[SegmentIn]] = None
    raw_transcript: Optional[str] = Field(
        default=None,
        description="Plain text transcript. If provided without timestamps, "
        "one segment is estimated every ~12 words at an assumed speaking rate.",
    )
    top_k: int = 5
    window_seconds: float = 30.0
    stride_seconds: float = 10.0


def _segments_from_raw_text(text: str) -> List[TranscriptSegment]:
    """Best-effort fallback: turn plain untimed text into pseudo-timed segments
    assuming an average speaking pace of ~2.5 words/second."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    segments = []
    t = 0.0
    rate = 2.5
    for s in sentences:
        n_words = max(len(s.split()), 1)
        dur = n_words / rate
        segments.append(TranscriptSegment(start=t, end=t + dur, text=s))
        t += dur
    return segments


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(404, "Model not trained yet")
    return json.loads(METRICS_PATH.read_text())


@app.get("/demo/{sample_id}")
def demo(sample_id: str):
    if sample_id not in SAMPLE_IDS:
        raise HTTPException(404, f"Unknown sample. Choose one of {SAMPLE_IDS}")
    segments, title, duration_label = get_sample(sample_id)
    result = analyze_transcript(segments, top_k=4)
    result["title"] = title
    result["duration_label"] = duration_label
    result["sample_id"] = sample_id
    return result


@app.get("/demo")
def demo_list():
    out = []
    for sid in SAMPLE_IDS:
        segments, title, duration_label = get_sample(sid)
        out.append({"id": sid, "title": title, "duration_label": duration_label})
    return out


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    if req.segments:
        segments = [TranscriptSegment(**s.dict()) for s in req.segments]
    elif req.raw_transcript:
        segments = _segments_from_raw_text(req.raw_transcript)
    else:
        raise HTTPException(400, "Provide either `segments` or `raw_transcript`.")

    if not segments:
        raise HTTPException(400, "Could not parse any transcript content.")

    result = analyze_transcript(
        segments,
        window_seconds=req.window_seconds,
        stride_seconds=req.stride_seconds,
        top_k=req.top_k,
    )
    return result
