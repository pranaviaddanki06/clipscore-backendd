# ClipScore — Backend

An applied ML service that ranks the most clip-worthy moments in a
long-form video transcript. FastAPI + a `GradientBoostingRegressor`
trained on an engineered, human-interpretable feature set.

## Run it locally

```bash
cd backend
pip install -r requirements.txt
python app/train.py          # trains the model, writes clipscore_model.joblib
uvicorn app.main:app --reload --port 8000
```

Then visit `http://localhost:8000/docs` for the interactive API explorer.

## Endpoints

| Method | Path                | Purpose                                                   |
|--------|---------------------|------------------------------------------------------------|
| GET    | `/health`           | Liveness check                                             |
| GET    | `/metrics`          | Held-out evaluation metrics for the current trained model  |
| GET    | `/demo`             | List available sample case-study videos                    |
| GET    | `/demo/{sample_id}` | Run the pipeline on a bundled sample transcript             |
| POST   | `/analyze`          | Run the pipeline on your own transcript (see below)         |

### `POST /analyze`

```json
{
  "raw_transcript": "Full plain-text transcript goes here...",
  "top_k": 5
}
```

or, if you already have real timestamps (recommended — more accurate):

```json
{
  "segments": [
    {"start": 0, "end": 8.2, "text": "So take me back to the beginning."},
    {"start": 8.2, "end": 15.0, "text": "Honestly, we had no idea what we were doing."}
  ],
  "top_k": 5
}
```

Response shape:

```json
{
  "source_duration": 316,
  "clips": [
    {
      "label": "04:00 – 04:30",
      "start": 240.0,
      "end": 270.0,
      "text": "...",
      "score": 0.67,
      "rationale": "Solid candidate — driven by ...",
      "features": { "hook_density": 5.66, "...": "..." }
    }
  ],
  "all_candidates": [ { "start": 0, "end": 30, "score": 0.41 } ]
}
```

## How the model is trained — read this before quoting the metrics

`app/train.py` trains on a **synthetic weak-supervision bootstrap**: a
documented editorial-heuristic function generates labels, with heavy
injected noise, and the model has to recover that ranking function from
noisy signal. This is intentional and is disclosed in the product UI too
— it proves the full pipeline (feature engineering → ranking → evaluation)
works end-to-end without needing scraped or private data to build a demo.

**To make this production-real:** replace `_simulate_dataset()` in
`app/train.py` with real paired data — for every long-form source video,
the timestamp ranges of clips a human editor actually cut from it become
the positive labels (weak supervision from real editorial decisions,
exactly as described in the original research brief this project answers).
Everything downstream — `features.py`, `pipeline.py`, `main.py` — needs
zero changes to work with real labels instead of synthetic ones.

## Deploying the backend

The frontend works standalone in "demo mode" with zero backend (see
`/frontend`). Deploy this backend only if you want **live inference** on
custom pasted transcripts.

### Option A — Render (free tier, easiest)

1. Push this repo to GitHub.
2. On [render.com](https://render.com) → New → Web Service → connect the repo.
3. Root directory: `backend`. Render will detect the `Dockerfile` automatically.
4. Deploy. Copy the resulting URL (e.g. `https://clipscore-api.onrender.com`).
5. In your Vercel project, set `NEXT_PUBLIC_API_URL` to that URL and redeploy the frontend.

Free-tier Render services sleep after inactivity — the first request after
a while may take ~20-30s to cold-start. The frontend already handles this
gracefully with a friendly retry message.

### Option B — Railway

1. [railway.app](https://railway.app) → New Project → Deploy from GitHub repo.
2. Set root directory to `backend`, it will detect the Dockerfile.
3. Copy the generated public URL into `NEXT_PUBLIC_API_URL` on Vercel.

### Option C — Docker, anywhere

```bash
cd backend
docker build -t clipscore-api .
docker run -p 8000:8000 clipscore-api
```
