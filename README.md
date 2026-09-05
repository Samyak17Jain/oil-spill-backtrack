# Oil Spill → Vessel Backtracking (SIH PS 26143 prototype)

Fuses Sentinel-1 SAR oil-spill detection with AIS vessel tracks to produce a
ranked, explainable list of candidate vessels responsible for a spill.

## Quickstart

```bash
python -m venv venv
venv/Scripts/activate        # Windows; use `source venv/bin/activate` on macOS/Linux
pip install -r requirements.txt

python scripts/generate_sample_data.py   # writes synthetic SAR scene + AIS tracks
python scripts/run_pipeline_demo.py      # sanity-check the pipeline in the terminal

uvicorn api.main:app --reload
```

Then open http://127.0.0.1:8000/ for the map + ranked candidate list.

## What's real vs. what's a stand-in

This runs entirely on **synthetic data** (`scripts/generate_sample_data.py`) so
the whole pipeline is reviewable and demoable without a Copernicus/AIS account.
The synthetic scenario plants one "culprit" vessel that goes AIS-dark near the
spill in space and time, one decoy vessel that passes close by but keeps its
transponder on, and background traffic that gets filtered out — the pipeline
correctly ranks the dark vessel highest (see `run_pipeline_demo.py` output).

| Component | Status |
|---|---|
| AIS ingest, spatiotemporal filter, AIS-gap ("dark vessel") detection | Real, working |
| Correlation + feature extraction (distance, time gap, course alignment, dwell) | Real, working |
| Drift correction (constant-wind backward advection to estimate spill origin) | Real, working; ocean-current advection (OSCAR/HYCOM) is the natural next refinement |
| Weighted, explainable scoring + evidence strings | Real, working |
| FastAPI backend + Leaflet map + ranked-table frontend | Real, working |
| SAR → spill polygon segmentation | Classical Otsu-threshold + morphology (`segmentation/infer.py`) — no training needed, runs today |
| U-Net segmentation model | Architecture + training script written (`segmentation/model.py`, `train.py`) but **not trained** — needs a GPU and a labeled dataset (e.g. the Kaggle "Oil Spill Detection" SAR dataset), not runnable in this environment |
| Live Sentinel-1 / AIS ingestion | Not implemented — swap `data/sar/` and `data/ais/` loaders for the Copernicus Data Space Ecosystem API and a global AIS provider |

## Known gap to fix before using real incident data

`ais_pipeline/ingest.py`'s CSV schema matches NOAA MarineCadastre, but **NOAA
AIS only covers US waters** — it cannot validate against Indian-coast
incidents (Mumbai/Ennore). For real use, point the ingest loader at a
global/Indian AIS source (MarineTraffic, Spire, exactEarth, or
DGShipping/INCOIS T-AIS). The CSV schema (MMSI, VesselName, BaseDateTime, LAT,
LON, SOG, COG) is the common denominator most providers export, so nothing
downstream needs to change.

## Repo structure

```
segmentation/    SAR scene -> spill polygon (infer.py runs now; model.py/train.py are the U-Net upgrade path)
ais_pipeline/     AIS ingest + spatiotemporal filter + AIS-gap ("dark vessel") detection
backtracking/    drift correction, feature extraction, weighted scoring
api/              FastAPI backend serving /api/spill, /api/vessels, /api/candidates
frontend/         Leaflet map + ranked candidate table (vanilla JS, no build step)
scripts/          sample-data generator + CLI pipeline runner
data/             synthetic SAR scene + AIS CSV (generated, not committed ground truth)
```

## Scoring model

```
score = w1*(1 - norm_distance) + w2*(1 - norm_time_gap)
      + w3*course_alignment + w4*dwell_time_near_spill
      + w5*dark_vessel_signal
```

`dark_vessel_signal` (weight 0.30, the largest single term) was added on top of
the original 4-term formula: a vessel that killed its AIS transponder near the
spill in space and time is a stronger indicator than one that merely passed by
with its transponder on, since that's exactly the behavior an illegal
discharge would motivate — and it's the case a naive "nearest AIS ship" match
would completely miss. See `backtracking/scoring.py` for the full breakdown
and weight rationale.
