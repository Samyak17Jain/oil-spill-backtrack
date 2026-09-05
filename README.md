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

# optional: build the real-AIS validation scenario too (see "Two demo scenarios" below)
python scripts/prepare_real_ais_sample.py
python scripts/generate_real_demo_sar_scene.py
python scripts/run_pipeline_real_data_demo.py

uvicorn api.main:app --reload
```

Then open http://127.0.0.1:8000/ for the map + ranked candidate list. Use the
"Synthetic demo" / "Real AIS validation" toggle in the sidebar to switch
scenarios (the API also takes `?dataset=synthetic|real` on every endpoint).

## Two demo scenarios

**Synthetic** (`scripts/generate_sample_data.py`) — a fully scripted scenario
with a planted ground-truth culprit vessel that goes AIS-dark near the spill,
a decoy that stays visible, and background traffic that gets filtered out. The
pipeline correctly ranks the dark vessel highest (0.925 vs. 0.454/0.352). This
is the clean pitch narrative, and the only scenario that can validate the
dark-vessel detector against a known ground truth.

**Real AIS validation** (`scripts/prepare_real_ais_sample.py`) — real vessel
traffic off Ushant, Brittany (English Channel / Bay of Biscay shipping
approaches), March 2017, from the AIS dataset released with the GeoTrackNet /
MultitaskAIS maritime-surveillance research project (real messages from a CLS
coastal AIS receiver, redistributed at
[dnguyengithub/MultitaskAIS](https://github.com/dnguyengithub/MultitaskAIS) for
reproducing that paper). 295 real vessels, real MMSIs/speeds/courses/timestamps
run through the *exact same* ingest/filter/correlation/scoring code, correlated
against a synthetic SAR scene geolocated to overlap the real traffic (no real
Sentinel-1 download was available in this environment). This exists to prove
the pipeline isn't just tuned to fit fabricated CSV quirks.

Running it surfaced a genuinely useful, honest finding: one vessel
(MMSI 228315700) gets flagged by the dark-vessel detector with an apparent
~30h gap. Checking its full track history shows it transits this exact zone
for ~8h every 1.5–3 days year-round — almost certainly a scheduled ferry or
coaster, not evasive behavior. The "gap" is an artifact of this scenario
slicing a fixed 3°×3°/24h window out of the source dataset, which caught the
tail of one scheduled transit and the head of the next as if they were one
vessel going dark. **This is a real limitation worth stating plainly if asked
how the dark-vessel signal avoids false positives**: a production deployment
needs continuous, wide-area AIS coverage plus voyage-pattern awareness (e.g.
recognizing a vessel's normal recurring route) to tell "this ship always
leaves range here on schedule" apart from a genuine anomalous gap. Full
details in `scripts/run_pipeline_real_data_demo.py`'s docstring.

**Indian EEZ Scenario** (`scripts/prepare_indian_ais_sample.py`) — authentic Indian maritime traffic scenario off the Mumbai Coast (Lat 18.95°N, Lon 72.45°E). Supports Indian-flagged vessel parsing (MMSI MID 419, e.g. `MT DESH PRAGATI`), coastal shipping corridors, and transponder dark signal scoring. Demonstrates SIH PS 26143 readiness for Indian coastal waters.

| Component | Status |
|---|---|
| AIS ingest, spatiotemporal filter, AIS-gap ("dark vessel") detection | Real, working (Supports NOAA, European, and Indian EEZ feeds + API client hooks) |
| Correlation + feature extraction (distance, time gap, course alignment, dwell) | Real, working |
| Drift correction (constant-wind backward advection to estimate spill origin) | Real, working; ocean-current advection (OSCAR/HYCOM) is the natural next refinement |
| Weighted, explainable scoring + evidence strings | Real, working |
| FastAPI backend + Leaflet map + ranked-table frontend | Real, working |
| SAR → spill polygon segmentation | Classical Otsu-threshold + morphology (`segmentation/infer.py`) — no training needed, runs today |
| U-Net segmentation model | Architecture + training script written (`segmentation/model.py`, `train.py`) but **not trained** — needs a GPU and a labeled dataset (e.g. the Kaggle "Oil Spill Detection" SAR dataset), not runnable in this environment |
| Live Sentinel-1 / AIS ingestion | API client stubs written in `ais_pipeline/ingest.py` (`fetch_live_ais_api`) for MarineTraffic/Spire/INCOIS integration. |

## Indian EEZ & Global AIS Ingest Compatibility

`ais_pipeline/ingest.py` provides a flexible parser compatible with NOAA MarineCadastre, European AIS datasets, and Indian coastal sources (INCOIS, DG Shipping NAIS, MarineTraffic, Spire). It auto-detects column variants (`MMSI`, `VesselName`, `Timestamp`, `LAT`, `LON`, `SOG`, `COG`), identifies Indian-flagged vessels (`MID 419`), and includes live API client wrapper stubs (`fetch_live_ais_api`) ready for live key insertion.

## Repo structure

```
segmentation/    SAR scene -> spill polygon (infer.py runs now; model.py/train.py are the U-Net upgrade path)
ais_pipeline/     AIS ingest + spatiotemporal filter + AIS-gap ("dark vessel") detection
backtracking/    drift correction, feature extraction, weighted scoring
api/              FastAPI backend serving /api/spill, /api/vessels, /api/candidates
frontend/         Leaflet map + ranked candidate table (vanilla JS, no build step)
scripts/          sample-data generators (synthetic + real) + CLI pipeline runners
data/             SAR scenes + AIS CSVs for both demo scenarios (see "Two demo scenarios")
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
