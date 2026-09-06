# Oil Spill → Vessel Backtracking (SIH PS 26143 prototype)

Fuses Sentinel-1 SAR oil-spill detection with AIS vessel tracks to produce a
ranked, explainable list of candidate vessels responsible for a spill.

## Deployment

**Live**: https://oil-spill-backtrack-api.onrender.com/ — a single Render
service running `api/main.py`, which serves both the API and the frontend
together (it mounts `frontend/` as static files and serves `index.html` at
`/`, same as running it locally). It's on Render's free tier, so it sleeps
after inactivity — the first request after a while takes 30-60s to wake up,
then responds normally.

To redeploy or stand up your own copy: on [render.com](https://render.com),
New → Blueprint → connect this repo → it picks up `render.yaml`
automatically. No other configuration needed.

`vercel.json` + `.vercelignore` are also in the repo, for optionally splitting
the static frontend onto Vercel while the API stays on Render. The
`.vercelignore` excludes all the backend code/data (including the 31MB U-Net
weights) so Vercel only uploads `frontend/` — without it, Vercel's build
hits its bundle-size limit trying to package the whole repo. Since
`frontend/index.html`'s `API` constant falls back to the live Render URL
above whenever it's not running on localhost, a standalone Vercel deploy
should call the real Render backend correctly out of the box (CORS is
already open on the API). This hasn't been exercised with an actual Vercel
deployment, only reviewed — the single-service Render deployment above is
the one that's actually confirmed live and working. If you do stand up a
separate Vercel frontend and want it pointed at a *different* backend, set
`window.BACKEND_URL` before this script runs (e.g. injected via a Vercel
environment variable) rather than relying on the hardcoded fallback.

## Quickstart

```bash
python -m venv venv
venv/Scripts/activate        # Windows; use `source venv/bin/activate` on macOS/Linux
pip install -r requirements.txt

python scripts/generate_sample_data.py   # writes synthetic SAR scene + AIS tracks
python scripts/run_pipeline_demo.py      # sanity-check the pipeline in the terminal

# optional: build the real-data scenario too (see "Three demo scenarios" below)
python scripts/prepare_real_ais_sample.py
python scripts/download_real_sar.py          # needs a free Copernicus Data Space Ecosystem account;
                                              # data/sar/real_scene.png is already committed, so this is
                                              # only needed if you want to re-download it yourself
python scripts/run_pipeline_real_data_demo.py

# optional: build the Indian EEZ scenario too
python scripts/prepare_indian_ais_sample.py
python scripts/generate_indian_demo_sar_scene.py
python scripts/run_pipeline_indian_demo.py

# optional: enable the trained U-Net (segmentation/unet_spill.pt is already committed;
# without torch installed, everything falls back to classical Otsu automatically)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

uvicorn api.main:app --reload
```

Then open http://127.0.0.1:8000/ for the map + ranked candidate list. Use the
three-way toggle in the sidebar ("Synthetic demo" / "Real AIS (Europe)" /
"🇮🇳 Indian EEZ (Mumbai)") to switch scenarios (the API also takes
`?dataset=synthetic|real|indian` on every endpoint).

## Three demo scenarios

**Synthetic** (`scripts/generate_sample_data.py`) — a fully scripted scenario
with a planted ground-truth culprit vessel that goes AIS-dark near the spill,
a decoy that stays visible, and background traffic that gets filtered out. The
pipeline correctly ranks the dark vessel highest (0.925 vs. 0.454/0.352). This
is the clean pitch narrative, and the only scenario that can validate the
dark-vessel detector against a known ground truth.

**Real AIS + real Sentinel-1** (`scripts/prepare_real_ais_sample.py` +
`scripts/download_real_sar.py`) — real vessel traffic off Ushant, Brittany
(English Channel / Bay of Biscay shipping approaches), March 2017, from the
AIS dataset released with the GeoTrackNet / MultitaskAIS maritime-surveillance
research project (real messages from a CLS coastal AIS receiver, redistributed
at [dnguyengithub/MultitaskAIS](https://github.com/dnguyengithub/MultitaskAIS)
for reproducing that paper), correlated against a **real downloaded Sentinel-1
GRD scene** (S1A, acquired 2017-03-30T18:04:58Z, via the Copernicus Data Space
Ecosystem — `data/sar/real_scene.png`/`.json` are committed so you don't need
your own Copernicus account just to run the demo; `scripts/download_real_sar.py`
is there if you want to re-fetch it yourself). ~247 real vessels, real
MMSIs/speeds/courses/timestamps, run through the *exact same*
ingest/filter/correlation/scoring code as the other two scenarios. This is the
full end-to-end real-data proof that the pipeline isn't just tuned to fit
fabricated CSV quirks.

Note: the AIS extraction window is centered on wherever the real Sentinel-1
scene actually landed (a spot and date Copernicus had available), not on the
busiest traffic we could find — Sentinel-1's ~6-12 day revisit means a real
deployment takes whatever pass it can get, so aligning the demo the same way
is the more honest choice.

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

**Indian EEZ scenario (synthetic)** (`scripts/prepare_indian_ais_sample.py`) —
a fully scripted scenario in the same style as the "Synthetic demo" above
(planted culprit, decoy, background traffic), relocated to the Mumbai coast
with fictional vessel names on real-format Indian-flag MMSIs (MID 419, e.g.
`MT DESH PRAGATI`). **This is not real Indian AIS data** — NOAA MarineCadastre
(the original CSV-schema reference) only covers US waters and can't be used
for an Indian-coast validation, and no free Indian/global AIS source
(MarineTraffic, Spire, DGShipping/INCOIS T-AIS) was accessible in this
environment either, which is why the real-data scenario above used a European
source instead. This scenario exists to exercise `ais_pipeline/ingest.py`'s
Indian-flag detection and flexible column parsing ahead of a real Indian AIS
source (INCOIS, DG Shipping NAIS, MarineTraffic, Spire) becoming available —
`fetch_live_ais_api()` is a stub wired for that, not yet connected to a live
key.

| Component | Status |
|---|---|
| AIS ingest, spatiotemporal filter, AIS-gap ("dark vessel") detection | Real, working. Flexible parser auto-detects column variants across NOAA/European/Indian-style CSVs and flags Indian MID 419 MMSIs; `fetch_live_ais_api()` is an unconnected stub for MarineTraffic/Spire/INCOIS |
| Correlation + feature extraction (distance, time gap, course alignment, dwell) | Real, working |
| Drift correction with live wind + currents | Real, working — `backtracking/wind.py` pulls real ERA5 reanalysis and `backtracking/currents.py` pulls real ocean surface currents, both via the free Open-Meteo archive/marine APIs (no account needed), vector-summed into one net drift velocity in `backtracking/drift.py`, with constant-value fallbacks if the APIs are unreachable |
| Weighted, explainable scoring + evidence strings | Real, working |
| FastAPI backend + Leaflet map + ranked-table frontend | Real, working — three-way dataset toggle |
| SAR → spill polygon segmentation | Classical Otsu-threshold + morphology (`segmentation/infer.py`) — no training needed, runs today |
| Real Sentinel-1 ingestion | Real, working for the "Real AIS (Europe)" scenario — `scripts/download_real_sar.py` authenticates against Copernicus Data Space Ecosystem, searches and downloads a GRD product, crops the VV band to the AOI. The synthetic and Indian scenarios still use a generated stand-in scene |
| U-Net segmentation model | **Trained** on the Kaggle "Oil Spill Detection" SAR dataset (`segmentation/unet_spill.pt`, evaluation in `segmentation/evaluation_results.png` — closely tracks ground truth on held-out Kaggle samples). Auto-detected and used automatically when present, with `torch`/`torchvision` installed (optional — not in `requirements.txt` to keep the base install light; falls back to classical Otsu cleanly if missing). **Caveat found while integrating it**: the model doesn't generalize to our specific scenes — it over-predicts on both a clean synthetic scene and our real Sentinel-1 scene (classifying up to ~49% of the frame as spill), almost certainly a domain-shift/normalization mismatch between Kaggle's training distribution and how these PNGs were produced. `segmentation/infer.py` guards against this with the same plausibility check used for classical Otsu (§ below) and falls back automatically when the U-Net's own output is implausible — check the "Segmentation" field in the API/frontend to see which method actually ran for a given scene |

## Repo structure

```
segmentation/    SAR scene -> spill polygon (infer.py runs now; model.py/train.py are the U-Net upgrade path)
ais_pipeline/     AIS ingest + spatiotemporal filter + AIS-gap ("dark vessel") detection
backtracking/    drift correction, feature extraction, weighted scoring
api/              FastAPI backend serving /api/spill, /api/vessels, /api/candidates
frontend/         Leaflet map + ranked candidate table (vanilla JS, no build step)
scripts/          sample-data generators (synthetic + real + Indian) + CLI pipeline runners
data/             SAR scenes + AIS CSVs for all three demo scenarios (see "Three demo scenarios")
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
