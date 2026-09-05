"""
FastAPI backend serving the full pipeline result (spill polygon, drift-corrected
origin, vessel tracks, ranked candidates) as JSON for the Leaflet frontend, plus
serving the frontend itself as static files.

Run with:
    uvicorn api.main:app --reload --app-dir .
Then open http://127.0.0.1:8000/
"""
import os
import sys
from datetime import datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from segmentation.infer import detect_spill
from ais_pipeline.ingest import load_ais_csv
from ais_pipeline.filter import filter_present, find_dark_candidates
from backtracking.drift import estimate_origin
from backtracking.features import build_candidate_features
from backtracking.scoring import rank_candidates

app = FastAPI(title="Oil Spill Backtracking API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Same assumed met-ocean conditions as scripts/run_pipeline_demo.py -- in a real
# system these come from an ERA5 wind pull for the scene's time/location.
ASSUMED_WIND_SPEED_KMH = 22.0
ASSUMED_WIND_FROM_DEG = 300.0
ASSUMED_HOURS_SINCE_RELEASE = 8.0
SEARCH_BBOX_PADDING_DEG = 0.6
TIME_WINDOW_HOURS = 30

_cache = {}


def run_pipeline():
    """Runs the full pipeline once and caches the result (sample data is static;
    a real deployment would re-run this per new SAR scene ingested)."""
    if _cache:
        return _cache

    spill = detect_spill(
        os.path.join(HERE, "data", "sar", "sample_scene.png"),
        os.path.join(HERE, "data", "sar", "sample_scene.json"),
    )
    detected_lat = spill["centroid"]["lat"]
    detected_lon = spill["centroid"]["lon"]
    detection_time = datetime.fromisoformat(spill["acquisition_time_utc"]).replace(tzinfo=None)

    origin = estimate_origin(
        detected_lat, detected_lon, detection_time,
        ASSUMED_WIND_SPEED_KMH, ASSUMED_WIND_FROM_DEG, ASSUMED_HOURS_SINCE_RELEASE,
    )
    origin_time = datetime.fromisoformat(origin["origin_time_utc"])

    vessels = load_ais_csv(os.path.join(HERE, "data", "ais", "sample_ais.csv"))
    bbox = (
        min(detected_lon, origin["origin_lon"]) - SEARCH_BBOX_PADDING_DEG,
        min(detected_lat, origin["origin_lat"]) - SEARCH_BBOX_PADDING_DEG,
        max(detected_lon, origin["origin_lon"]) + SEARCH_BBOX_PADDING_DEG,
        max(detected_lat, origin["origin_lat"]) + SEARCH_BBOX_PADDING_DEG,
    )

    present = filter_present(vessels, bbox, detection_time, window_hours=TIME_WINDOW_HOURS)
    dark = find_dark_candidates(vessels, origin["origin_lat"], origin["origin_lon"], detection_time)
    feats = build_candidate_features(present, dark, origin["origin_lat"], origin["origin_lon"], origin_time)
    ranked = rank_candidates(feats)

    all_relevant_mmsi = set(present) | set(dark)
    tracks = {
        mmsi: {
            "name": v["name"],
            "pings": [
                {"t": p["t"].isoformat(), "lat": p["lat"], "lon": p["lon"], "sog": p["sog"], "cog": p["cog"]}
                for p in v["pings"]
            ],
        }
        for mmsi, v in vessels.items()
        if mmsi in all_relevant_mmsi
    }

    for r in ranked:
        r["features"] = {**r["features"]}  # drop nothing, just ensure plain dict for JSON

    _cache.update({"spill": spill, "origin": origin, "ranked": ranked, "tracks": tracks, "bbox": bbox})
    return _cache


@app.get("/api/spill")
def get_spill():
    result = run_pipeline()
    return {"spill": result["spill"], "origin": result["origin"], "bbox": result["bbox"]}


@app.get("/api/vessels")
def get_vessels():
    result = run_pipeline()
    return result["tracks"]


@app.get("/api/candidates")
def get_candidates():
    result = run_pipeline()
    return result["ranked"]


@app.get("/api/health")
def health():
    return {"status": "ok"}


frontend_dir = os.path.join(HERE, "frontend")
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(frontend_dir, "index.html"))
