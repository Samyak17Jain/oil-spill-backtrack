"""
FastAPI backend serving the full pipeline result (spill polygon, drift-corrected
origin, vessel tracks, ranked candidates) as JSON for the Leaflet frontend, plus
serving the frontend itself as static files.

Serves two scenarios, selected via ?dataset=synthetic|real on each /api/*
endpoint (default: synthetic):
  - synthetic: fully scripted demo with a planted ground-truth culprit vessel
    (scripts/generate_sample_data.py) -- the clean pitch narrative.
  - real: real AIS vessel traffic off Ushant/Brittany, France, Mar 2017
    (scripts/prepare_real_ais_sample.py) correlated against a synthetic SAR
    scene geolocated to overlap it (no real Sentinel-1 download available in
    this environment) -- proves the ingest/filter/scoring code runs on real,
    messy AIS data rather than data shaped to fit the code. See that script's
    docstring for an honest caveat about one false-positive-shaped dark-vessel
    hit it produces.

Run with:
    uvicorn api.main:app --reload --app-dir .
Then open http://127.0.0.1:8000/
"""
import math
import os
import sys
from datetime import datetime

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from segmentation.infer import detect_spill
from ais_pipeline.ingest import load_ais_csv
from ais_pipeline.filter import filter_present, find_dark_candidates
from backtracking.drift import estimate_origin
from backtracking.wind import fetch_era5_wind
from backtracking.features import build_candidate_features
from backtracking.scoring import rank_candidates


app = FastAPI(title="Oil Spill Backtracking API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Met-ocean conditions assumed for the drift model -- in a real system these
# come from an ERA5 wind pull for the scene's time/location.
SCENARIOS = {
    "synthetic": {
        "sar_png": "sample_scene.png",
        "sar_json": "sample_scene.json",
        "ais_csv": "sample_ais.csv",
        "wind_speed_kmh": 22.0,
        "wind_from_deg": 300.0,
        "hours_since_release": 8.0,
        "bbox_padding_deg": 0.6,
        "time_window_hours": 30,
        "max_displayed": 25,
    },
    "real": {
        "sar_png": "real_scene.png",
        "sar_json": "real_scene.json",
        "ais_csv": "real_ais_sample.csv",
        "wind_speed_kmh": 18.0,
        "wind_from_deg": 250.0,
        "hours_since_release": 6.0,
        "bbox_padding_deg": 0.35,
        "time_window_hours": 8,
        "max_displayed": 25,
    },
    "indian": {
        "sar_png": "indian_demo_scene.png",
        "sar_json": "indian_demo_scene.json",
        "ais_csv": "indian_ais_sample.csv",
        "wind_speed_kmh": 20.0,
        "wind_from_deg": 290.0,
        "hours_since_release": 7.0,
        "bbox_padding_deg": 0.5,
        "time_window_hours": 24,
        "max_displayed": 25,
    },
}

_cache = {}


def run_pipeline(dataset: str = "synthetic", lat: float = None, lon: float = None, datetime_utc: str = None):
    if dataset not in SCENARIOS:
        dataset = "synthetic"
    
    is_custom = lat is not None or lon is not None or datetime_utc is not None
    cache_key = f"{dataset}_{lat}_{lon}_{datetime_utc}"
    if not is_custom and dataset in _cache:
        return _cache[dataset]
    if is_custom and cache_key in _cache:
        return _cache[cache_key]

    cfg = SCENARIOS[dataset]

    spill = detect_spill(
        os.path.join(HERE, "data", "sar", cfg["sar_png"]),
        os.path.join(HERE, "data", "sar", cfg["sar_json"]),
    )

    if lat is not None:
        spill["centroid"]["lat"] = float(lat)
    if lon is not None:
        spill["centroid"]["lon"] = float(lon)
    if datetime_utc is not None:
        spill["acquisition_time_utc"] = datetime_utc

    # For a custom map-clicked point, replace the real detected polygon with a
    # placeholder box centered on the click -- there's no actual SAR segmentation
    # for an arbitrary point, so area_km2 must be recomputed for this box rather
    # than left as the original scene's (unrelated) detected area.
    if lat is not None and lon is not None and spill.get("geojson"):
        half = 0.02
        km_per_deg_lat = 111.0
        km_per_deg_lon = 111.0 * math.cos(math.radians(float(lat)))
        custom_area_km2 = round((2 * half * km_per_deg_lat) * (2 * half * km_per_deg_lon), 3)
        spill["area_km2"] = custom_area_km2
        spill["method"] = "placeholder box (custom map-clicked point, not a real detection)"
        spill["geojson"] = {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"area_km2": custom_area_km2},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [float(lon) - half, float(lat) - half],
                        [float(lon) + half, float(lat) - half],
                        [float(lon) + half, float(lat) + half],
                        [float(lon) - half, float(lat) + half],
                        [float(lon) - half, float(lat) - half]
                    ]]
                }
            }]
        }

    detected_lat = spill["centroid"]["lat"]
    detected_lon = spill["centroid"]["lon"]
    detection_time = datetime.fromisoformat(spill["acquisition_time_utc"].replace("Z", "+00:00")).replace(tzinfo=None)

    wind_data = fetch_era5_wind(
        detected_lat,
        detected_lon,
        detection_time,
        hours_prior=cfg["hours_since_release"],
        fallback_speed_kmh=cfg["wind_speed_kmh"],
        fallback_from_deg=cfg["wind_from_deg"],
    )

    origin = estimate_origin(
        detected_lat,
        detected_lon,
        detection_time,
        hours_since_release=cfg["hours_since_release"],
        wind_data=wind_data,
    )
    origin_time = datetime.fromisoformat(origin["origin_time_utc"])

    vessels = load_ais_csv(os.path.join(HERE, "data", "ais", cfg["ais_csv"]))
    pad = cfg["bbox_padding_deg"]
    bbox = (
        min(detected_lon, origin["origin_lon"]) - pad,
        min(detected_lat, origin["origin_lat"]) - pad,
        max(detected_lon, origin["origin_lon"]) + pad,
        max(detected_lat, origin["origin_lat"]) + pad,
    )

    present = filter_present(vessels, bbox, detection_time, window_hours=cfg["time_window_hours"])
    dark = find_dark_candidates(vessels, origin["origin_lat"], origin["origin_lon"], detection_time)
    feats = build_candidate_features(present, dark, origin["origin_lat"], origin["origin_lon"], origin_time)
    ranked = rank_candidates(feats)

    total_candidates = len(ranked)
    ranked = ranked[: cfg["max_displayed"]]
    displayed_mmsi = {r["mmsi"] for r in ranked}

    tracks = {
        mmsi: {
            "name": v["name"],
            "pings": [
                {"t": p["t"].isoformat(), "lat": p["lat"], "lon": p["lon"], "sog": p["sog"], "cog": p["cog"]}
                for p in v["pings"]
            ],
        }
        for mmsi, v in vessels.items()
        if mmsi in displayed_mmsi
    }

    result = {
        "spill": spill,
        "origin": origin,
        "wind": wind_data,
        "ranked": ranked,
        "tracks": tracks,
        "bbox": bbox,
        "total_candidates": total_candidates,
    }
    if is_custom:
        _cache[cache_key] = result
    else:
        _cache[dataset] = result
    return result


@app.get("/api/spill")
def get_spill(dataset: str = Query("synthetic"), lat: float = None, lon: float = None, datetime_utc: str = None):
    result = run_pipeline(dataset, lat, lon, datetime_utc)
    return {
        "spill": result["spill"],
        "origin": result["origin"],
        "bbox": result["bbox"],
        "wind": result.get("wind"),
        "currents": result["origin"].get("current_data"),
    }


@app.get("/api/vessels")
def get_vessels(dataset: str = Query("synthetic"), lat: float = None, lon: float = None, datetime_utc: str = None):
    result = run_pipeline(dataset, lat, lon, datetime_utc)
    return result["tracks"]


@app.get("/api/candidates")
def get_candidates(dataset: str = Query("synthetic"), lat: float = None, lon: float = None, datetime_utc: str = None):
    result = run_pipeline(dataset, lat, lon, datetime_utc)
    return {"ranked": result["ranked"], "total_candidates": result["total_candidates"]}



@app.get("/api/health")
def health():
    return {"status": "ok"}


frontend_dir = os.path.join(HERE, "frontend")
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(frontend_dir, "index.html"))
