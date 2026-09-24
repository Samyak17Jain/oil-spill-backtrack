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
import copy
import math
import os
import sys
import threading
from datetime import datetime, timedelta, timezone

import numpy as np

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from segmentation.infer import detect_spill
from ais_pipeline.ingest import load_ais_csv, fetch_live_ais_api
from ais_pipeline.filter import filter_present, find_dark_candidates
from backtracking.drift import estimate_origin
from backtracking.wind import fetch_era5_wind
from backtracking.features import build_candidate_features
from backtracking.scoring import rank_candidates
from scripts.download_real_sar import load_dotenv_if_exists

load_dotenv_if_exists()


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
    "live": {
        "sar_png": "real_scene.png",
        "sar_json": "real_scene.json",
        "ais_csv": "real_ais_sample.csv",
        "wind_speed_kmh": 20.0,
        "wind_from_deg": 280.0,
        "hours_since_release": 6.0,
        "bbox_padding_deg": 0.5,
        "time_window_hours": 24,
        "max_displayed": 25,
    },
}


_cache = {}
_base_spill_cache = {}
_pipeline_lock = threading.Lock()
_MAX_CACHE = 96


# ---------------------------------------------------------------------------
# Land detection
#
# A compact 0.02-degree (~2 km) bit-packed global land mask, baked once from the
# global-land-mask dataset (see data/land_mask_0p02deg.npz). We ship the baked
# mask instead of importing global-land-mask because that package unpacks a
# ~410MB raster at import time, which OOM-kills Render's 512MB free tier. The
# packed mask is ~20MB in RAM and loads lazily on the first land check.
# ---------------------------------------------------------------------------
_LAND_MASK_PATH = os.path.join(HERE, "data", "land_mask_0p02deg.npz")
_land_mask = None
_land_res = 0.02


def _load_land_mask():
    global _land_mask, _land_res
    if _land_mask is None:
        try:
            with np.load(_LAND_MASK_PATH) as z:
                _land_mask = z["bits"]
                _land_res = float(z["res"])
        except Exception as err:
            print(f"[land mask] unavailable ({err}); land checks disabled")
            _land_mask = False
    return _land_mask


def is_land(lat: float, lon: float) -> bool:
    mask = _load_land_mask()
    if mask is False:
        return False
    n_rows, n_bytes = mask.shape
    row = min(max(int((90.0 - lat) / _land_res), 0), n_rows - 1)
    col = min(int(((lon + 180.0) % 360.0) / _land_res), n_bytes * 8 - 1)
    return bool((int(mask[row, col >> 3]) >> (7 - (col & 7))) & 1)


def path_crosses_land(lat1: float, lon1: float, lat2: float, lon2: float) -> bool:
    """True if the straight segment between two points touches land anywhere."""
    span = max(abs(lat2 - lat1), abs(lon2 - lon1))
    steps = max(2, int(span / _land_res) + 1)
    for i in range(0, steps + 1):
        f = i / steps
        if is_land(lat1 + f * (lat2 - lat1), lon1 + f * (lon2 - lon1)):
            return True
    return False


# ---------------------------------------------------------------------------
# Simulated shipping corridors (only used when no live AIS feed responds)
# ---------------------------------------------------------------------------
def generate_dynamic_vessel_tracks(spill_lat, spill_lon, spill_time):
    """
    Generates linear shipping-corridor trajectories (parallel sea lanes) with
    generic ship names, MMSIs, headings, speeds, and one planted transponder gap.
    Every ping and every segment between pings is checked against the land mask,
    so tracks stop at the coast instead of drawing across land. This is
    fabricated data -- callers must label it as simulated.
    """
    import random
    seed_val = int(abs(spill_lat) * 1000 + abs(spill_lon) * 1000 + spill_time.timestamp() / 3600)
    rng = random.Random(seed_val)

    ship_prefixes = ["MT", "MV", "SS", "INS", "CONTAINER", "TANKER", "BULKER"]
    ship_names = [
        "OCEAN VOYAGER", "DESH PRAGATI", "ARABIAN STAR", "MARITIME EXPRESS",
        "ATLANTIC GLORY", "PACIFIC TRADER", "GULF PIONEER", "COASTAL CHAMPION",
        "NORDIC WAVE", "BALTIC CLIPPER", "HARBOR MONARCH", "INDIAN EMPRESS"
    ]

    vessels = {}

    corridors = [
        {"angle": math.radians(45), "offset_range": (-0.25, 0.25)},    # SW to NE lane
        {"angle": math.radians(135), "offset_range": (-0.20, 0.20)},   # NW to SE lane
        {"angle": math.radians(260), "offset_range": (-0.15, 0.15)},   # E to W lane
    ]

    vessel_count = 0
    for lane_idx, lane in enumerate(corridors):
        angle = lane["angle"]
        speed_knots = rng.uniform(10.0, 15.0)
        speed_deg_per_hour = (speed_knots * 1.852) / 111.0
        dx = math.cos(angle) * speed_deg_per_hour
        dy = math.sin(angle) * speed_deg_per_hour

        for v_idx in range(4):
            vessel_count += 1
            mmsi = str(rng.randint(200000000, 577999999))
            name = f"{rng.choice(ship_prefixes)} {rng.choice(ship_names)} #{vessel_count}"
            is_indian = mmsi.startswith("419")

            perp_angle = angle + math.pi / 2
            offset_dist = rng.uniform(*lane["offset_range"])
            perp_dx = math.cos(perp_angle) * offset_dist
            perp_dy = math.sin(perp_angle) * offset_dist

            curr_lat = spill_lat + perp_dy - dy * 8
            curr_lon = spill_lon + perp_dx - dx * 8
            curr_time = spill_time - timedelta(hours=10)

            is_planted_dark = (lane_idx == 0 and v_idx == 0)
            pings = []

            for step in range(20):
                t_offset = (curr_time - spill_time).total_seconds() / 3600.0
                on_land = is_land(curr_lat, curr_lon)

                if on_land:
                    if pings:
                        break  # ran into the coast: the track ends here
                    curr_time += timedelta(minutes=60)  # not at sea yet: keep sailing
                    curr_lat += dy
                    curr_lon += dx
                    continue

                if pings and path_crosses_land(pings[-1]["lat"], pings[-1]["lon"], curr_lat, curr_lon):
                    break  # the leg since the last ping would cut across land

                if is_planted_dark and -2.0 <= t_offset <= 4.0 and len(pings) > 4:
                    curr_time += timedelta(hours=5)
                    curr_lat += dy * 5
                    curr_lon += dx * 5
                    continue

                pings.append({
                    "t": curr_time,
                    "lat": round(curr_lat, 5),
                    "lon": round(curr_lon, 5),
                    "sog": round(speed_knots + rng.uniform(-0.8, 0.8), 1),
                    "cog": round(math.degrees(angle) % 360, 1),
                })
                curr_time += timedelta(minutes=60)
                curr_lat += dy
                curr_lon += dx

            if len(pings) >= 4:
                vessels[mmsi] = {"name": name, "is_indian": is_indian, "pings": pings}

    return vessels


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def _parse_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _base_spill(dataset: str) -> dict:
    """The scenario's own SAR detection (segmentation is deterministic, so run it once)."""
    if dataset not in _base_spill_cache:
        cfg = SCENARIOS[dataset]
        _base_spill_cache[dataset] = detect_spill(
            os.path.join(HERE, "data", "sar", cfg["sar_png"]),
            os.path.join(HERE, "data", "sar", cfg["sar_json"]),
        )
    return copy.deepcopy(_base_spill_cache[dataset])


def _placeholder_spill(lat: float, lon: float, when: datetime, method: str) -> dict:
    """A small box on a chosen point. There is no SAR segmentation for an arbitrary
    point, so this is a stand-in whose area is computed for the box itself."""
    half = 0.02
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * math.cos(math.radians(lat))
    area = round((2 * half * km_per_deg_lat) * (2 * half * km_per_deg_lon), 3)
    return {
        "detected": True,
        "acquisition_time_utc": when.isoformat() + "+00:00",
        "centroid": {"lat": lat, "lon": lon},
        "area_km2": area,
        "bounds": [lon - half, lat - half, lon + half, lat + half],
        "geojson": {
            "type": "Polygon",
            "coordinates": [[
                [lon - half, lat - half], [lon + half, lat - half],
                [lon + half, lat + half], [lon - half, lat + half],
                [lon - half, lat - half],
            ]],
        },
        "source_scene": None,
        "method": method,
    }


def _land_error_result(lat: float, lon: float, when: datetime) -> dict:
    return {
        "error": "Invalid Spill Location: the selected point is on land. Oil spill detection and vessel tracking only apply to ocean and sea waters -- please click on the water.",
        "is_land": True,
        "spill": {"detected": False, "centroid": {"lat": lat, "lon": lon},
                  "acquisition_time_utc": when.isoformat() + "+00:00", "area_km2": 0.0,
                  "method": "Invalid landmass point"},
        "origin": {"origin_lat": lat, "origin_lon": lon, "origin_time_utc": when.isoformat(),
                   "estimated_drift_km": 0.0, "assumed_hours_since_release": 0,
                   "assumed_wind_speed_kmh": 0.0, "assumed_wind_from_deg": 0.0},
        "wind": None,
        "ranked": [],
        "tracks": {},
        "bbox": [lon - 0.1, lat - 0.1, lon + 0.1, lat + 0.1],
        "total_candidates": 0,
        "data_source": "⚠️ Invalid location (land selected) -- nothing was run",
    }


def run_pipeline(dataset: str = "synthetic", lat: float = None, lon: float = None, datetime_utc: str = None):
    with _pipeline_lock:
        return _run_pipeline(dataset, lat, lon, datetime_utc)


def _run_pipeline(dataset, lat, lon, datetime_utc):
    if dataset not in SCENARIOS:
        dataset = "synthetic"
    cfg = SCENARIOS[dataset]
    is_live = dataset == "live"
    has_point = lat is not None and lon is not None

    base_spill = _base_spill(dataset)
    baseline_time = _parse_utc(base_spill["acquisition_time_utc"])

    requested_time = _parse_utc(datetime_utc) if datetime_utc else None
    # Landing back on a curated scenario's own timestamp (to the picker's minute
    # granularity) is the baseline again, not a custom run.
    if requested_time is not None and not is_live and abs((requested_time - baseline_time).total_seconds()) < 90:
        requested_time = None
    # Live mode has no stored acquisition: "now" (to the hour) is its default time.
    if is_live and requested_time is None:
        requested_time = datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)

    detection_time = requested_time or baseline_time
    det_lat = float(lat) if has_point else base_spill["centroid"]["lat"]
    det_lon = float(lon) if has_point else base_spill["centroid"]["lon"]

    if has_point and is_land(det_lat, det_lon):
        return _land_error_result(det_lat, det_lon, detection_time)

    cache_key = (dataset, has_point, round(det_lat, 4), round(det_lon, 4), detection_time.isoformat())
    if cache_key in _cache:
        return _cache[cache_key]

    if has_point:
        spill = _placeholder_spill(
            det_lat, det_lon, detection_time,
            "placeholder box (custom map-clicked point, not a real SAR detection)")
    elif is_live:
        spill = _placeholder_spill(
            det_lat, det_lon, detection_time,
            "placeholder box (live mode: no live SAR acquisition available -- demo position, not a real detection)")
    else:
        spill = base_spill
        if requested_time is not None:
            spill["acquisition_time_utc"] = requested_time.isoformat() + "+00:00"

    wind_data = fetch_era5_wind(
        det_lat,
        det_lon,
        detection_time,
        hours_prior=cfg["hours_since_release"],
        fallback_speed_kmh=cfg["wind_speed_kmh"],
        fallback_from_deg=cfg["wind_from_deg"],
    )

    origin = estimate_origin(
        det_lat,
        det_lon,
        detection_time,
        hours_since_release=cfg["hours_since_release"],
        wind_data=wind_data,
    )
    origin_time = datetime.fromisoformat(origin["origin_time_utc"])

    pad = cfg["bbox_padding_deg"]
    bbox = (
        min(det_lon, origin["origin_lon"]) - pad,
        min(det_lat, origin["origin_lat"]) - pad,
        max(det_lon, origin["origin_lon"]) + pad,
        max(det_lat, origin["origin_lat"]) + pad,
    )

    # Vessel source: curated CSV for the scenarios as shipped; a live feed attempt
    # for live mode; simulated corridors only when a point is clicked or the live
    # feed returns nothing usable. Only genuine pings count as "live".
    used_live_ais = False
    used_simulated = False
    vessels = {}
    if is_live or has_point:
        gfw_token = os.environ.get("GFW_API_TOKEN")
        if is_live and gfw_token:
            fetched = fetch_live_ais_api(gfw_token, bbox, provider="gfw")
            if any(v.get("pings") for v in fetched.values()):
                vessels = fetched
                used_live_ais = True
        if not used_live_ais:
            vessels = generate_dynamic_vessel_tracks(det_lat, det_lon, detection_time)
            used_simulated = True
    else:
        vessels = load_ais_csv(os.path.join(HERE, "data", "ais", cfg["ais_csv"]))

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

    if used_live_ais:
        data_source_label = "🟢 Live API (ERA5 wind + live AIS feed)"
    elif used_simulated:
        data_source_label = "🧪 Simulated shipping corridors (no live AIS feed reachable -- not real vessel data)"
    else:
        data_source_label = "📁 Curated scenario dataset (ERA5 wind + offline AIS)"

    result = {
        "error": None,
        "is_land": False,
        "spill": spill,
        "origin": origin,
        "wind": wind_data,
        "ranked": ranked,
        "tracks": tracks,
        "bbox": bbox,
        "total_candidates": total_candidates,
        "data_source": data_source_label,
    }
    if len(_cache) >= _MAX_CACHE:
        _cache.clear()
    _cache[cache_key] = result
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
        "error": result.get("error"),
        "is_land": result.get("is_land", False),
        "data_source": result.get("data_source"),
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
