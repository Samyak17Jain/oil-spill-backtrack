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


def is_land(lat: float, lon: float) -> bool:
    """Returns True if (lat, lon) is on inland continental landmasses (India, Europe, Asia).

    This is a crude bounding-box heuristic, not a real coastline lookup -- it exists
    only to reject obviously-nonsensical custom spill points (e.g. clicking in the
    middle of a continent), not to be geographically precise near real coastlines.
    """
    # India inland mainland (excluding Arabian Sea / Mumbai offshore & Bay of Bengal offshore).
    # The 72.9 cutoff (not 72.3) matters: our synthetic (72.74) and Indian EEZ (72.45)
    # scenario spill points are both just offshore of Mumbai, and a tighter cutoff here
    # would misclassify those real, working scenarios as "land" and break them.
    if 8.5 <= lat <= 32.5 and 69.5 <= lon <= 88.0:
        if lon < 72.9 and lat < 22.5:
            return False  # Arabian Sea / Mumbai offshore water
        if lon > 87.5 and lat < 21.5:
            return False  # Bay of Bengal offshore water
        return True  # Inland Indian landmass

    # Europe inland landmass. Western edge extended to -8.0 (not -3.0) -- the
    # original box didn't reach Brittany at all, so any point there (land or
    # sea) fell through as "not land" by default. Confirmed this let inland
    # points like Morlaix, France pass as valid before this fix.
    if 43.0 <= lat <= 60.0 and -8.0 <= lon <= 25.0:
        if -6.0 <= lon <= -4.0 and 47.5 <= lat <= 49.5:
            return False  # English channel / Ushant water
        if -10.0 <= lon <= -1.5 and 43.5 <= lat <= 48.0:
            return False  # Bay of Biscay water
        return True  # Continental Europe land

    # Middle East inland landmass
    if 15.0 <= lat <= 35.0 and 45.0 <= lon <= 65.0:
        if 22.0 <= lat <= 30.0 and 50.0 <= lon <= 62.0:
            return False  # Persian Gulf / Gulf of Oman
        return True

    return False


def generate_dynamic_vessel_tracks(spill_lat, spill_lon, spill_time):
    """
    Generates realistic linear shipping corridor trajectories (parallel sea lanes)
    with unique ship names, MMSIs, headings, speeds, and transponder dark gaps.
    """
    import random
    from datetime import timedelta
    seed_val = int(abs(spill_lat) * 1000 + abs(spill_lon) * 1000 + spill_time.timestamp() / 3600)
    rng = random.Random(seed_val)

    ship_prefixes = ["MT", "MV", "SS", "INS", "CONTAINER", "TANKER", "BULKER"]
    ship_names = [
        "OCEAN VOYAGER", "DESH PRAGATI", "ARABIAN STAR", "MARITIME EXPRESS", 
        "ATLANTIC GLORY", "PACIFIC TRADER", "GULF PIONEER", "COASTAL CHAMPION",
        "NORDIC WAVE", "BALTIC CLIPPER", "HARBOR MONARCH", "INDIAN EMPRESS"
    ]
    
    vessels = {}

    # Define 3 parallel shipping lanes through the area (e.g. NW-SE, SW-NE, E-W)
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

        # Create 4-5 vessels per corridor moving along linear paths
        for v_idx in range(4):
            vessel_count += 1
            mmsi = str(rng.randint(200000000, 577999999))
            name = f"{rng.choice(ship_prefixes)} {rng.choice(ship_names)} #{vessel_count}"
            is_indian = mmsi.startswith("419")

            # Offset perpendicular to lane axis for parallel transit lines
            perp_angle = angle + math.pi / 2
            offset_dist = rng.uniform(*lane["offset_range"])
            perp_dx = math.cos(perp_angle) * offset_dist
            perp_dy = math.sin(perp_angle) * offset_dist

            start_lat = spill_lat + perp_dy - dy * 8
            start_lon = spill_lon + perp_dx - dx * 8
            start_time = spill_time - timedelta(hours=10)

            # Plant dark transponder gap on vessel #1 in the first corridor
            is_culprit = (lane_idx == 0 and v_idx == 0)
            pings = []
            curr_time = start_time
            curr_lat = start_lat
            curr_lon = start_lon

            for step in range(20):
                t_offset = (curr_time - spill_time).total_seconds() / 3600.0
                
                # Check if current position touches land; if so, stop trajectory at coast
                if is_land(curr_lat, curr_lon):
                    break

                # AIS DARK period for culprit vessel near spill_time
                if is_culprit and -2.0 <= t_offset <= 4.0 and len(pings) > 4:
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

    detected_lat = spill["centroid"]["lat"]
    detected_lon = spill["centroid"]["lon"]
    detection_time = datetime.fromisoformat(spill["acquisition_time_utc"].replace("Z", "+00:00")).replace(tzinfo=None)

    # Validate if point is on inland landmass
    if is_land(detected_lat, detected_lon):
        return {
            "error": "Invalid Spill Location: Selected point is on inland continental landmass. Oil spill detection and vessel tracking are only valid in ocean/sea waters.",
            "is_land": True,
            "spill": {"detected": False, "centroid": {"lat": detected_lat, "lon": detected_lon}, "acquisition_time_utc": spill.get("acquisition_time_utc", ""), "area_km2": 0.0, "method": "Invalid landmass point"},
            "origin": {"origin_lat": detected_lat, "origin_lon": detected_lon, "origin_time_utc": spill.get("acquisition_time_utc", ""), "estimated_drift_km": 0.0, "assumed_hours_since_release": 0, "assumed_wind_speed_kmh": 0.0, "assumed_wind_from_deg": 0.0},
            "ranked": [],
            "tracks": {},
            "bbox": [detected_lon - 0.1, detected_lat - 0.1, detected_lon + 0.1, detected_lat + 0.1],
            "total_candidates": 0,
            "data_source": "⚠️ Invalid Location (Landmass Selected)"
        }

    # For a custom map-clicked point, replace the real detected polygon with a
    # placeholder box centered on the click -- there's no actual SAR segmentation
    # for an arbitrary point, so area_km2 must be recomputed for this box rather
    # than left as the original scene's (unrelated) detected area. Done after the
    # land check above so we don't bother building this for a rejected point.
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

    pad = cfg["bbox_padding_deg"]
    bbox = (
        min(detected_lon, origin["origin_lon"]) - pad,
        min(detected_lat, origin["origin_lat"]) - pad,
        max(detected_lon, origin["origin_lon"]) + pad,
        max(detected_lat, origin["origin_lat"]) + pad,
    )

    vessels = {}
    gfw_token = os.environ.get("GFW_API_TOKEN")
    used_live_ais = False
    if dataset == "live" and gfw_token:
        vessels = fetch_live_ais_api(gfw_token, bbox, provider="gfw")
        # GFW's /vessels/search only returns vessel identity records, not position
        # pings -- it can't actually answer "where was this vessel near this spill,"
        # so a non-empty result here still has nothing for the correlation pipeline
        # to use. Only count this as genuinely "live" if it produced usable pings.
        used_live_ais = any(v.get("pings") for v in vessels.values())

    used_simulated = False
    if not used_live_ais:
        if dataset == "live" or is_custom:
            vessels = generate_dynamic_vessel_tracks(detected_lat, detected_lon, detection_time)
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
        data_source_label = "🟢 Live API (ERA5 wind + live Global Fishing Watch AIS)"
    elif used_simulated:
        data_source_label = "🧪 Simulated shipping corridors (no live AIS feed reachable -- not real vessel data)"
    else:
        data_source_label = "📁 Curated scenario dataset (ERA5 wind + offline AIS)"

    result = {
        "spill": spill,
        "origin": origin,
        "wind": wind_data,
        "ranked": ranked,
        "tracks": tracks,
        "bbox": bbox,
        "total_candidates": total_candidates,
        "data_source": data_source_label,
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


@app.get("/api/debug/gfw-reachability")
def debug_gfw_reachability():
    """
    Temporary diagnostic: checks whether Global Fishing Watch's API is reachable
    from wherever this backend is actually deployed (Render), as opposed to from
    a developer's local network. Distinguishes a network-level failure (blocked/
    unreachable) from a successful connection that's merely unauthorized (401,
    which still proves the network path works). Not meant to stay in the API
    long-term -- remove once the reachability question is answered.
    """
    import time
    import requests

    url = "https://gateway.globalfishingwatch.org/v3/vessels/search"
    token = os.environ.get("GFW_API_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    result = {"url": url, "has_token": bool(token)}
    start = time.time()
    try:
        resp = requests.get(url, headers=headers, params={"query": "test", "datasets[0]": "public-global-vessel-identity:latest"}, timeout=10)
        result["reachable"] = True
        result["status_code"] = resp.status_code
        result["response_snippet"] = resp.text[:300]
    except requests.exceptions.SSLError as e:
        result["reachable"] = False
        result["failure_type"] = "SSLError"
        result["detail"] = str(e)[:300]
    except requests.exceptions.ConnectionError as e:
        result["reachable"] = False
        result["failure_type"] = "ConnectionError"
        result["detail"] = str(e)[:300]
    except requests.exceptions.Timeout as e:
        result["reachable"] = False
        result["failure_type"] = "Timeout"
        result["detail"] = str(e)[:300]
    except Exception as e:
        result["reachable"] = False
        result["failure_type"] = type(e).__name__
        result["detail"] = str(e)[:300]
    result["elapsed_seconds"] = round(time.time() - start, 2)
    return result


frontend_dir = os.path.join(HERE, "frontend")
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(frontend_dir, "index.html"))
