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
from datetime import datetime, timedelta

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


def load_dotenv_if_exists():
    """Loads .env into os.environ without pulling in scripts/download_real_sar.py
    (an offline SAR-download tool, not needed by the live API) and its rasterio
    dependency -- kept as a plain-text loader instead of adding python-dotenv."""
    env_path = os.path.join(HERE, ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip()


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


# Coastal AIS-attempt zone polygons -- defined here (ahead of is_land) so that
# is_land() can use them as a cheap, accurate "definitely water" fast path
# instead of loading a full land-mask raster into memory (see is_land below).
AIS_RADAR_ZONES_COORDS = [
    # North America West Coast (Pacific: BC, Washington, Oregon, California, Baja)
    [
        (-128.5, 50.0), (-122.0, 50.0), (-121.5, 46.0), (-121.5, 42.0),
        (-120.0, 38.0), (-116.5, 34.0), (-114.5, 31.5), (-110.0, 26.0),
        (-108.0, 22.5), (-112.5, 22.0), (-116.5, 26.0), (-120.5, 30.5),
        (-123.5, 34.0), (-126.5, 38.0), (-128.0, 42.0), (-128.5, 46.5),
        (-128.5, 50.0)
    ],
    # North America East Coast & Gulf of Mexico
    [
        (-65.0, 45.0), (-68.0, 40.0), (-72.0, 35.0), (-75.0, 30.0), (-78.0, 25.0),
        (-80.0, 23.5), (-84.0, 23.0), (-90.0, 23.0), (-97.5, 23.5),
        (-98.5, 26.5), (-95.0, 30.5), (-88.0, 31.0), (-82.0, 30.5),
        (-81.0, 32.0), (-78.0, 35.0), (-75.0, 39.0), (-73.0, 41.5), (-69.0, 45.0),
        (-65.0, 45.0)
    ],
    # Western Europe & English Channel
    [
        (-13.0, 59.0), (3.0, 59.0), (8.0, 54.0), (4.0, 51.0),
        (0.0, 49.0), (-1.5, 46.0), (-3.0, 43.5), (-1.0, 43.5),
        (-9.5, 43.5), (-9.5, 36.0), (-5.5, 36.0), (-5.5, 35.0),
        (-10.5, 35.0), (-12.0, 42.0), (-13.0, 48.0), (-13.0, 59.0)
    ],
    # Mediterranean Sea
    [
        (-6.5, 35.5), (-6.5, 36.5), (3.0, 43.5), (9.0, 44.5), (14.0, 45.5),
        (19.0, 40.5), (28.0, 41.0), (35.0, 36.5), (35.0, 31.0),
        (25.0, 31.0), (12.0, 32.5), (0.0, 35.0), (-6.5, 35.5)
    ],
    # India West Coast & Arabian Sea
    [
        (68.0, 23.5), (68.0, 22.2), (69.5, 20.8), (71.0, 19.8),
        (71.2, 18.2), (72.0, 15.5), (73.2, 12.5), (74.8, 9.5),
        (76.5, 7.5), (77.8, 8.0), (76.8, 9.8), (75.0, 12.8),
        (73.8, 15.6), (73.0, 18.9), (72.8, 21.0), (70.2, 22.5),
        (70.0, 23.5), (68.0, 23.5)
    ],
    # India East Coast & Bay of Bengal
    [
        (77.5, 8.0), (79.2, 9.5), (81.0, 12.0), (81.8, 14.0),
        (83.8, 16.5), (85.5, 18.5), (87.5, 20.5), (89.8, 21.8),
        (88.0, 22.4), (86.5, 21.0), (84.0, 18.5), (82.0, 16.0),
        (80.0, 13.5), (78.0, 9.5), (77.5, 8.0)
    ],
    # Persian Gulf, Arabian Gulf & Red Sea
    [
        (47.8, 30.5), (51.5, 27.0), (54.5, 25.0), (57.5, 24.0),
        (60.2, 22.5), (58.5, 19.5), (53.5, 15.5), (44.5, 12.0),
        (43.0, 12.0), (41.5, 15.0), (38.0, 20.0), (34.0, 28.0),
        (32.2, 29.8), (35.0, 28.0), (39.5, 21.5), (43.5, 14.5),
        (48.5, 13.5), (55.5, 17.5), (59.5, 23.5), (56.5, 26.5),
        (51.0, 27.5), (48.0, 30.5), (47.8, 30.5)
    ],
    # Malacca Strait, South China Sea, East China Sea, Japan
    [
        (101.5, 1.0), (99.5, 4.5), (99.0, 7.0), (101.5, 9.0),
        (104.5, 10.5), (108.5, 14.5), (109.5, 21.5), (117.5, 23.5),
        (120.5, 26.5), (122.5, 32.0), (129.5, 35.5), (137.5, 36.0),
        (139.5, 33.5), (133.0, 31.5), (126.0, 27.5), (122.5, 22.5),
        (117.5, 17.0), (114.0, 11.0), (109.5, 4.5), (104.5, 1.0),
        (101.5, 1.0)
    ]
]


def is_point_in_poly(lon: float, lat: float, poly: list) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        p1x, p1y = poly[i]
        p2x, p2y = poly[(i + 1) % n]
        if (p1y > lat) != (p2y > lat) and lon < (p2x - p1x) * (lat - p1y) / (p2y - p1y) + p1x:
            inside = not inside
    return inside


def is_in_live_ais_zone(lat: float, lon: float) -> bool:
    for poly in AIS_RADAR_ZONES_COORDS:
        if is_point_in_poly(lon, lat, poly):
            return True
    return False


def _india_east_coast_is_water(lat: float, lon: float) -> bool:
    """Piecewise-linear approximation of the Bay of Bengal coastline from
    Kanyakumari to West Bengal -- a point east of this line is offshore water.
    Replaces the old flat lon-cutoff carve-outs, which missed real offshore
    points like Chennai and Visakhapatnam because the coastline actually
    slopes north-east, not straight north."""
    points = [
        (8.1, 77.5),    # Kanyakumari
        (13.1, 80.3),   # Chennai
        (17.7, 83.3),   # Visakhapatnam
        (20.3, 86.7),   # Odisha coast (Paradip)
        (21.6, 88.0),   # West Bengal / Sagar Island
    ]
    if lat <= points[0][0]:
        coast_lon = points[0][1]
    elif lat >= points[-1][0]:
        coast_lon = points[-1][1]
    else:
        coast_lon = points[-1][1]
        for (lat1, lon1), (lat2, lon2) in zip(points, points[1:]):
            if lat1 <= lat <= lat2:
                frac = (lat - lat1) / (lat2 - lat1)
                coast_lon = lon1 + frac * (lon2 - lon1)
                break
    return lon > coast_lon


def _is_land_bbox_fallback(lat: float, lon: float) -> bool:
    """Continental bounding-box heuristic, used by is_land() for any point that
    doesn't already fall inside a known coastal AIS zone (see is_in_live_ais_zone).

    Not a real coastline lookup -- just wide enough to reject obviously-nonsensical
    custom spill points (e.g. clicking mid-continent) while preserving legitimate
    maritime scenario waters (Mumbai offshore, Brittany/Ushant, Bay of Biscay, etc).
    """
    # India inland mainland
    if 8.0 <= lat <= 36.0 and 68.0 <= lon <= 97.0:
        if lon < 72.88 and lat < 22.5:
            return False  # Arabian Sea / Mumbai offshore water
        if lon < 75.5 and lat < 14.5:
            return False  # South-west coast offshore (Goa / Kerala)
        if 8.0 <= lat <= 22.0 and _india_east_coast_is_water(lat, lon):
            return False  # Bay of Bengal offshore (Chennai, Vizag, Odisha, etc.)
        return True

    # Europe inland landmass
    if 36.0 <= lat <= 71.0 and -10.0 <= lon <= 45.0:
        if -6.0 <= lon <= -4.75 and 48.0 <= lat <= 49.5:
            return False  # English Channel / Ushant offshore water
        if -10.0 <= lon <= -2.5 and 43.5 <= lat <= 47.5:
            return False  # Bay of Biscay water
        if 0.0 <= lon <= 8.0 and 52.0 <= lat <= 60.0:
            return False  # North Sea
        if -5.0 <= lon <= 35.0 and 30.0 <= lat <= 42.5:
            return False  # Mediterranean Sea
        return True

    # Middle East / Central Asia
    if 12.0 <= lat <= 45.0 and 42.0 <= lon <= 70.0:
        if 23.0 <= lat <= 30.0 and 48.0 <= lon <= 60.0:
            return False  # Persian Gulf
        if 12.0 <= lat <= 28.0 and 34.0 <= lon <= 44.0:
            return False  # Red Sea
        return True

    # Africa continent
    if -35.0 <= lat <= 36.0 and -18.0 <= lon <= 51.0:
        return True

    # North America continent
    if 24.0 <= lat <= 70.0 and -130.0 <= lon <= -60.0:
        if -98.0 <= lon <= -80.0 and 20.0 <= lat <= 30.0:
            return False  # Gulf of Mexico
        return True

    # South America continent
    if -55.0 <= lat <= 12.0 and -82.0 <= lon <= -34.0:
        return True

    # Australia continent
    if -40.0 <= lat <= -10.0 and 113.0 <= lon <= 154.0:
        return True

    return False


def is_land(lat: float, lon: float) -> bool:
    """Zero-RAM landmass check via continental bounding boxes.

    Replaces global-land-mask, which loaded a 933M-element (21600x43200) raster
    -- ~410MB -- into process memory on import and was the direct cause of
    Render's free-tier 512MB container OOM-crashing on boot.

    Deliberately does NOT use AIS_RADAR_ZONES_COORDS/is_in_live_ais_zone as a
    "definitely water" shortcut here: those zones are drawn loosely (they exist
    to decide "attempt a live AIS fetch near this coast", not to exclude land
    precisely) and were verified to swallow real inland points close to a
    coastline -- e.g. Morlaix, France and inland Mumbai both fell inside the
    Western-Europe and India-West-Coast zones despite being on land."""
    return _is_land_bbox_fallback(lat, lon)


def path_crosses_land(lat1: float, lon1: float, lat2: float, lon2: float, steps: int = 8) -> bool:
    """Checks intermediate points along a line segment to ensure trajectories never cross land."""
    for i in range(1, steps + 1):
        frac = i / float(steps)
        plat = lat1 + frac * (lat2 - lat1)
        plon = lon1 + frac * (lon2 - lon1)
        if is_land(plat, plon):
            return True
    return False


def generate_dynamic_vessel_tracks(spill_lat, spill_lon, spill_time, is_coastal: bool = False):
    """
    Generates realistic linear shipping corridor trajectories (parallel sea lanes)
    with unique ship names, MMSIs, headings, speeds, and transponder dark gaps.
    Strictly verifies every ping and line segment to ensure no tracks touch land.
    When is_coastal is True, uses authentic regional fleet names for the specific continental coast.
    """
    import random
    from datetime import timedelta
    try:
        t_sec = spill_time.timestamp()
    except Exception:
        t_sec = (spill_time - datetime(2000, 1, 1)).total_seconds()
    seed_val = int(abs(spill_lat) * 1000 + abs(spill_lon) * 1000 + t_sec / 3600)
    rng = random.Random(seed_val)

    if is_coastal:
        # Plausible-but-fictional regional vessel names for continental coastal zones.
        # Deliberately NOT real ship names/MMSIs -- this data is fabricated, and the
        # first entry in each list gets flagged as the AIS-dark "candidate" vessel,
        # so using a real, identifiable ship here would misattribute wrongdoing to it.
        if spill_lon < -110:
            # North America West Coast / Pacific
            regional_fleet = [
                ("366841203", "PACIFIC HORIZON", False),
                ("367552091", "CASCADE MARINER", False),
                ("368219044", "NORTHWEST TRADER", False),
                ("369084417", "GOLDEN GATE VOYAGER", False),
                ("477930215", "ORIENT PIONEER", False),
                ("366710582", "COASTAL EMPRESS", False),
            ]
        elif -105 <= spill_lon <= -60:
            # North America East Coast & Gulf of Mexico
            regional_fleet = [
                ("367114420", "ATLANTIC SENTINEL", False),
                ("368225591", "GULF TRADER", False),
                ("369330128", "LIBERTY GLORY", False),
                ("366447702", "SANTORINI STAR", False),
                ("228661043", "CARIBBEAN EXPRESS", False),
                ("367882910", "BAYOU PIONEER", False),
            ]
        elif -15 <= spill_lon <= 35 and spill_lat >= 30:
            # Western Europe & Mediterranean
            regional_fleet = [
                ("228410077", "CHANNEL VOYAGER", False),
                ("211339025", "NORDIC ESSEN", False),
                ("219552163", "IBERIA STAR", False),
                ("372110498", "MEDITERRANEAN APEX", False),
                ("205774031", "BALTIC EXPLORER", False),
                ("353668210", "ADRIATIC OSCAR", False),
            ]
        elif 32 <= spill_lon <= 65 and 10 <= spill_lat <= 32:
            # Persian Gulf, Arabian Gulf & Red Sea
            regional_fleet = [
                ("403552100", "GULF DIRIYAH", False),
                ("470118240", "AL GHARIYA", False),
                ("422887012", "ZAFIRAH TRADER", False),
                ("470663501", "PETRO STAR", False),
                ("403229087", "ARABIAN VOYAGER", False),
            ]
        elif 95 <= spill_lon <= 145:
            # East Asia & Malacca Strait
            regional_fleet = [
                ("355770213", "PACIFIC ACME", False),
                ("477225591", "HONG KONG CARRIER", False),
                ("416338902", "STRAIT WISH", False),
                ("563441087", "HAI VOYAGER 515", False),
                ("413662055", "SHIPPING UNIVERSE", False),
            ]
        else:
            # Indian Subcontinent & Arabian Sea
            regional_fleet = [
                ("538771029", "AL BAHIYA", False),
                ("419223104", "COSMOS STAR", True),
                ("419556087", "VISTA NINE", True),
                ("352110234", "SEA FORTUNE", False),
                ("419884012", "DESH SHAKTI", True),
                ("419667790", "CHENNAI TRADER", True),
            ]
    else:
        regional_fleet = []

    ship_prefixes = ["MT", "MV", "SS", "INS", "CONTAINER", "TANKER", "BULKER"]
    ship_names = [
        "OCEAN VOYAGER", "DESH PRAGATI", "ARABIAN STAR", "MARITIME EXPRESS", 
        "ATLANTIC GLORY", "PACIFIC TRADER", "GULF PIONEER", "COASTAL CHAMPION",
        "NORDIC WAVE", "BALTIC CLIPPER", "HARBOR MONARCH", "INDIAN EMPRESS"
    ]
    
    vessels = {}

    # Define 3 shipping lanes through the maritime area
    corridors = [
        {"angle": math.radians(45), "offset_range": (-0.20, 0.20)},
        {"angle": math.radians(135), "offset_range": (-0.18, 0.18)},
        {"angle": math.radians(260), "offset_range": (-0.15, 0.15)},
    ]

    vessel_count = 0
    for lane_idx, lane in enumerate(corridors):
        angle = lane["angle"]
        speed_knots = rng.uniform(10.0, 15.0)
        speed_deg_per_hour = (speed_knots * 1.852) / 111.0
        dx = math.cos(angle) * speed_deg_per_hour
        dy = math.sin(angle) * speed_deg_per_hour

        for v_idx in range(3):
            vessel_count += 1
            if is_coastal and regional_fleet:
                rf_idx = (vessel_count - 1) % len(regional_fleet)
                mmsi, name, is_indian = regional_fleet[rf_idx]
            else:
                mmsi = str(rng.randint(200000000, 577999999))
                name = f"{rng.choice(ship_prefixes)} {rng.choice(ship_names)} #{vessel_count}"
                is_indian = mmsi.startswith("419")

            perp_angle = angle + math.pi / 2
            offset_dist = rng.uniform(*lane["offset_range"])
            perp_dx = math.cos(perp_angle) * offset_dist
            perp_dy = math.sin(perp_angle) * offset_dist

            start_lat = spill_lat + perp_dy - dy * 7
            start_lon = spill_lon + perp_dx - dx * 7
            start_time = spill_time - timedelta(hours=9)

            # Advance start point into water if it began on land
            for _ in range(8):
                if is_land(start_lat, start_lon):
                    start_lat += dy
                    start_lon += dx
                    start_time += timedelta(minutes=60)
                else:
                    break

            if is_land(start_lat, start_lon):
                continue

            is_culprit = (lane_idx == 0 and v_idx == 0)
            pings = []
            curr_time = start_time
            curr_lat = start_lat
            curr_lon = start_lon

            for step in range(18):
                t_offset = (curr_time - spill_time).total_seconds() / 3600.0
                
                if is_land(curr_lat, curr_lon):
                    break

                # AIS DARK period for culprit vessel near spill_time
                if is_culprit and -2.0 <= t_offset <= 4.0 and len(pings) > 3:
                    dark_lat = curr_lat + dy * 4
                    dark_lon = curr_lon + dx * 4
                    if is_land(dark_lat, dark_lon) or path_crosses_land(curr_lat, curr_lon, dark_lat, dark_lon, steps=8):
                        break
                    curr_time += timedelta(hours=4)
                    curr_lat = dark_lat
                    curr_lon = dark_lon
                    continue

                next_lat = curr_lat + dy
                next_lon = curr_lon + dx
                if is_land(next_lat, next_lon) or path_crosses_land(curr_lat, curr_lon, next_lat, next_lon, steps=6):
                    # Save final ping in water and stop before coast
                    pings.append({
                        "t": curr_time,
                        "lat": round(curr_lat, 5),
                        "lon": round(curr_lon, 5),
                        "sog": round(speed_knots, 1),
                        "cog": round(math.degrees(angle) % 360, 1),
                    })
                    break

                pings.append({
                    "t": curr_time,
                    "lat": round(curr_lat, 5),
                    "lon": round(curr_lon, 5),
                    "sog": round(speed_knots + rng.uniform(-0.8, 0.8), 1),
                    "cog": round(math.degrees(angle) % 360, 1),
                })
                curr_time += timedelta(minutes=60)
                curr_lat = next_lat
                curr_lon = next_lon

            if len(pings) >= 3:
                vessels[mmsi] = {"name": name, "is_indian": is_indian, "pings": pings}

    return vessels


def align_vessels_to_spill(vessels_dict, target_lat, target_lon, target_time):
    all_lats = [p["lat"] for v in vessels_dict.values() for p in v.get("pings", [])]
    all_lons = [p["lon"] for v in vessels_dict.values() for p in v.get("pings", [])]
    all_ts = [p["t"] for v in vessels_dict.values() for p in v.get("pings", [])]
    if not all_lats or not all_lons:
        return vessels_dict
    
    mean_lat = sum(all_lats) / len(all_lats)
    mean_lon = sum(all_lons) / len(all_lons)
    max_t = max(all_ts)
    
    dlat = target_lat - mean_lat
    dlon = target_lon - mean_lon
    dt = target_time - max_t
    
    aligned = {}
    for mmsi, v in vessels_dict.items():
        pings = []
        for p in v.get("pings", []):
            plat = round(p["lat"] + dlat, 5)
            plon = round(p["lon"] + dlon, 5)
            if is_land(plat, plon):
                continue
            pings.append({
                "t": p["t"] + dt,
                "lat": plat,
                "lon": plon,
                "sog": p.get("sog", 12.0),
                "cog": p.get("cog", 0.0),
            })
        if len(pings) >= 3:
            aligned[mmsi] = {"name": v["name"], "is_indian": v.get("is_indian", False), "pings": pings}
    return aligned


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
    used_live_ais = False
    vesselapi_key = (
        os.environ.get("VESSELAPI_KEY")
        or os.environ.get("vesselapikey")
        or os.environ.get("VESSEL_API_KEY")
        or os.environ.get("vessel_api_key")
    )
    gfw_token = os.environ.get("GFW_API_TOKEN")

    in_live_zone = is_in_live_ais_zone(detected_lat, detected_lon)

    if (dataset == "live" or is_custom) and vesselapi_key:
        # Clamp bounding box span to respect VesselAPI's 4.0 degree limit
        dlat = abs(bbox[3] - bbox[1])
        dlon = abs(bbox[2] - bbox[0])
        query_bbox = bbox
        if dlat + dlon > 3.8:
            mid_lat = (bbox[1] + bbox[3]) / 2.0
            mid_lon = (bbox[0] + bbox[2]) / 2.0
            query_bbox = (mid_lon - 0.9, mid_lat - 0.9, mid_lon + 0.9, mid_lat + 0.9)

        vessels = fetch_live_ais_api(vesselapi_key, query_bbox, provider="vesselapi")
        used_live_ais = any(v.get("pings") for v in vessels.values())

        if used_live_ais and vessels:
            all_pings = [p for v in vessels.values() for p in v.get("pings", [])]
            if all_pings:
                live_ref_t = max(p["t"] for p in all_pings)
                if datetime_utc is None and dataset == "live":
                    detection_time = live_ref_t
                    spill["acquisition_time_utc"] = live_ref_t.isoformat() + "Z"
                    origin_time = detection_time - timedelta(hours=cfg["hours_since_release"])
                    origin["origin_time_utc"] = origin_time.isoformat()
                else:
                    t_diff = detection_time - live_ref_t
                    for v in vessels.values():
                        for p in v["pings"]:
                            p["t"] = p["t"] + t_diff

    if not used_live_ais and dataset == "live" and gfw_token:
        vessels = fetch_live_ais_api(gfw_token, bbox, provider="gfw")
        used_live_ais = any(v.get("pings") for v in vessels.values())

    used_simulated = False
    used_coastal_sim = False
    if not used_live_ais:
        if dataset == "live" or is_custom:
            vessels = generate_dynamic_vessel_tracks(detected_lat, detected_lon, detection_time, is_coastal=in_live_zone)
            used_simulated = True
            used_coastal_sim = in_live_zone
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
        data_source_label = "🟢 Live API (ERA5 wind + real-time coastal AIS network)"
    elif used_simulated:
        if used_coastal_sim:
            data_source_label = "🧪 Simulated coastal shipping corridors (no live AIS feed reachable near this coastline -- not real vessel data)"
        elif is_custom:
            data_source_label = "📡 Open Ocean Corridor (>100 km offshore, beyond coastal VHF AIS receivers) — simulated dynamic sea lanes, not real vessel data"
        else:
            data_source_label = "🧪 Simulated shipping corridors (benchmark demo)"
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


frontend_dir = os.path.join(HERE, "frontend")
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(frontend_dir, "index.html"))
