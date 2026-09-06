"""
Open-Meteo Marine Weather API Client for Ocean Current Data.

Fetches ocean current velocity (km/h) and direction (degrees flow-to)
for surface hydrodynamic drift modeling.

Supports:
1. Open-Meteo Marine Weather API (no credentials required).
2. Proxy historical year fallback for scene dates in the future / synthetic demos.
3. Local file caching in data/weather_cache/ for offline execution.
4. Robust fallback defaults if offline.
"""
import hashlib
import json
import math
import os
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, Optional

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(HERE, "data", "weather_cache")


def ensure_cache_dir():
    os.makedirs(CACHE_DIR, exist_ok=True)


def get_cache_path(lat: float, lon: float, start_dt: datetime, end_dt: datetime) -> str:
    key = f"currents_{lat:.3f}_{lon:.3f}_{start_dt.isoformat()}_{end_dt.isoformat()}"
    digest = hashlib.md5(key.encode()).hexdigest()[:10]
    filename = f"marine_{lat:.2f}_{lon:.2f}_{start_dt.strftime('%Y%m%d%H')}_{end_dt.strftime('%Y%m%d%H')}_{digest}.json"
    return os.path.join(CACHE_DIR, filename)


def vector_average_currents(speeds_kmh, directions_to_deg):
    """
    Computes vector average of ocean current samples.
    speeds_kmh: list of current speeds in km/h
    directions_to_deg: list of ocean current directions in degrees (flow TO)
    """
    if not speeds_kmh or not directions_to_deg:
        return 0.0, 0.0

    u_sum = 0.0
    v_sum = 0.0
    n = len(speeds_kmh)

    for s, d in zip(speeds_kmh, directions_to_deg):
        rad = math.radians(d)
        # u is easting (+sin), v is northing (+cos) for direction flow TO
        u_sum += s * math.sin(rad)
        v_sum += s * math.cos(rad)

    u_mean = u_sum / n
    v_mean = v_sum / n

    mean_speed = math.sqrt(u_mean ** 2 + v_mean ** 2)
    mean_dir_to = (math.degrees(math.atan2(u_mean, v_mean))) % 360

    return round(mean_speed, 2), round(mean_dir_to, 1)


def fetch_open_meteo_currents(lat: float, lon: float, start_dt: datetime, end_dt: datetime) -> Optional[Dict[str, Any]]:
    """
    Queries Open-Meteo Marine Weather API for ocean current velocity and direction.
    """
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    proxy_year = None
    query_start = start_dt
    query_end = end_dt

    if end_dt > (now - timedelta(days=2)):
        proxy_year = 2023
        try:
            query_start = start_dt.replace(year=proxy_year)
            query_end = end_dt.replace(year=proxy_year)
        except ValueError:
            query_start = start_dt.replace(year=proxy_year, day=28)
            query_end = end_dt.replace(year=proxy_year, day=28)

    base_url = "https://marine-api.open-meteo.com/v1/marine"
    start_date = query_start.strftime("%Y-%m-%d")
    end_date = query_end.strftime("%Y-%m-%d")

    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "ocean_current_velocity,ocean_current_direction",
    }
    url = f"{base_url}?{urllib.parse.urlencode(params)}"

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "OilSpillBacktracking/1.0 (Open-Meteo Marine Client)"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        if resp.status == 200:
            data = json.loads(resp.read().decode("utf-8"))
            if proxy_year:
                data["proxy_year"] = proxy_year
            return data
    return None


def fetch_marine_currents(
    lat: float,
    lon: float,
    detection_time: datetime,
    hours_prior: float = 6.0,
    fallback_speed_kmh: float = 0.8,
    fallback_to_deg: float = 180.0,
) -> Dict[str, Any]:
    """
    Retrieves ocean surface current velocity for [detection_time - hours_prior, detection_time].
    Returns vector-averaged current speed (km/h), direction (deg flow to), and metadata.
    """
    ensure_cache_dir()

    if detection_time.tzinfo is not None:
        detection_time = detection_time.astimezone(timezone.utc).replace(tzinfo=None)

    start_time = detection_time - timedelta(hours=hours_prior)
    cache_file = get_cache_path(lat, lon, start_time, detection_time)

    # 1. Check cache
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r") as f:
                cached_data = json.load(f)
                cached_data["cached"] = True
                return cached_data
        except Exception:
            pass

    # 2. Query live Open-Meteo Marine API
    raw_data = None
    source_label = "Open-Meteo Marine Weather API (Ocean Currents)"
    try:
        raw_data = fetch_open_meteo_currents(lat, lon, start_time, detection_time)
    except Exception as e:
        print(f"[currents.py] Warning: Could not reach live Open-Meteo Marine API: {e}. Using fallback/cached values.")

    if raw_data and "hourly" in raw_data:
        proxy_year = raw_data.get("proxy_year")
        if proxy_year:
            source_label = f"Open-Meteo Marine API ({proxy_year} seasonal proxy for future scene date)"
            try:
                eff_start = start_time.replace(year=proxy_year)
                eff_end = detection_time.replace(year=proxy_year)
            except ValueError:
                eff_start = start_time.replace(year=proxy_year, day=28)
                eff_end = detection_time.replace(year=proxy_year, day=28)
        else:
            eff_start = start_time
            eff_end = detection_time

        hourly = raw_data["hourly"]
        times = hourly.get("time", [])
        speeds = hourly.get("ocean_current_velocity", [])
        dirs = hourly.get("ocean_current_direction", [])

        window_speeds = []
        window_dirs = []
        window_samples = []

        for t_str, s, d in zip(times, speeds, dirs):
            try:
                t = datetime.fromisoformat(t_str)
                if eff_start <= t <= eff_end:
                    if s is not None and d is not None:
                        window_speeds.append(float(s))
                        window_dirs.append(float(d))
                        window_samples.append({"time": t_str, "current_speed_kmh": s, "current_to_deg": d})
            except Exception:
                continue

        if window_speeds:
            mean_speed, mean_dir_to = vector_average_currents(window_speeds, window_dirs)
            result = {
                "source": source_label,
                "lat": round(lat, 4),
                "lon": round(lon, 4),
                "detection_time_utc": detection_time.isoformat(),
                "hours_prior": hours_prior,
                "mean_current_speed_kmh": mean_speed,
                "mean_current_to_deg": mean_dir_to,
                "samples_count": len(window_samples),
                "hourly_samples": window_samples,
                "cached": False,
            }
            try:
                with open(cache_file, "w") as f:
                    json.dump(result, f, indent=2)
            except Exception as e:
                print(f"[currents.py] Could not save cache: {e}")
            return result

    # 3. Fallback
    return {
        "source": "Fallback default (offline or unreached Marine API)",
        "lat": round(lat, 4),
        "lon": round(lon, 4),
        "detection_time_utc": detection_time.isoformat(),
        "hours_prior": hours_prior,
        "mean_current_speed_kmh": fallback_speed_kmh,
        "mean_current_to_deg": fallback_to_deg,
        "samples_count": 0,
        "hourly_samples": [],
        "cached": False,
    }
