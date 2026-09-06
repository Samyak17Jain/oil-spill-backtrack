"""
Backward drift correction: estimates where the spill *originated*, not
just where it was when SAR caught it.

Hydrodynamic Model:
    Total Drift Vector = Ocean Surface Current Vector (100% advection)
                       + Wind Drift Vector (3% wind speed, 15° Coriolis deflection)

Data Sources:
    - Wind: Copernicus C3S ERA5 Reanalysis (via Open-Meteo Archive API)
    - Ocean Currents: Open-Meteo Marine Weather API (no credentials required)
"""
import math
from datetime import timedelta

from geo_utils import bearing_deg

DRIFT_FACTOR = 0.03  # oil moves at ~3% of wind speed
DRIFT_ANGLE_OFFSET_DEG = 15  # deflection from wind direction (Coriolis + surface drag)


def dest_point(lat, lon, bearing_deg_, distance_km):
    R = 6371.0
    brng = math.radians(bearing_deg_)
    d_r = distance_km / R
    lat1 = math.radians(lat)
    lon1 = math.radians(lon)
    lat2 = math.asin(math.sin(lat1) * math.cos(d_r) + math.cos(lat1) * math.sin(d_r) * math.cos(brng))
    lon2 = lon1 + math.atan2(
        math.sin(brng) * math.sin(d_r) * math.cos(lat1), math.cos(d_r) - math.sin(lat1) * math.sin(lat2)
    )
    return math.degrees(lat2), math.degrees(lon2)


def estimate_origin(
    detected_lat,
    detected_lon,
    detection_time,
    wind_speed_kmh=None,
    wind_from_deg=None,
    hours_since_release=6.0,
    wind_data=None,
    current_data=None,
    use_marine_currents=True,
):
    """
    Backward-advects the detected centroid to an estimated release point/time
    using combined ocean current and wind drift vectors.
    """
    wind_source = "User-specified constant wind"
    if wind_data is not None:
        wind_speed_kmh = wind_data.get("mean_wind_speed_kmh", wind_speed_kmh)
        wind_from_deg = wind_data.get("mean_wind_from_deg", wind_from_deg)
        wind_source = wind_data.get("source", "ERA5 Reanalysis")

    if wind_speed_kmh is None:
        wind_speed_kmh = 20.0
    if wind_from_deg is None:
        wind_from_deg = 270.0

    # Optional live fetch for marine currents if not explicitly provided
    if current_data is None and use_marine_currents:
        try:
            from backtracking.currents import fetch_marine_currents
            current_data = fetch_marine_currents(
                detected_lat, detected_lon, detection_time, hours_prior=hours_since_release
            )
        except Exception as e:
            print(f"[drift.py] Could not fetch live marine currents: {e}")

    current_speed_kmh = 0.0
    current_to_deg = 0.0
    current_source = "None"
    if current_data is not None:
        current_speed_kmh = current_data.get("mean_current_speed_kmh", 0.0)
        current_to_deg = current_data.get("mean_current_to_deg", 0.0)
        current_source = current_data.get("source", "Open-Meteo Marine API")

    # 1. Wind component (vector towards flow)
    wind_to_deg = (wind_from_deg + 180) % 360
    deflected_wind_to = (wind_to_deg + DRIFT_ANGLE_OFFSET_DEG) % 360
    wind_drift_speed = wind_speed_kmh * DRIFT_FACTOR

    u_wind = wind_drift_speed * math.sin(math.radians(deflected_wind_to))
    v_wind = wind_drift_speed * math.cos(math.radians(deflected_wind_to))

    # 2. Ocean Current component (vector flow to)
    u_current = current_speed_kmh * math.sin(math.radians(current_to_deg))
    v_current = current_speed_kmh * math.cos(math.radians(current_to_deg))

    # 3. Combined net velocity vector (u=Easting, v=Northing)
    u_net = u_wind + u_current
    v_net = v_wind + v_current

    net_speed_kmh = math.sqrt(u_net**2 + v_net**2)
    if net_speed_kmh > 1e-6:
        net_to_deg = (math.degrees(math.atan2(u_net, v_net))) % 360
    else:
        net_to_deg = 0.0

    total_drift_km = net_speed_kmh * hours_since_release
    reverse_bearing = (net_to_deg + 180) % 360

    origin_lat, origin_lon = dest_point(detected_lat, detected_lon, reverse_bearing, total_drift_km)
    origin_time = detection_time - timedelta(hours=hours_since_release)

    return {
        "origin_lat": origin_lat,
        "origin_lon": origin_lon,
        "origin_time_utc": origin_time.isoformat(),
        "assumed_hours_since_release": hours_since_release,
        "assumed_wind_speed_kmh": round(wind_speed_kmh, 2),
        "assumed_wind_from_deg": round(wind_from_deg, 1),
        "assumed_current_speed_kmh": round(current_speed_kmh, 2),
        "assumed_current_to_deg": round(current_to_deg, 1),
        "combined_drift_speed_kmh": round(net_speed_kmh, 2),
        "wind_source": wind_source,
        "current_source": current_source,
        "wind_data": wind_data,
        "current_data": current_data,
        "estimated_drift_km": round(total_drift_km, 2),
        "method": f"Combined 2-component advection ({wind_source} + {current_source})",
    }


