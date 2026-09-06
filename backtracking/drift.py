"""
Simple backward drift correction: estimates where the spill *originated*, not
just where it was when SAR happened to catch it.

Why this matters (this is the actual "backtracking" in the pitch, not just
nearest-neighbor matching): Sentinel-1 revisits a given spot every 6-12 days,
so a slick can drift for hours before it's detected. Matching vessel positions
against the *detected* centroid instead of the *origin* systematically biases
the correlation downwind and can miss the real source vessel.

Model used: oil drifts at roughly 3% of wind speed, deflected ~15 degrees from
the wind direction (a standard simplified rule of thumb in oil-spill-response
literature, e.g. used by NOAA's GNOME/ADIOS as a first-order estimate before
full current+wind advection). We only need wind here since it's the dominant
term at these short timescales; ocean-current advection (needs OSCAR/HYCOM
data) is noted as the natural next refinement, not included in this MVP.
"""
from datetime import timedelta

from geo_utils import bearing_deg

DRIFT_FACTOR = 0.03  # oil moves at ~3% of wind speed
DRIFT_ANGLE_OFFSET_DEG = 15  # deflection from wind direction (Coriolis + surface effects)


def dest_point(lat, lon, bearing_deg_, distance_km):
    import math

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
):
    """
    Backward-advects the detected centroid to an estimated release point/time.

    wind_from_deg: meteorological convention (direction wind is blowing FROM).
    Oil moves in the direction the wind blows TO, i.e. wind_from_deg + 180.
    We invert that to walk backward from the detection point to the origin.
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

    wind_to_deg = (wind_from_deg + 180) % 360
    drift_speed_kmh = wind_speed_kmh * DRIFT_FACTOR
    total_drift_km = drift_speed_kmh * hours_since_release

    # Backward: origin is `total_drift_km` in the opposite direction of drift travel.
    deflected_to_deg = (wind_to_deg + DRIFT_ANGLE_OFFSET_DEG) % 360
    reverse_bearing = (deflected_to_deg + 180) % 360

    origin_lat, origin_lon = dest_point(detected_lat, detected_lon, reverse_bearing, total_drift_km)
    origin_time = detection_time - timedelta(hours=hours_since_release)

    return {
        "origin_lat": origin_lat,
        "origin_lon": origin_lon,
        "origin_time_utc": origin_time.isoformat(),
        "assumed_hours_since_release": hours_since_release,
        "assumed_wind_speed_kmh": round(wind_speed_kmh, 2),
        "assumed_wind_from_deg": round(wind_from_deg, 1),
        "wind_source": wind_source,
        "wind_data": wind_data,
        "estimated_drift_km": round(total_drift_km, 2),
        "method": f"backward advection ({wind_source}, 3% wind-drift rule, 15deg deflection); "
        "ocean-current advection via OSCAR/HYCOM is future work",
    }

