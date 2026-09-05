"""
Per-vessel feature extraction for the scoring model. Produces one feature dict
per candidate, whether the vessel was matched via the "present in AIS" pool or
the "went dark near the spill" pool (ais_pipeline/filter.py).

Features (all raw, un-normalized -- scoring.py normalizes):
  - min_distance_km:      closest approach between the vessel and the
                           (drift-corrected) estimated spill origin
  - time_gap_hours:       time between that closest approach / last-seen ping
                           and the estimated origin time
  - course_alignment_deg: angular difference between the vessel's heading and
                           the bearing from the vessel to the origin at the
                           relevant ping (0 = heading straight at/away in a
                           way consistent with having been there; 180 = heading
                           the opposite way)
  - dwell_hours:          time spent within DWELL_RADIUS_KM of the origin
                           during the observed window (present vessels), or
                           the AIS-gap duration (dark vessels, as a proxy for
                           unaccounted time near the spill)
  - is_dark:              True if this candidate came from the dark-vessel pool
"""
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geo_utils import haversine_km, bearing_deg, angle_diff_deg

DWELL_RADIUS_KM = 20.0


def features_for_present_vessel(pings, origin_lat, origin_lon, origin_time):
    best = min(pings, key=lambda p: haversine_km(origin_lat, origin_lon, p["lat"], p["lon"]))
    min_dist = haversine_km(origin_lat, origin_lon, best["lat"], best["lon"])
    time_gap = abs((best["t"] - origin_time).total_seconds()) / 3600.0

    brg_to_origin = bearing_deg(best["lat"], best["lon"], origin_lat, origin_lon)
    course_alignment_deg = angle_diff_deg(best["cog"], brg_to_origin)

    dwell_hours = 0.0
    sorted_pings = sorted(pings, key=lambda p: p["t"])
    for i in range(len(sorted_pings) - 1):
        p = sorted_pings[i]
        if haversine_km(origin_lat, origin_lon, p["lat"], p["lon"]) <= DWELL_RADIUS_KM:
            dwell_hours += (sorted_pings[i + 1]["t"] - p["t"]).total_seconds() / 3600.0

    return {
        "min_distance_km": round(min_dist, 2),
        "time_gap_hours": round(time_gap, 2),
        "course_alignment_deg": round(course_alignment_deg, 1),
        "dwell_hours": round(dwell_hours, 2),
        "is_dark": False,
        "closest_ping": {"t": best["t"].isoformat(), "lat": best["lat"], "lon": best["lon"]},
    }


def features_for_dark_vessel(dark_info, origin_lat, origin_lon, origin_time):
    last = dark_info["last_seen_before_gap"]
    min_dist = haversine_km(origin_lat, origin_lon, last["lat"], last["lon"])
    time_gap = abs((last["t"] - origin_time).total_seconds()) / 3600.0

    brg_to_origin = bearing_deg(last["lat"], last["lon"], origin_lat, origin_lon)
    course_alignment_deg = angle_diff_deg(last["cog"], brg_to_origin)

    return {
        "min_distance_km": round(min_dist, 2),
        "time_gap_hours": round(time_gap, 2),
        "course_alignment_deg": round(course_alignment_deg, 1),
        "dwell_hours": round(dark_info["gap_hours"], 2),  # unaccounted-for time near the spill
        "is_dark": True,
        "gap_overlaps_spill_detection_time": dark_info["gap_overlaps_spill_detection_time"],
        "closest_ping": {"t": last["t"].isoformat(), "lat": last["lat"], "lon": last["lon"]},
    }


def build_candidate_features(present_vessels, dark_vessels, origin_lat, origin_lon, origin_time):
    """Merges both pools into one feature table, keyed by MMSI.

    If a vessel appears in both pools (has some present pings AND a flagged
    gap), the dark-vessel features take precedence since the gap is the more
    diagnostic signal.
    """
    out = {}
    for mmsi, v in present_vessels.items():
        out[mmsi] = {"name": v["name"], **features_for_present_vessel(v["pings"], origin_lat, origin_lon, origin_time)}

    for mmsi, info in dark_vessels.items():
        out[mmsi] = {"name": info["name"], **features_for_dark_vessel(info, origin_lat, origin_lon, origin_time)}

    return out
