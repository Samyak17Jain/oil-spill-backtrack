"""
Spatiotemporal filter over ingested AIS tracks, around a spill event.

Two candidate pools are produced, because the "present in AIS near the spill"
pool and the "went AIS-dark near the spill" pool need different treatment:

  - present candidates: vessels with at least one ping inside the bbox+time
    window. These are the ones a naive nearest-neighbor match would find.
  - dark candidates: vessels whose last ping before an AIS gap sits close in
    space/time to the spill, and whose gap overlaps the spill window. A vessel
    that deliberately kills its transponder while discharging oil will *never*
    show up in the first pool -- it's the second pool that's supposed to catch
    the actual likely offender, which is the whole point of this problem
    statement (a ship that stays visible on AIS the whole time is much less
    likely to be the one illegally dumping).
"""
from datetime import timedelta

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geo_utils import haversine_km

DEFAULT_GAP_HOURS = 2.0  # a ping gap longer than this is treated as "went dark"
DEFAULT_DARK_PROXIMITY_KM = 60.0  # how close the last-seen-before-gap position must be


def in_bbox(lat, lon, bbox):
    lon_min, lat_min, lon_max, lat_max = bbox
    return lon_min <= lon <= lon_max and lat_min <= lat <= lat_max


def filter_present(vessels, bbox, spill_time, window_hours=24):
    """Vessels with >=1 ping inside bbox and within +/- window_hours of spill_time."""
    t_lo = spill_time - timedelta(hours=window_hours)
    t_hi = spill_time + timedelta(hours=window_hours)
    out = {}
    for mmsi, v in vessels.items():
        pings = [p for p in v["pings"] if t_lo <= p["t"] <= t_hi and in_bbox(p["lat"], p["lon"], bbox)]
        if pings:
            out[mmsi] = {"name": v["name"], "pings": pings}
    return out


def find_dark_candidates(
    vessels,
    spill_lat,
    spill_lon,
    spill_time,
    gap_hours=DEFAULT_GAP_HOURS,
    proximity_km=DEFAULT_DARK_PROXIMITY_KM,
    search_window_hours=36,
):
    """
    For every vessel, scan consecutive pings for a gap > gap_hours that overlaps
    [spill_time - search_window_hours, spill_time + search_window_hours]. If the
    last ping before that gap is within proximity_km of the spill, flag the
    vessel as a dark candidate and record the evidence.
    """
    t_lo = spill_time - timedelta(hours=search_window_hours)
    t_hi = spill_time + timedelta(hours=search_window_hours)

    candidates = {}
    for mmsi, v in vessels.items():
        pings = v["pings"]
        for i in range(len(pings) - 1):
            p_before, p_after = pings[i], pings[i + 1]
            gap = (p_after["t"] - p_before["t"]).total_seconds() / 3600.0
            if gap < gap_hours:
                continue
            gap_lo, gap_hi = p_before["t"], p_after["t"]
            if gap_hi < t_lo or gap_lo > t_hi:
                continue  # gap doesn't overlap the window we care about

            dist_km = haversine_km(spill_lat, spill_lon, p_before["lat"], p_before["lon"])
            if dist_km > proximity_km:
                continue

            overlaps_spill_time = gap_lo <= spill_time <= gap_hi
            candidates[mmsi] = {
                "name": v["name"],
                "last_seen_before_gap": p_before,
                "reappeared_after_gap": p_after,
                "gap_hours": round(gap, 2),
                "distance_last_seen_km": round(dist_km, 2),
                "gap_overlaps_spill_detection_time": overlaps_spill_time,
            }
            break  # one flagged gap per vessel is enough evidence

    return candidates
