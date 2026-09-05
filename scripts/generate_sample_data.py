"""
Generates a synthetic demo scenario so the rest of the pipeline can run end-to-end
without needing a live Copernicus/AIS account:

  - data/sar/sample_scene.png   a synthetic SAR-like grayscale scene with a dark
                                  slick blob (oil dampens capillary waves -> low
                                  backscatter -> dark in SAR) plus speckle noise,
                                  and a .json sidecar giving the geotransform
                                  (pixel -> lat/lon) and acquisition timestamp.
  - data/ais/sample_ais.csv     AIS pings for several vessels around the scene's
                                  time/area, including one "culprit" vessel that
                                  goes AIS-dark (transponder off) during the spill
                                  window and a decoy vessel that stays nearby but
                                  never goes dark (so the demo can show the
                                  scoring model correctly ranking the dark vessel
                                  above the merely-nearby one).

Ground truth is documented inline so the pitch can say "here is the vessel we
planted as the culprit, here is what the pipeline recovered."
"""
import csv
import json
import math
import os
import random
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image

random.seed(42)
np.random.seed(42)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAR_DIR = os.path.join(HERE, "data", "sar")
AIS_DIR = os.path.join(HERE, "data", "ais")

# Scene: patch of the Arabian Sea off Mumbai. Bounding box in (lon, lat).
LON_MIN, LON_MAX = 72.55, 72.95
LAT_MIN, LAT_MAX = 18.75, 19.05
IMG_SIZE = 512

# Spill detected in this synthetic Sentinel-1 pass.
SPILL_DETECTION_TIME = datetime(2026, 8, 20, 1, 30, 0, tzinfo=timezone.utc)  # SAR pass time
SPILL_CENTER_LON, SPILL_CENTER_LAT = 72.74, 18.87


def lonlat_to_px(lon, lat):
    x = (lon - LON_MIN) / (LON_MAX - LON_MIN) * IMG_SIZE
    y = (LAT_MAX - lat) / (LAT_MAX - LAT_MIN) * IMG_SIZE
    return x, y


def make_sar_scene():
    # Base sea backscatter with speckle (Rayleigh-ish noise typical of SAR).
    base = np.random.rayleigh(scale=40, size=(IMG_SIZE, IMG_SIZE)).astype(np.float32)
    base = np.clip(base, 0, 255)

    # Slick: elongated dark blob (already drifted/smeared by wind+current since release).
    cx, cy = lonlat_to_px(SPILL_CENTER_LON, SPILL_CENTER_LAT)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    # Ellipse elongated along the drift direction (roughly SW-NE).
    angle = math.radians(40)
    dx = (xx - cx) * math.cos(angle) + (yy - cy) * math.sin(angle)
    dy = -(xx - cx) * math.sin(angle) + (yy - cy) * math.cos(angle)
    ellipse = (dx / 70) ** 2 + (dy / 22) ** 2
    slick_mask = ellipse < 1.0

    scene = base.copy()
    scene[slick_mask] *= 0.18  # strong backscatter dampening under the slick
    scene = np.clip(scene, 0, 255).astype(np.uint8)

    os.makedirs(SAR_DIR, exist_ok=True)
    Image.fromarray(scene, mode="L").save(os.path.join(SAR_DIR, "sample_scene.png"))

    meta = {
        "bbox_lonlat": [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX],
        "width": IMG_SIZE,
        "height": IMG_SIZE,
        "acquisition_time_utc": SPILL_DETECTION_TIME.isoformat(),
        "source": "SYNTHETIC (stand-in for Sentinel-1 GRD, Copernicus Data Space Ecosystem)",
        "note": "Ground-truth slick center for demo scoring: "
        f"lon={SPILL_CENTER_LON}, lat={SPILL_CENTER_LAT}",
    }
    with open(os.path.join(SAR_DIR, "sample_scene.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Wrote {SAR_DIR}/sample_scene.png + .json")


def dest_point(lon, lat, bearing_deg, distance_km):
    """Move (lon,lat) by distance_km along bearing_deg. Small-distance flat approx."""
    R = 6371.0
    brng = math.radians(bearing_deg)
    d_over_r = distance_km / R
    lat1 = math.radians(lat)
    lon1 = math.radians(lon)
    lat2 = math.asin(
        math.sin(lat1) * math.cos(d_over_r) + math.cos(lat1) * math.sin(d_over_r) * math.cos(brng)
    )
    lon2 = lon1 + math.atan2(
        math.sin(brng) * math.sin(d_over_r) * math.cos(lat1),
        math.cos(d_over_r) - math.sin(lat1) * math.sin(lat2),
    )
    return math.degrees(lon2), math.degrees(lat2)


def make_ais(rows, mmsi, name, start_t, points):
    """points: list of (hours_offset_from_start, lon, lat, sog_knots, cog_deg)"""
    for h, lon, lat, sog, cog in points:
        t = start_t + timedelta(hours=h)
        rows.append(
            {
                "MMSI": mmsi,
                "VesselName": name,
                "BaseDateTime": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "LAT": round(lat, 5),
                "LON": round(lon, 5),
                "SOG": sog,
                "COG": cog,
            }
        )


def make_ais_data():
    # All "h" offsets below are hours relative to SPILL_DETECTION_TIME directly
    # (negative = before detection, positive = after), so the scenario timing
    # in the comments matches the actual ping timestamps written to the CSV.
    rows = []

    # --- Vessel A: THE CULPRIT (ground truth) ---
    # Approaches the future spill site (pings spaced 1.5h apart, i.e. under the
    # dark-gap threshold, so nothing before the real gap gets misflagged), then
    # goes AIS-dark ~5.5h before detection (transponder switched off while
    # discharging), reappears ~3h after detection further away on an evasive
    # course.
    lon0, lat0 = dest_point(SPILL_CENTER_LON, SPILL_CENTER_LAT, bearing_deg=250, distance_km=60)
    pts = []
    approach_hours = np.arange(-24, -5.51, 1.5)
    for h in approach_hours:
        frac = (h - approach_hours[0]) / (approach_hours[-1] - approach_hours[0])
        lon = lon0 + frac * (SPILL_CENTER_LON - lon0) * 0.85
        lat = lat0 + frac * (SPILL_CENTER_LAT - lat0) * 0.85
        pts.append((h, lon, lat, 11.5, 68))
    # Last ping before going dark: close to the spill site, ~5.5h before detection.
    last_lon, last_lat = dest_point(SPILL_CENTER_LON, SPILL_CENTER_LAT, bearing_deg=245, distance_km=9)
    pts.append((-5.5, last_lon, last_lat, 9.0, 70))
    # -- AIS GAP from -5.5h to +3h (8.5 hours dark), overlapping spill detection time --
    reappear_lon, reappear_lat = dest_point(SPILL_CENTER_LON, SPILL_CENTER_LAT, bearing_deg=200, distance_km=45)
    pts.append((3.0, reappear_lon, reappear_lat, 14.0, 205))
    pts.append((6.0, *dest_point(reappear_lon, reappear_lat, 205, 20), 14.5, 207))
    make_ais(rows, mmsi=419123456, name="MV KAVERI STAR", start_t=SPILL_DETECTION_TIME, points=pts)

    # --- Vessel B: DECOY -- passes near the spill but AIS stays on throughout ---
    # Should score low on "dark vessel" signal despite reasonable proximity, so the
    # demo shows the model isn't just "nearest ship wins".
    lon0, lat0 = dest_point(SPILL_CENTER_LON, SPILL_CENTER_LAT, bearing_deg=10, distance_km=70)
    lon1, lat1 = dest_point(SPILL_CENTER_LON, SPILL_CENTER_LAT, bearing_deg=190, distance_km=70)
    pts = []
    for h in np.arange(-6, 6.01, 1.0):
        frac = (h + 6) / 12
        lon = lon0 + frac * (lon1 - lon0)
        lat = lat0 + frac * (lat1 - lat0)
        pts.append((h, lon, lat, 16.0, 190))
    make_ais(rows, mmsi=419987654, name="MV BLUE HORIZON", start_t=SPILL_DETECTION_TIME, points=pts)

    # --- Vessel C: unrelated background traffic, far away, filtered out spatially ---
    lon0, lat0 = 73.3, 19.2
    pts = [(h, lon0 + 0.01 * h, lat0 - 0.005 * h, 12.0, 150) for h in np.arange(-10, 10.01, 2)]
    make_ais(rows, mmsi=419111222, name="MV COASTAL DUCHESS", start_t=SPILL_DETECTION_TIME, points=pts)

    # --- Vessel D: anchored far outside the bbox+time window entirely ---
    pts = [(h, 74.0, 18.5, 0.2, 0) for h in np.arange(-2, 2.01, 1)]
    make_ais(rows, mmsi=419333444, name="MV STATIC PORT", start_t=SPILL_DETECTION_TIME, points=pts)

    os.makedirs(AIS_DIR, exist_ok=True)
    out_path = os.path.join(AIS_DIR, "sample_ais.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["MMSI", "VesselName", "BaseDateTime", "LAT", "LON", "SOG", "COG"])
        writer.writeheader()
        rows.sort(key=lambda r: (r["MMSI"], r["BaseDateTime"]))
        writer.writerows(rows)

    print(f"Wrote {out_path} ({len(rows)} AIS pings, 4 vessels)")
    print("Ground truth: culprit MMSI=419123456 (MV KAVERI STAR), dark from t-5.5h to t+3h around spill detection")


if __name__ == "__main__":
    make_sar_scene()
    make_ais_data()
