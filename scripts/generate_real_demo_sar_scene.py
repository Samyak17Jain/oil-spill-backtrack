"""
Generates a synthetic SAR scene geolocated to the REAL AIS sample's bbox/time
(scripts/prepare_real_ais_sample.py), so the "real-data validation" scenario
has an internally-consistent spill polygon to correlate against real vessel
traffic.

SUPERSEDED for the live "real" dataset: scripts/download_real_sar.py now
downloads and commits an actual Sentinel-1 GRD scene (data/sar/real_scene.png
+ .json), which api/main.py's "real" scenario config uses instead of this
file's output. This generator is kept as a dependency-light (no Copernicus
account needed) fallback/reference -- e.g. for offline development, or if you
want a scene guaranteed to align exactly with scripts/prepare_real_ais_sample.py's
AIS extraction window without downloading anything.
"""
import json
import math
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAR_DIR = os.path.join(HERE, "data", "sar")
IMG_SIZE = 512

# Must match scripts/prepare_real_ais_sample.py
SPILL_LAT, SPILL_LON = 49.0654, -5.2530
DETECTION_TIME_ISO = "2017-03-18T10:00:00+00:00"
# Deliberately much tighter than the 3x3deg AIS-extraction bbox (prepare_real_ais_sample.py) --
# this only needs to be big enough to frame the spill polygon itself. The AIS correlation
# in run_pipeline_real_data_demo.py computes its own (also tight) search bbox around the
# drift-corrected origin independently, so this doesn't affect which vessels get matched.
# A wide bbox here with the same pixel-sized slick would inflate the segmented area into an
# implausible thousand-km2 blob purely from coarser degrees-per-pixel -- keeping this tight
# keeps the reported area physically plausible.
BBOX_PAD_DEG = 0.3

LON_MIN, LON_MAX = SPILL_LON - BBOX_PAD_DEG, SPILL_LON + BBOX_PAD_DEG
LAT_MIN, LAT_MAX = SPILL_LAT - BBOX_PAD_DEG, SPILL_LAT + BBOX_PAD_DEG


def lonlat_to_px(lon, lat):
    x = (lon - LON_MIN) / (LON_MAX - LON_MIN) * IMG_SIZE
    y = (LAT_MAX - lat) / (LAT_MAX - LAT_MIN) * IMG_SIZE
    return x, y


def make_scene():
    np.random.seed(7)
    base = np.random.rayleigh(scale=40, size=(IMG_SIZE, IMG_SIZE)).astype(np.float32)
    base = np.clip(base, 0, 255)

    cx, cy = lonlat_to_px(SPILL_LON, SPILL_LAT)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    angle = math.radians(30)
    dx = (xx - cx) * math.cos(angle) + (yy - cy) * math.sin(angle)
    dy = -(xx - cx) * math.sin(angle) + (yy - cy) * math.cos(angle)
    ellipse = (dx / 55) ** 2 + (dy / 16) ** 2
    slick_mask = ellipse < 1.0

    scene = base.copy()
    scene[slick_mask] *= 0.18
    scene = np.clip(scene, 0, 255).astype(np.uint8)

    os.makedirs(SAR_DIR, exist_ok=True)
    Image.fromarray(scene, mode="L").save(os.path.join(SAR_DIR, "real_demo_scene.png"))

    meta = {
        "bbox_lonlat": [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX],
        "width": IMG_SIZE,
        "height": IMG_SIZE,
        "acquisition_time_utc": DETECTION_TIME_ISO,
        "source": "SYNTHETIC scene (no real Sentinel-1 download available in this environment -- "
        "needs a Copernicus Data Space Ecosystem account). Geolocated to overlap the REAL AIS "
        "traffic in data/ais/real_ais_sample.csv (Ushant/Brittany coastal AIS, Mar 2017).",
        "note": f"Planted slick center for demo: lon={SPILL_LON}, lat={SPILL_LAT}",
    }
    with open(os.path.join(SAR_DIR, "real_demo_scene.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Wrote {SAR_DIR}/real_demo_scene.png + .json")


if __name__ == "__main__":
    make_scene()
