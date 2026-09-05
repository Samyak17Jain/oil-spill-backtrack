"""
Same pipeline as run_pipeline_demo.py, run against the REAL AIS sample
(data/ais/real_ais_sample.csv, real Ushant/Brittany vessel traffic -- see
scripts/prepare_real_ais_sample.py) instead of the fully-synthetic one.

There's no planted ground-truth culprit here (it's real data, not a scripted
scenario), so this doesn't print a PASS/FAIL verdict -- it's here to show the
ingest/filter/correlation/scoring code running unmodified against real-world
AIS messiness (295 real vessels, real speeds/courses/timestamps) rather than
data shaped to fit the code.

HONEST CAVEAT (found by actually running this, not assumed up front): one
vessel here (MMSI 228315700) does get flagged by the dark-vessel detector with
a ~30h gap. Checked against its full unfiltered track history, this vessel
transits this exact zone for ~8h every 1.5-3 days, all year -- almost
certainly a scheduled ferry or coaster on a fixed route, not an oil-discharge
evasion. The "gap" is an artifact of this scenario's data extraction (we sliced
out a fixed 3x3deg / 24h window from the source dataset), which caught the
tail of one scheduled transit and the head of the next as if they were one
vessel going dark. A real deployment would need continuous, wide-area AIS
coverage plus voyage-pattern awareness (e.g. recognizing a vessel's normal
recurring route) to tell "this ship always leaves range here on schedule"
apart from a genuine anomalous gap -- ais_pipeline/filter.py's gap detector
alone isn't sufficient without that context. Worth stating plainly in a pitch
if asked how the dark-vessel signal avoids false positives.
"""
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from segmentation.infer import detect_spill
from ais_pipeline.ingest import load_ais_csv
from ais_pipeline.filter import filter_present, find_dark_candidates
from backtracking.drift import estimate_origin
from backtracking.wind import fetch_era5_wind
from backtracking.features import build_candidate_features
from backtracking.scoring import rank_candidates

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ASSUMED_WIND_SPEED_KMH = 18.0
ASSUMED_WIND_FROM_DEG = 250.0
ASSUMED_HOURS_SINCE_RELEASE = 6.0

SEARCH_BBOX_PADDING_DEG = 0.35  # tighter than the synthetic demo: real traffic is dense
TIME_WINDOW_HOURS = 8


def main():
    spill = detect_spill(
        os.path.join(HERE, "data", "sar", "real_demo_scene.png"),
        os.path.join(HERE, "data", "sar", "real_demo_scene.json"),
    )
    detected_lat = spill["centroid"]["lat"]
    detected_lon = spill["centroid"]["lon"]
    detection_time = datetime.fromisoformat(spill["acquisition_time_utc"]).replace(tzinfo=None)

    wind_data = fetch_era5_wind(
        detected_lat,
        detected_lon,
        detection_time,
        hours_prior=ASSUMED_HOURS_SINCE_RELEASE,
        fallback_speed_kmh=ASSUMED_WIND_SPEED_KMH,
        fallback_from_deg=ASSUMED_WIND_FROM_DEG,
    )

    origin = estimate_origin(
        detected_lat,
        detected_lon,
        detection_time,
        hours_since_release=ASSUMED_HOURS_SINCE_RELEASE,
        wind_data=wind_data,
    )
    origin_time = datetime.fromisoformat(origin["origin_time_utc"])
    print("REAL-DATA VALIDATION RUN (Ushant/Brittany AIS, Mar 2017)")
    print("Detected spill centroid:", detected_lat, detected_lon, "at", detection_time)
    print("Drift-corrected estimated origin:", origin["origin_lat"], origin["origin_lon"], "at", origin_time)
    print(f"  Wind source: {origin['wind_source']}")
    print(f"  Vector-averaged 10m wind: {origin['assumed_wind_speed_kmh']} km/h from {origin['assumed_wind_from_deg']}°")
    print(f"  Estimated drift: {origin['estimated_drift_km']} km over {origin['assumed_hours_since_release']}h\n")

    vessels = load_ais_csv(os.path.join(HERE, "data", "ais", "real_ais_sample.csv"))
    print(f"Loaded {len(vessels)} real vessels from real_ais_sample.csv")

    bbox = (
        origin["origin_lon"] - SEARCH_BBOX_PADDING_DEG,
        origin["origin_lat"] - SEARCH_BBOX_PADDING_DEG,
        origin["origin_lon"] + SEARCH_BBOX_PADDING_DEG,
        origin["origin_lat"] + SEARCH_BBOX_PADDING_DEG,
    )

    present = filter_present(vessels, bbox, detection_time, window_hours=TIME_WINDOW_HOURS)
    dark = find_dark_candidates(vessels, origin["origin_lat"], origin["origin_lon"], detection_time)

    print(f"Present-pool candidates: {len(present)}")
    print(f"Dark-pool candidates: {len(dark)} "
          f"(any hit here is very likely a scheduled-route artifact of this scenario's "
          f"windowed data extraction, not a real transponder shutoff -- see script docstring)\n")

    feats = build_candidate_features(present, dark, origin["origin_lat"], origin["origin_lon"], origin_time)
    ranked = rank_candidates(feats)

    print(f"=== TOP {min(10, len(ranked))} RANKED CANDIDATES (of {len(ranked)}) ===")
    for r in ranked[:10]:
        print(f"\n#{r['rank']}  {r['name']}  score={r['score']}")
        for e in r["evidence"]:
            print(f"    - {e}")


if __name__ == "__main__":
    main()
