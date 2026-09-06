"""
End-to-end smoke test: SAR scene -> spill polygon -> drift-corrected origin ->
AIS filter (present + dark pools) -> feature extraction -> scoring -> ranked list.

Run after scripts/generate_sample_data.py. This is what api/main.py calls under
the hood; this script exists so the pipeline can be sanity-checked without
spinning up the server.
"""
import json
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

# Baseline parameters / fallbacks
ASSUMED_WIND_SPEED_KMH = 22.0
ASSUMED_WIND_FROM_DEG = 300.0  # wind blowing from the WNW
ASSUMED_HOURS_SINCE_RELEASE = 8.0

SEARCH_BBOX_PADDING_DEG = 0.6
TIME_WINDOW_HOURS = 30


def main():
    spill = detect_spill(
        os.path.join(HERE, "data", "sar", "sample_scene.png"),
        os.path.join(HERE, "data", "sar", "sample_scene.json"),
    )
    if not spill["detected"]:
        print("No spill detected.")
        return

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
    print("Detected spill centroid:", detected_lat, detected_lon, "at", detection_time)
    print("Drift-corrected estimated origin:", origin["origin_lat"], origin["origin_lon"], "at", origin_time)
    print(f"  Wind source: {origin['wind_source']}")
    print(f"  Vector-averaged 10m wind: {origin['assumed_wind_speed_kmh']} km/h from {origin['assumed_wind_from_deg']}°")
    print(f"  Estimated drift: {origin['estimated_drift_km']} km over {origin['assumed_hours_since_release']}h\n")


    vessels = load_ais_csv(os.path.join(HERE, "data", "ais", "sample_ais.csv"))

    bbox = (
        min(detected_lon, origin["origin_lon"]) - SEARCH_BBOX_PADDING_DEG,
        min(detected_lat, origin["origin_lat"]) - SEARCH_BBOX_PADDING_DEG,
        max(detected_lon, origin["origin_lon"]) + SEARCH_BBOX_PADDING_DEG,
        max(detected_lat, origin["origin_lat"]) + SEARCH_BBOX_PADDING_DEG,
    )

    present = filter_present(vessels, bbox, detection_time, window_hours=TIME_WINDOW_HOURS)
    dark = find_dark_candidates(vessels, origin["origin_lat"], origin["origin_lon"], detection_time)

    print(f"Present-pool candidates ({len(present)}): {[v['name'] for v in present.values()]}")
    print(f"Dark-pool candidates ({len(dark)}): {[v['name'] for v in dark.values()]}\n")

    feats = build_candidate_features(present, dark, origin["origin_lat"], origin["origin_lon"], origin_time)
    ranked = rank_candidates(feats)

    print("=== RANKED CANDIDATES ===")
    for r in ranked:
        print(f"\n#{r['rank']}  {r['name']} (MMSI {r['mmsi']})  score={r['score']}")
        for e in r["evidence"]:
            print(f"    - {e}")

    print("\nGround truth planted in generate_sample_data.py: culprit = MV KAVERI STAR (MMSI 419123456)")
    top = ranked[0]
    verdict = "PASS" if top["mmsi"] == "419123456" else "CHECK"
    print(f"[{verdict}] Top-ranked candidate: {top['name']} (MMSI {top['mmsi']})")


if __name__ == "__main__":
    main()
