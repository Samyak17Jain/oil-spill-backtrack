"""
Runs the full oil spill backtracking pipeline on the Indian EEZ demo dataset
(Mumbai coast / Arabian Sea tanker transit route).

Demonstrates:
1. Ingestion of Indian AIS CSV / flexible schema format.
2. Dark-vessel transponder gap detection on Indian flag tanker (MT DESH PRAGATI).
3. Backward drift correction to estimated release point.
4. Candidate feature extraction & explainable scoring.
"""
import os
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from segmentation.infer import detect_spill
from ais_pipeline.ingest import load_ais_csv
from ais_pipeline.filter import filter_present, find_dark_candidates
from backtracking.drift import estimate_origin
from backtracking.features import build_candidate_features
from backtracking.scoring import rank_candidates


def run_indian_demo():
    sar_png = os.path.join(HERE, "data", "sar", "indian_demo_scene.png")
    sar_json = os.path.join(HERE, "data", "sar", "indian_demo_scene.json")
    ais_csv = os.path.join(HERE, "data", "ais", "indian_ais_sample.csv")

    if not (os.path.exists(sar_png) and os.path.exists(ais_csv)):
        print("Dataset missing. Generating Indian EEZ sample data...")
        from scripts.prepare_indian_ais_sample import generate_indian_ais
        from scripts.generate_indian_demo_sar_scene import generate_indian_sar_scene
        generate_indian_ais()
        generate_indian_sar_scene()

    print("\n--- Running Oil Spill Backtracking: Indian EEZ (Mumbai Coast) Scenario ---")
    spill = detect_spill(sar_png, sar_json)
    detected_lat = spill["centroid"]["lat"]
    detected_lon = spill["centroid"]["lon"]
    detection_time = datetime.fromisoformat(spill["acquisition_time_utc"]).replace(tzinfo=None)
    print(f"Spill Detected: Lat {detected_lat:.4f}, Lon {detected_lon:.4f} at {detection_time} UTC")

    # Drift estimation (20 km/h wind from WNW 290 deg for 7 hours)
    origin = estimate_origin(detected_lat, detected_lon, detection_time, 20.0, 290.0, 7.0)
    origin_lat = origin["origin_lat"]
    origin_lon = origin["origin_lon"]
    origin_time = datetime.fromisoformat(origin["origin_time_utc"])
    print(f"Drift Origin Estimated: Lat {origin_lat:.4f}, Lon {origin_lon:.4f} at {origin_time} UTC")

    # Load AIS & filter candidates
    vessels = load_ais_csv(ais_csv)
    print(f"Loaded {len(vessels)} vessels from Indian EEZ AIS dataset.")

    bbox = (origin_lon - 0.5, origin_lat - 0.5, detected_lon + 0.5, detected_lat + 0.5)
    present = filter_present(vessels, bbox, detection_time, window_hours=24)
    dark = find_dark_candidates(vessels, origin_lat, origin_lon, detection_time)

    feats = build_candidate_features(present, dark, origin_lat, origin_lon, origin_time)
    ranked = rank_candidates(feats)

    print("\nRanked Candidate Vessels:")
    print("=" * 70)
    for i, c in enumerate(ranked, 1):
        print(f"#{i} {c['name']} (MMSI: {c['mmsi']}) | Score: {c['score']:.3f} | Flag: {c['features'].get('flag', 'Unknown')}")
        is_dark = c['features'].get('is_dark', False)
        print("   Status:", "DARK (Transponder Gap Detected)" if is_dark else "PRESENT")
        for ev in c["evidence"]:
            print(f"   - {ev}")
        print("-" * 70)


if __name__ == "__main__":
    run_indian_demo()
