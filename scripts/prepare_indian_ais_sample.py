"""
Generates a SYNTHETIC, scripted Indian EEZ AIS dataset (data/ais/indian_ais_sample.csv)
geolocated in Indian maritime waters off Mumbai Coast / Arabian Sea oil transit routes
(Lat ~18.5°N - 19.5°N, Lon ~72.0°E - 73.2°E). This is fabricated demo data in the
same style as scripts/generate_sample_data.py -- not a real AIS feed -- with
fictional vessel names on real-format Indian-flag MMSIs (MID 419) so the ingest
layer's Indian-flag detection has something to exercise.

Simulates:
1. Planted Culprit (MMSI: 419008721, "MT DESH PRAGATI" - fictional Indian flag oil
   tanker): Disables AIS transponder near the spill origin (18.92°N, 72.45°E) for
   10 hours during transit along the Gulf of Khambhat -> High Seas tanker corridor.
2. Decoy Vessel (MMSI: 419003410, "MV JAG RANI" - fictional Indian flag bulk
   carrier): Passes close to the spill site but maintains continuous AIS
   transponder broadcast.
3. Background Traffic (all fictional vessel names): MMSI 419005119 "INS HARSHIT"
   (coastal patrol), MMSI 477123987 "MV COASTAL EXPRESS" (container), MMSI
   419003410 "MV JAG RANI" (bulk carrier).
"""
import csv
import math
import os
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_CSV = os.path.join(HERE, "data", "ais", "indian_ais_sample.csv")


def generate_indian_ais():
    start_time = datetime(2026, 9, 5, 0, 0, 0)
    rows = []

    # 1. Culprit: MT DESH PRAGATI (MMSI 419008721 - Indian Flag Tanker)
    # Starts at (18.40, 71.90), moves NE toward (19.40, 72.80) at ~13 knots
    # AIS goes DARK from 05:00 UTC to 15:00 UTC (10-hour gap) around (18.90, 72.40)
    culprit_mmsi = "419008721"
    culprit_name = "MT DESH PRAGATI"

    # Leg 1: 00:00 to 05:00 UTC (Visible approaching spill region)
    lat, lon = 18.40, 71.90
    for minute in range(0, 301, 10):
        t = start_time + timedelta(minutes=minute)
        frac = minute / 300.0
        c_lat = 18.40 + frac * 0.50  # reaches 18.90
        c_lon = 71.90 + frac * 0.50  # reaches 72.40
        rows.append({
            "MMSI": culprit_mmsi,
            "VesselName": culprit_name,
            "BaseDateTime": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "LAT": f"{c_lat:.4f}",
            "LON": f"{c_lon:.4f}",
            "SOG": "13.2",
            "COG": "45.0"
        })

    # Gap: 05:00 to 15:00 UTC (Transponder disabled during illegal discharge at ~08:00 UTC near 18.92N, 72.45E)

    # Leg 2: 15:00 to 24:00 UTC (Re-appears further northeast)
    for minute in range(900, 1441, 15):
        t = start_time + timedelta(minutes=minute)
        frac = (minute - 900) / 540.0
        c_lat = 19.15 + frac * 0.35
        c_lon = 72.60 + frac * 0.30
        rows.append({
            "MMSI": culprit_mmsi,
            "VesselName": culprit_name,
            "BaseDateTime": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "LAT": f"{c_lat:.4f}",
            "LON": f"{c_lon:.4f}",
            "SOG": "12.8",
            "COG": "42.0"
        })

    # 2. Decoy: MV JAG RANI (MMSI 419003410 - Indian Flag Bulk Carrier)
    # Passes close to spill region around 08:30 UTC, but broadcasts AIS continuously
    decoy_mmsi = "419003410"
    decoy_name = "MV JAG RANI"
    for minute in range(0, 1441, 12):
        t = start_time + timedelta(minutes=minute)
        frac = minute / 1440.0
        d_lat = 18.35 + frac * 1.10
        d_lon = 72.55 - frac * 0.30
        rows.append({
            "MMSI": decoy_mmsi,
            "VesselName": decoy_name,
            "BaseDateTime": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "LAT": f"{d_lat:.4f}",
            "LON": f"{d_lon:.4f}",
            "SOG": "14.1",
            "COG": "345.0"
        })

    # 3. Background Vessel 1: INS HARSHIT (MMSI 419005119 - Coastal Patrol Trawler)
    bg1_mmsi = "419005119"
    bg1_name = "INS HARSHIT"
    for minute in range(0, 1441, 20):
        t = start_time + timedelta(minutes=minute)
        frac = minute / 1440.0
        b_lat = 19.30 - frac * 0.40
        b_lon = 72.10 + frac * 0.70
        rows.append({
            "MMSI": bg1_mmsi,
            "VesselName": bg1_name,
            "BaseDateTime": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "LAT": f"{b_lat:.4f}",
            "LON": f"{b_lon:.4f}",
            "SOG": "10.5",
            "COG": "120.0"
        })

    # 4. Background Vessel 2: MV COASTAL EXPRESS (MMSI 477123987 - fictional international container vessel)
    bg2_mmsi = "477123987"
    bg2_name = "MV COASTAL EXPRESS"
    for minute in range(0, 1441, 15):
        t = start_time + timedelta(minutes=minute)
        frac = minute / 1440.0
        b_lat = 18.50 + frac * 0.90
        b_lon = 71.70 + frac * 1.20
        rows.append({
            "MMSI": bg2_mmsi,
            "VesselName": bg2_name,
            "BaseDateTime": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "LAT": f"{b_lat:.4f}",
            "LON": f"{b_lon:.4f}",
            "SOG": "18.5",
            "COG": "50.0"
        })

    # Sort rows by timestamp
    rows.sort(key=lambda r: r["BaseDateTime"])

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["MMSI", "VesselName", "BaseDateTime", "LAT", "LON", "SOG", "COG"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated Indian EEZ AIS dataset with {len(rows)} pings at {OUT_CSV}")


if __name__ == "__main__":
    generate_indian_ais()
