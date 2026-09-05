"""
AIS ingest: loads raw AIS pings (MMSI, VesselName, BaseDateTime, LAT, LON, SOG, COG)
from CSV into a list of per-vessel track dicts, sorted by time.

NOTE ON DATA SOURCE: NOAA MarineCadastre only covers US waters, so it cannot be
used to validate against Indian-coast incidents (e.g. Mumbai/Ennore). For a real
deployment targeting Indian waters, swap this loader's source for a global/Indian
AIS provider (e.g. MarineTraffic, Spire, exactEarth, or DGShipping/INCOIS T-AIS)
-- the CSV schema below is deliberately the common denominator most providers
export, so filter.py and everything downstream doesn't need to change.
"""
import csv
from collections import defaultdict
from datetime import datetime


def _parse_time(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=None)


def load_ais_csv(path):
    """Returns {mmsi: {"name": str, "pings": [ {t, lat, lon, sog, cog}, ... sorted by t ]}}"""
    vessels = defaultdict(lambda: {"name": None, "pings": []})
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            mmsi = row["MMSI"]
            vessels[mmsi]["name"] = row["VesselName"]
            vessels[mmsi]["pings"].append(
                {
                    "t": _parse_time(row["BaseDateTime"]),
                    "lat": float(row["LAT"]),
                    "lon": float(row["LON"]),
                    "sog": float(row["SOG"]),
                    "cog": float(row["COG"]),
                }
            )

    for v in vessels.values():
        v["pings"].sort(key=lambda p: p["t"])

    return dict(vessels)
