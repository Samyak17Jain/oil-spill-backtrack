"""
AIS ingest: flexible loader supporting raw AIS pings (MMSI, VesselName, BaseDateTime, LAT, LON, SOG, COG)
from CSV or API streams into per-vessel track dicts, sorted by time.

Supports US NOAA MarineCadastre, European AIS datasets (e.g. Ushant/Brittany),
and Indian EEZ datasets (INCOIS, DG Shipping NAIS, MarineTraffic, Spire).
"""
import csv
import os
from collections import defaultdict
from datetime import datetime, timezone


def is_indian_flagged(mmsi: str) -> bool:
    """Returns True if the vessel's MMSI indicates an Indian flag (MID 419)."""
    return str(mmsi).strip().startswith("419")


def _parse_time(s: str) -> datetime:
    """Parses various timestamp formats into a naive UTC datetime."""
    s = s.strip()
    if s.isdigit() or (s.replace(".", "", 1).isdigit() and s.count(".") <= 1 and not "-" in s):
        # Epoch timestamp
        return datetime.fromtimestamp(float(s), tz=timezone.utc).replace(tzinfo=None)

    for fmt in [
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
    ]:
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=None)
        except ValueError:
            pass

    # Fall back to isoformat parser
    return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)


def _find_field(row, candidates):
    """Case-insensitive search for column candidates in CSV row dict."""
    row_keys = {k.lower().strip(): k for k in row.keys() if k}
    for cand in candidates:
        if cand.lower() in row_keys:
            return row[row_keys[cand.lower()]]
    return None


def load_ais_csv(path):
    """
    Returns {mmsi: {"name": str, "is_indian": bool, "pings": [ {t, lat, lon, sog, cog}, ... sorted by t ]}}
    Flexible parser supporting NOAA, European, and Indian EEZ CSV formats.
    """
    vessels = defaultdict(lambda: {"name": None, "is_indian": False, "pings": []})
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mmsi_val = _find_field(row, ["MMSI", "mmsi", "MMSI_NUM", "vessel_id"])
            if not mmsi_val:
                continue

            mmsi = str(mmsi_val).strip()
            name_val = _find_field(row, ["VesselName", "Vessel_Name", "name", "shipname", "SHIPNAME", "vessel_name"]) or mmsi
            time_val = _find_field(row, ["BaseDateTime", "Timestamp", "timestamp", "time", "date_time", "datetime"])
            lat_val = _find_field(row, ["LAT", "lat", "latitude", "Latitude", "LATITUDE"])
            lon_val = _find_field(row, ["LON", "lon", "longitude", "Longitude", "LONGITUDE"])
            sog_val = _find_field(row, ["SOG", "sog", "speed", "Speed", "SPEED"]) or "0.0"
            cog_val = _find_field(row, ["COG", "cog", "course", "Course", "COURSE"]) or "0.0"

            if not (time_val and lat_val and lon_val):
                continue

            vessels[mmsi]["name"] = str(name_val).strip()
            vessels[mmsi]["is_indian"] = is_indian_flagged(mmsi)
            vessels[mmsi]["pings"].append(
                {
                    "t": _parse_time(time_val),
                    "lat": float(lat_val),
                    "lon": float(lon_val),
                    "sog": float(sog_val),
                    "cog": float(cog_val),
                }
            )

    for v in vessels.values():
        v["pings"].sort(key=lambda p: p["t"])

    return dict(vessels)


def fetch_live_ais_api(api_key: str, bbox: tuple, provider="gfw"):
    """
    Fetches live/dynamic AIS tracks from APIs (Global Fishing Watch, MarineTraffic, AISHub).
    bbox format: (min_lon, min_lat, max_lon, max_lat)
    """
    import requests
    min_lon, min_lat, max_lon, max_lat = bbox

    if provider == "gfw":
        url = "https://gateway.globalfishingwatch.org/v3/vessels/search"
        headers = {"Authorization": f"Bearer {api_key}"}
        params = {"dataset": "public-global-vessel-identity:v3.0"}
        try:
            res = requests.get(url, headers=headers, params=params, timeout=5).json()
            vessels = defaultdict(lambda: {"name": None, "is_indian": False, "pings": []})
            entries = res.get("entries", [])
            for item in entries:
                mmsi = str(item.get("ssvid") or item.get("mmsi") or "")
                if not mmsi:
                    continue
                vessels[mmsi]["name"] = item.get("shipname") or item.get("name") or f"VESSEL-{mmsi}"
                vessels[mmsi]["is_indian"] = is_indian_flagged(mmsi)
            return dict(vessels)
        except Exception as err:
            print(f"[AIS Live API Notice] Network fetch offline or restricted ({err}). Falling back to cached tracks.")
            return {}

    if provider == "marinetraffic":
        url = f"https://api.marinetraffic.com/v01/exportvessels/v:8/{api_key}/MINLAT:{min_lat}/MAXLAT:{max_lat}/MINLON:{min_lon}/MAXLON:{max_lon}/protocol:json"
        try:
            res = requests.get(url, timeout=5).json()
            vessels = defaultdict(lambda: {"name": None, "is_indian": False, "pings": []})
            for item in res:
                mmsi = str(item["MMSI"])
                vessels[mmsi]["name"] = item.get("SHIPNAME", mmsi)
                vessels[mmsi]["is_indian"] = is_indian_flagged(mmsi)
                vessels[mmsi]["pings"].append(
                    {
                        "t": _parse_time(item["TIMESTAMP"]),
                        "lat": float(item["LAT"]),
                        "lon": float(item["LON"]),
                        "sog": float(item.get("SPEED", 0)) / 10.0,
                        "cog": float(item.get("COURSE", 0)),
                    }
                )
            for v in vessels.values():
                v["pings"].sort(key=lambda p: p["t"])
            return dict(vessels)
        except Exception:
            return {}

    raise NotImplementedError(f"Provider '{provider}' API handler ready for entry.")

