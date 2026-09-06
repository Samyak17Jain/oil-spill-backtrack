"""
Downloads and decodes a REAL AIS dataset to replace the fully-synthetic one for
a second demo scenario ("real-data validation run").

Source: the "ct_2017010203_10_20" dataset released with the GeoTrackNet /
MultitaskAIS research project (Nguyen et al., IEEE 2019 /
https://arxiv.org/abs/1912.00682), redistributed at
https://github.com/dnguyengithub/MultitaskAIS for reproducing that paper.
Per that repo's README: "The Brittany dataset is provided by CLS-Collecte
Localisation Satellites and Erwan Guegueniat, comprises AIS messages captured
by a coastal receiving station in Ushant, from 07/2011 to 07/2019 ... dynamic
information of AIS tracks (LAT, LON, SOG, COG, HEADING, ROT, NAV_STT,
TIMESTAMP, MMSI) of cargo and tanker vessels from 01/2017 to 03/2017,
downsampled to a resolution of 5 minutes."

This is genuine, real-world vessel movement data (English Channel / Bay of
Biscay approaches off Ushant, France) -- not synthetic. Two honesty notes,
documented here and in the README:

  1. Vessel names aren't in this anonymized research release, only MMSI --
     tracks are labeled "VESSEL-<mmsi>".
  2. The source dataset segments each vessel's history into separate
     per-transit tracks (a vessel that regularly passes through this
     receiver's range gets one track per visit, resampled to a fixed 5-minute
     cadence within each) -- no single track has an internal gap > 2h. But
     because this script slices a fixed 3x3deg/24h window out of the source
     data, two separate real transits of the same recurring vessel (e.g. a
     scheduled ferry/coaster passing through every 1.5-3 days) can both land
     in that window and get concatenated by MMSI, which then LOOKS like one
     multi-hour gap to ais_pipeline/filter.py's dark-vessel detector even
     though it's actually just "this ship wasn't in the area between two
     scheduled visits." See scripts/run_pipeline_real_data_demo.py's docstring
     for a concrete example this surfaced (MMSI 228315700). This scenario is
     therefore good for validating the spatial/temporal correlation and
     scoring logic against real, messy AIS -- but the dark-vessel signal
     itself is still validated against the synthetic scenario
     (scripts/generate_sample_data.py), which has a controlled, labeled gap to
     check the logic against a known ground truth, free of this ambiguity.

Usage:
    python scripts/prepare_real_ais_sample.py
"""
import csv
import datetime
import io
import os
import pickle
import zipfile

import numpy as np
import requests

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AIS_DIR = os.path.join(HERE, "data", "ais")
RAW_CACHE = os.path.join(HERE, "data", "ais", "_raw_cache")

DATASET_URL = "https://raw.githubusercontent.com/dnguyengithub/MultitaskAIS/master/data/ct_2017010203_10_20.zip"

# Normalization bounds from that repo's README (the exact command used to train
# on this dataset) and data/csv2pkl.py (SOG_MAX). Needed to decode the pickle's
# [0,1]-normalized lat/lon/sog back to real-world units.
LAT_MIN, LAT_MAX = 47.5, 49.5
LON_MIN, LON_MAX = -7.0, -4.0
SOG_MAX = 30.0

# Demo scenario window: centered on the REAL Sentinel-1 GRD scene downloaded
# by scripts/download_real_sar.py (data/sar/real_scene.json -- bbox
# [-5.5, 48.0, -4.5, 49.0], acquired 2017-03-30T18:04:58Z), so the AIS side
# and the SAR side of the "real" scenario cover the same place and time. An
# earlier version of this centered on a different, busier spot (49.0654,
# -5.2530, 2017-03-18) found by scanning for peak traffic density -- that was
# fine while the SAR side was still a synthetic stand-in, but once a real
# downloaded scene entered the picture the two stopped overlapping (0
# correlated vessels). Real Sentinel-1 revisit constraints mean you take
# whatever scene you can actually download and align the AIS window to it,
# not the other way around -- confirmed via a density check that ~41 real
# vessels pass within 60km/24h of this point, plenty for a demo.
SPILL_LAT, SPILL_LON = 48.5, -5.0
DETECTION_TIME = datetime.datetime(2017, 3, 30, 18, 4, 58, tzinfo=datetime.timezone.utc)
BBOX_PAD_DEG = 1.5
TIME_PAD_HOURS = 24


def download_and_extract():
    os.makedirs(RAW_CACHE, exist_ok=True)
    zip_path = os.path.join(RAW_CACHE, "ct_2017010203_10_20.zip")
    if not os.path.exists(zip_path):
        print(f"Downloading {DATASET_URL} ...")
        r = requests.get(DATASET_URL, timeout=120)
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            f.write(r.content)
    extract_dir = os.path.join(RAW_CACHE, "ct_2017010203_10_20")
    if not os.path.exists(extract_dir):
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(RAW_CACHE)
    return extract_dir


def decode_all_tracks(extract_dir):
    tracks = []
    for split in ["train", "valid", "test"]:
        pkl_path = os.path.join(extract_dir, f"ct_2017010203_10_20_{split}.pkl")
        with open(pkl_path, "rb") as f:
            d = pickle.load(f, encoding="latin1")
        tracks.extend(d.values())
    return tracks


def main():
    extract_dir = download_and_extract()
    tracks = decode_all_tracks(extract_dir)
    print(f"Decoded {len(tracks)} real vessel tracks from the Ushant/Brittany AIS dataset")

    t_lo = (DETECTION_TIME - datetime.timedelta(hours=TIME_PAD_HOURS)).timestamp()
    t_hi = (DETECTION_TIME + datetime.timedelta(hours=TIME_PAD_HOURS)).timestamp()
    lat_lo, lat_hi = SPILL_LAT - BBOX_PAD_DEG, SPILL_LAT + BBOX_PAD_DEG
    lon_lo, lon_hi = SPILL_LON - BBOX_PAD_DEG, SPILL_LON + BBOX_PAD_DEG

    rows = []
    for t in tracks:
        lat = t[:, 0] * (LAT_MAX - LAT_MIN) + LAT_MIN
        lon = t[:, 1] * (LON_MAX - LON_MIN) + LON_MIN
        sog = t[:, 2] * SOG_MAX
        cog = t[:, 3] * 360.0
        ts = t[:, 7]
        mmsi = t[:, 8]

        mask = (
            (ts >= t_lo) & (ts <= t_hi) & (lat >= lat_lo) & (lat <= lat_hi) & (lon >= lon_lo) & (lon <= lon_hi)
        )
        for i in np.where(mask)[0]:
            rows.append((int(round(mmsi[i])), ts[i], lat[i], lon[i], sog[i], cog[i]))

    vessel_ids = sorted(set(r[0] for r in rows))
    print(f"Filtered to {len(rows)} real AIS pings across {len(vessel_ids)} real vessels "
          f"in a {2*BBOX_PAD_DEG:.1f}x{2*BBOX_PAD_DEG:.1f} deg box, +/-{TIME_PAD_HOURS}h window")

    os.makedirs(AIS_DIR, exist_ok=True)
    out_path = os.path.join(AIS_DIR, "real_ais_sample.csv")
    rows.sort(key=lambda r: (r[0], r[1]))
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["MMSI", "VesselName", "BaseDateTime", "LAT", "LON", "SOG", "COG"])
        for mmsi, ts, lat, lon, sog, cog in rows:
            t = datetime.datetime.utcfromtimestamp(ts)
            writer.writerow([mmsi, f"VESSEL-{mmsi}", t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                              round(lat, 5), round(lon, 5), round(sog, 1), round(cog, 1)])

    print(f"Wrote {out_path}")
    print(f"Real-data scenario: spill center ({SPILL_LAT}, {SPILL_LON}) at {DETECTION_TIME.isoformat()}")


if __name__ == "__main__":
    main()
