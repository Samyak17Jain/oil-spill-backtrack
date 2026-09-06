"""
Turns a SAR scene into a spill polygon + metadata, without needing a trained model.

Oil slicks dampen capillary waves and show up as anomalously dark, smooth regions
in SAR backscatter. Otsu thresholding + morphological cleanup is a well-established
classical baseline for this (used in early oil-spill-detection literature before
deep segmentation models took over) and needs zero training data or GPU time --
which makes it the right choice for a hackathon MVP where `segmentation/train.py`
(the real U-Net) can't realistically be trained end-to-end in the time available.

Swap-in path for later: replace `segment_scene()`'s body with a call to a trained
U-Net's forward pass (see model.py) -- everything downstream (polygonize, API,
scoring) only depends on the returned mask + geotransform, not on how the mask
was produced.
"""
import json
import os

import cv2
import numpy as np
try:
    from shapely.geometry import Polygon, mapping
    from shapely.ops import unary_union
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False

    class FallbackPolygon:
        def __init__(self, pts):
            self.pts = list(pts)
            self.is_valid = len(self.pts) >= 3
            if self.is_valid:
                xs = [p[0] for p in self.pts]
                ys = [p[1] for p in self.pts]
                self.bounds = (min(xs), min(ys), max(xs), max(ys))
                self.centroid = type("Centroid", (), {"x": sum(xs) / len(xs), "y": sum(ys) / len(ys)})()
                # Shoelace formula for polygon area
                n = len(self.pts)
                area = 0.0
                for i in range(n):
                    j = (i + 1) % n
                    area += self.pts[i][0] * self.pts[j][1]
                    area -= self.pts[j][0] * self.pts[i][1]
                self.area = abs(area) / 2.0
            else:
                self.bounds = (0, 0, 0, 0)
                self.centroid = type("Centroid", (), {"x": 0, "y": 0})()
                self.area = 0.0

    class FallbackUnion:
        def __init__(self, polys):
            all_pts = [pt for p in polys for pt in p.pts]
            xs = [p[0] for p in all_pts]
            ys = [p[1] for p in all_pts]
            self.bounds = (min(xs), min(ys), max(xs), max(ys))
            self.centroid = type("Centroid", (), {"x": sum(xs) / len(xs), "y": sum(ys) / len(ys)})()
            self.polys = polys

    def Polygon(pts):
        return FallbackPolygon(pts)

    def unary_union(polys):
        return FallbackUnion(polys)

    def mapping(merged):
        if hasattr(merged, "polys"):
            coords = [[list(p) for p in poly.pts] for poly in merged.polys]
            return {"type": "MultiPolygon", "coordinates": [[c] for c in coords]}
        coords = [list(p) for p in merged.pts]
        return {"type": "Polygon", "coordinates": [coords]}



def load_scene(png_path, meta_path):
    img = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
    with open(meta_path) as f:
        meta = json.load(f)
    return img, meta


MAX_PLAUSIBLE_DARK_FRACTION = 0.10  # a real slick is a small minority of any scene
FALLBACK_DARK_PERCENTILE = 2.0  # darkest N% of pixels, used when Otsu overshoots


def segment_scene(img, min_area_px=200):
    """Classical dark-anomaly segmentation: denoise -> threshold -> morphology -> contours.

    Returns a binary mask (uint8, 0/255) of candidate slick pixels.
    """
    denoised = cv2.medianBlur(img, 5)
    # Otsu picks a global dark/bright split; slicks are the dark tail. This works well on
    # a scene that's mostly uniform sea with a small anomalous slick (true for the
    # synthetic demo scenes), but on a real, un-land-masked Sentinel-1 scene Otsu can
    # instead split calm sea from land/choppy sea -- covering the majority of the image
    # rather than isolating an anomaly. If that happens, fall back to a percentile
    # threshold (darkest 2%), which is the standard alternative for dark-spot anomaly
    # detection precisely because it doesn't assume a balanced bimodal split.
    thresh_val, mask = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if (mask > 0).mean() > MAX_PLAUSIBLE_DARK_FRACTION:
        cutoff = np.percentile(denoised, FALLBACK_DARK_PERCENTILE)
        mask = (denoised <= cutoff).astype(np.uint8) * 255

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Drop small speckle blobs that survive morphology.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(mask)
    kept = [c for c in contours if cv2.contourArea(c) >= min_area_px]
    cv2.drawContours(clean, kept, -1, 255, thickness=cv2.FILLED)
    return clean, kept


def px_to_lonlat(x, y, meta):
    lon_min, lat_min, lon_max, lat_max = meta["bbox_lonlat"]
    w, h = meta["width"], meta["height"]
    lon = lon_min + (x / w) * (lon_max - lon_min)
    lat = lat_max - (y / h) * (lat_max - lat_min)
    return lon, lat


def contours_to_polygons(contours, meta):
    polys = []
    for c in contours:
        pts = c.reshape(-1, 2)
        if len(pts) < 3:
            continue
        lonlat_pts = [px_to_lonlat(x, y, meta) for x, y in pts]
        poly = Polygon(lonlat_pts)
        if poly.is_valid and poly.area > 0:
            polys.append(poly)
    return polys


def polygon_area_km2(poly, center_lat):
    """Rough planar-degree-to-km2 conversion, fine at this scale/latitude."""
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * np.cos(np.radians(center_lat))
    return poly.area * km_per_deg_lat * km_per_deg_lon


def detect_spill(png_path, meta_path):
    """Full pipeline: scene -> mask -> polygon(s) -> metadata dict (spill.json shape)."""
    img, meta = load_scene(png_path, meta_path)
    mask, contours = segment_scene(img)
    polys = contours_to_polygons(contours, meta)

    if not polys:
        return {"detected": False, "acquisition_time_utc": meta["acquisition_time_utc"]}

    merged = unary_union(polys)
    centroid = merged.centroid
    area_km2 = sum(polygon_area_km2(p, centroid.y) for p in polys)

    return {
        "detected": True,
        "acquisition_time_utc": meta["acquisition_time_utc"],
        "centroid": {"lon": centroid.x, "lat": centroid.y},
        "area_km2": round(area_km2, 3),
        "bounds": merged.bounds,  # (minx, miny, maxx, maxy) = (lon_min, lat_min, lon_max, lat_max)
        "geojson": mapping(merged),
        "source_scene": os.path.basename(png_path),
        "method": "classical: median-blur + Otsu threshold + morphology (U-Net swap-in point, see model.py/train.py)",
    }


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result = detect_spill(
        os.path.join(here, "data", "sar", "real_scene.png"),
        os.path.join(here, "data", "sar", "real_scene.json"),
    )
    out_path = os.path.join(here, "data", "sar", "spill_result.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "geojson"}, indent=2))
    print(f"\nFull result (incl. geojson polygon) written to {out_path}")
