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
    import cv2
    img = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
    with open(meta_path) as f:
        meta = json.load(f)
    return img, meta


MAX_PLAUSIBLE_DARK_FRACTION = 0.10  # a real slick is a small minority of any scene
FALLBACK_DARK_PERCENTILE = 2.0  # darkest N% of pixels, used when Otsu overshoots


def segment_scene(img, min_area_px=200):
    """Classical dark-anomaly segmentation with calm-sea suppression:
    denoise -> valid ocean mask -> adaptive local contrast / Otsu -> morphology -> border clearance.

    Returns a binary mask (uint8, 0/255) of candidate slick pixels and kept contours.
    """
    import cv2
    denoised = cv2.medianBlur(img, 5)
    h, w = img.shape

    # 1. Mask out zero/nodata border margins (radar swath boundaries & black padding)
    border_margin = 8
    valid = denoised > 6
    valid[:border_margin, :] = False
    valid[-border_margin:, :] = False
    valid[:, :border_margin] = False
    valid[:, -border_margin:] = False

    # 2. Check Otsu threshold on valid ocean data
    _, otsu_mask = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    otsu_mask = cv2.bitwise_and(otsu_mask, otsu_mask, mask=valid.astype(np.uint8))

    kernel = np.ones((5, 5), np.uint8)

    # If Otsu isolates a localized anomaly (e.g., clean synthetic scene), use it
    if (otsu_mask > 0).mean() <= 0.08:
        mask = otsu_mask
    else:
        # On real, un-landmasked Sentinel-1 scenes, broad calm open sea and bright land skew
        # global thresholding. Differentiate genuine slicks from calm sea using local background
        # contrast: oil slicks are significantly darker than their immediate surrounding water.
        bg = cv2.GaussianBlur(denoised, (101, 101), 0)
        diff = bg.astype(np.float32) - denoised.astype(np.float32)
        sea_median = np.median(denoised[valid]) if valid.any() else 128
        contrast_thresh = 14.0
        mask_bool = (diff > contrast_thresh) & (denoised < sea_median) & valid
        mask = (mask_bool.astype(np.uint8)) * 255

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Drop small speckle blobs and blobs touching the image boundary
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(mask)
    kept = []
    for c in contours:
        if cv2.contourArea(c) < min_area_px:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= border_margin or y <= border_margin or (x + bw) >= (w - border_margin) or (y + bh) >= (h - border_margin):
            continue
        kept.append(c)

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


def segment_scene_unet(img, model_path, min_area_px=200, conf_thresh=0.5):
    """Deep learning segmentation using trained U-Net weights.

    Loads weights from model_path, runs 256x256 inference, and resizes the probability
    map back to full scene resolution.
    """
    import cv2
    import torch
    from PIL import Image
    from torchvision import transforms
    try:
        from segmentation.model import UNet
    except ImportError:
        from model import UNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=1, out_channels=1)
    state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    h_orig, w_orig = img.shape
    pil_img = Image.fromarray(img).convert("L")
    tf = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
    tensor_in = tf(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor_in)
        prob = torch.sigmoid(logits).squeeze().cpu().numpy()

    # Resize probability map back to original dimensions
    prob_full = cv2.resize(prob, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
    mask = (prob_full >= conf_thresh).astype(np.uint8) * 255

    # Same plausibility guard as the classical path (see MAX_PLAUSIBLE_DARK_FRACTION
    # above): this model was trained on the Kaggle SAR oil-spill dataset, and its own
    # held-out evaluation looks good (segmentation/evaluation_results.png), but it does
    # not generalize cleanly to our specific scenes -- on both a clean synthetic scene
    # and our downloaded real Sentinel-1 scene it was observed to classify roughly half
    # the image as "spill" (a domain-shift / normalization-mismatch problem between the
    # Kaggle training distribution and how these PNGs were produced), which is exactly
    # the failure mode this guard exists to catch. Raising here routes back through
    # detect_spill's existing except-and-fall-back-to-classical path rather than
    # returning a mask we know is implausible.
    if (mask > 0).mean() > MAX_PLAUSIBLE_DARK_FRACTION:
        raise ValueError(
            f"U-Net predicted {(mask > 0).mean() * 100:.0f}% of the frame as spill -- "
            f"implausible, likely a domain-shift failure on this scene"
        )

    # Post-processing: morphological cleanup to remove single-pixel artifacts
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(mask)
    kept = [c for c in contours if cv2.contourArea(c) >= min_area_px]
    cv2.drawContours(clean, kept, -1, 255, thickness=cv2.FILLED)
    return clean, kept


def detect_spill(png_path, meta_path, model_path=None):
    """Full pipeline: scene -> mask -> polygon(s) -> metadata dict (spill.json shape).

    If model_path is provided (or if segmentation/unet_spill.pt exists) and PyTorch is available,
    uses the deep learning U-Net model. Otherwise, automatically falls back to classical Otsu thresholding.
    """
    img, meta = load_scene(png_path, meta_path)

    # Check for default model location if not passed explicitly
    if model_path is None:
        candidate_paths = [
            os.path.join(os.path.dirname(__file__), "unet_spill.pt"),
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "segmentation", "unet_spill.pt"),
            "unet_spill.pt",
        ]
        for cp in candidate_paths:
            if os.path.exists(cp):
                model_path = cp
                break

    method_used = "classical: median-blur + Otsu threshold + morphology"

    if model_path and os.path.exists(model_path):
        try:
            mask, contours = segment_scene_unet(img, model_path)
            method_used = f"deep_learning: U-Net ({os.path.basename(model_path)})"
        except Exception as e:
            # Fall back cleanly if torch is missing or weights incompatible
            mask, contours = segment_scene(img)
            method_used = f"classical: Otsu fallback (U-Net failed: {e})"
    else:
        mask, contours = segment_scene(img)

    polys = contours_to_polygons(contours, meta)

    if not polys:
        return {
            "detected": False,
            "acquisition_time_utc": meta["acquisition_time_utc"],
            "method": method_used,
        }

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
        "method": method_used,
    }


if __name__ == "__main__":
    import argparse
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="SAR Oil Spill Detection (Otsu & U-Net)")
    parser.add_argument("--png", default=os.path.join(here, "data", "sar", "real_scene.png"), help="Path to SAR PNG image")
    parser.add_argument("--meta", default=os.path.join(here, "data", "sar", "real_scene.json"), help="Path to SAR metadata JSON")
    parser.add_argument("--model-path", default=None, help="Path to unet_spill.pt weights file")
    parser.add_argument("--out", default=os.path.join(here, "data", "sar", "spill_result.json"), help="Path to save result JSON")
    cli_args = parser.parse_args()

    result = detect_spill(cli_args.png, cli_args.meta, model_path=cli_args.model_path)
    with open(cli_args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "geojson"}, indent=2))
    print(f"\nMethod: {result.get('method')}")
    print(f"Full result (incl. geojson polygon) written to {cli_args.out}")
