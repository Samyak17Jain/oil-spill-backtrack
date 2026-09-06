"""
Generates SAR scene JSON and PNG (data/sar/indian_demo_scene.json, indian_demo_scene.png)
geolocated off the Mumbai Coast, Indian EEZ (Lat 18.95°N, Lon 72.45°E).

Pure Python implementation requiring zero external dependencies (no PIL/numpy).
"""
import json
import math
import os
import struct
import zlib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(HERE, "data", "sar", "indian_demo_scene.json")
OUT_PNG = os.path.join(HERE, "data", "sar", "indian_demo_scene.png")

IMG_SIZE = 512
SPILL_LAT, SPILL_LON = 18.95, 72.45
DETECTION_TIME_ISO = "2026-09-05T16:00:00Z"

LON_MIN, LON_MAX = SPILL_LON - 0.3, SPILL_LON + 0.3
LAT_MIN, LAT_MAX = SPILL_LAT - 0.3, SPILL_LAT + 0.3


def write_png_grayscale(filename, width, height, pixels):
    """Pure Python 8-bit grayscale PNG writer."""
    def png_chunk(chunk_type, data):
        length = len(data)
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", length) + chunk_type + data + struct.pack(">I", crc)

    header = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    ihdr = png_chunk(b"IHDR", ihdr_data)

    raw_data = bytearray()
    for y in range(height):
        raw_data.append(0)  # No filter for scanline
        for x in range(width):
            raw_data.append(pixels[y * width + x])

    compressed = zlib.compress(bytes(raw_data))
    idat = png_chunk(b"IDAT", compressed)
    iend = png_chunk(b"IEND", b"")

    with open(filename, "wb") as f:
        f.write(header + ihdr + idat + iend)


def generate_indian_sar_scene():
    pixels = bytearray(IMG_SIZE * IMG_SIZE)
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2

    # Deterministic pseudo-random background ocean backscatter (~140)
    for y in range(IMG_SIZE):
        for x in range(IMG_SIZE):
            # Pseudo noise pattern
            val = int(135 + 15 * math.sin(x * 0.05) * math.cos(y * 0.05) + (x * 7 + y * 13) % 17)
            pixels[y * IMG_SIZE + x] = max(0, min(255, val))

    # Draw dark oil slick ellipse around (cx, cy)
    for y in range(IMG_SIZE):
        for x in range(IMG_SIZE):
            dx = (x - cx)
            dy = (y - cy)
            # Rotated ellipse equation
            rot_x = dx * 0.866 + dy * 0.5
            rot_y = -dx * 0.5 + dy * 0.866
            if (rot_x / 50.0) ** 2 + (rot_y / 18.0) ** 2 <= 1.0:
                # Dark spill radar backscatter (~35)
                pixels[y * IMG_SIZE + x] = 35

    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    write_png_grayscale(OUT_PNG, IMG_SIZE, IMG_SIZE, pixels)

    metadata = {
        "bbox_lonlat": [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX],
        "width": IMG_SIZE,
        "height": IMG_SIZE,
        "acquisition_time_utc": DETECTION_TIME_ISO,
        "source": "SYNTHETIC Indian EEZ SAR scene geolocated off Mumbai Coast (18.95°N, 72.45°E).",
        "note": f"Planted slick center for demo: lon={SPILL_LON}, lat={SPILL_LAT}",
        "centroid": {"lat": SPILL_LAT, "lon": SPILL_LON}
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Generated pure-Python Indian EEZ SAR scene at {OUT_PNG} and {OUT_JSON}")


if __name__ == "__main__":
    generate_indian_sar_scene()
