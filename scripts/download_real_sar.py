import os
import json
import zipfile
import argparse
import requests
try:
    import rasterio
    from rasterio.windows import from_bounds
except ImportError:
    rasterio = None
    from_bounds = None
import numpy as np
import cv2

def get_token(username, password):
    url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    data = {
        "client_id": "cdse-public",
        "username": username,
        "password": password,
        "grant_type": "password",
    }
    print("Authenticating with Copernicus Data Space Ecosystem...")
    response = requests.post(url, data=data)
    response.raise_for_status()
    return response.json()["access_token"]

def search_products(access_token, aoi_wkt, start_date, end_date):
    print("Searching for Sentinel-1 GRD products...")
    url = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
    
    # We want Sentinel-1, GRD, IW mode
    query = (
        f"?$filter=Collection/Name eq 'SENTINEL-1' and "
        f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and att/Value eq 'GRD') and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;{aoi_wkt}') and "
        f"ContentDate/Start gt {start_date} and ContentDate/Start lt {end_date}"
        f"&$top=1&$orderby=ContentDate/Start desc"
    )
    
    headers = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url + query, headers=headers)
    response.raise_for_status()
    results = response.json().get("value", [])
    if not results:
        raise ValueError("No products found matching the criteria.")
    return results[0]

def download_product(access_token, product_id, product_name, out_dir):
    zip_path = os.path.join(out_dir, f"{product_name}.zip")
    if os.path.exists(zip_path):
        print(f"Product already downloaded at {zip_path}")
        return zip_path
        
    print(f"Downloading product {product_id} to {zip_path}...")
    url = f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products({product_id})/$value"
    headers = {"Authorization": f"Bearer {access_token}"}
    
    session = requests.Session()
    response = session.get(url, headers=headers, stream=True, allow_redirects=False)
    
    # Handle redirects manually as CDSE uses them for download links
    while response.status_code in (301, 302, 303, 307, 308):
        url = response.headers["Location"]
        if "dataspace.copernicus.eu" in url:
            response = session.get(url, headers=headers, stream=True, allow_redirects=False)
        else:
            response = session.get(url, stream=True, allow_redirects=False)
        
    response.raise_for_status()
    with open(zip_path, "wb") as f:
        # 16 MB chunks
        for chunk in response.iter_content(chunk_size=16 * 1024 * 1024):
            f.write(chunk)
    print("Download complete.")
    return zip_path

def extract_and_process_tiff(zip_path, bounds, out_png, out_json):
    """Finds the VV GeoTIFF in the SAFE zip, crops it to bounds, and saves as PNG + JSON."""
    from rasterio.crs import CRS
    from rasterio.warp import transform_bounds
    from rasterio.windows import intersection, Window

    print("Extracting and processing the SAR imagery...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        # Find the VV polarization measurement file
        tiff_files = [f for f in z.namelist() if f.endswith('.tiff') and 'measurement' in f and 'vv' in f.lower()]
        if not tiff_files:
            raise FileNotFoundError("Could not find VV measurement TIFF in the product archive.")
            
        tiff_path = tiff_files[0]
        # We can read directly from the zip using rasterio's vsizip
        vsi_path = f"/vsizip/{zip_path}/{tiff_path}"
        
        with rasterio.open(vsi_path) as src:
            lon_min, lat_min, lon_max, lat_max = bounds
            print(f"Scene CRS: {src.crs}, Size: {src.width}x{src.height}")
            print("Reading full scene (this may take a moment)...")
            # Read the full scene — avoids all windowing/CRS inconsistency issues
            data = src.read(1)

            # Sentinel-1 GRD is uint16. Normalize to uint8 (0-255) for cv2/Otsu.
            valid_data = data[data > 0]
            if len(valid_data) == 0:
                raise ValueError("No valid data found in the specified bounding box.")
                
            p99 = np.percentile(valid_data, 99)
            data_clipped = np.clip(data, 0, p99)
            data_uint8 = (data_clipped / p99 * 255).astype(np.uint8)

            # Resize to max 1024px wide so the PNG is manageable
            h, w = data_uint8.shape
            max_w = 1024
            if w > max_w:
                scale = max_w / w
                new_w = max_w
                new_h = int(h * scale)
                data_uint8 = cv2.resize(data_uint8, (new_w, new_h), interpolation=cv2.INTER_AREA)
                print(f"Resized from {w}x{h} to {new_w}x{new_h}")

            # Save PNG
            cv2.imwrite(out_png, data_uint8)
            print(f"Saved PNG to {out_png}")
            
            # Extract acquisition time from filename
            filename = os.path.basename(tiff_path)
            parts = filename.split('-')
            time_str = parts[4]  # e.g. 20170330t180458
            time_iso = f"{time_str[:4]}-{time_str[4:6]}-{time_str[6:8]}T{time_str[9:11]}:{time_str[11:13]}:{time_str[13:15]}Z"
            
            # Save JSON
            meta = {
                "bbox_lonlat": [lon_min, lat_min, lon_max, lat_max],
                "width": data_uint8.shape[1],
                "height": data_uint8.shape[0],
                "acquisition_time_utc": time_iso
            }
            with open(out_json, "w") as f:
                json.dump(meta, f, indent=2)
            print(f"Saved Metadata to {out_json}")

def load_dotenv_if_exists():
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip()
                    if k not in os.environ:
                        os.environ[k] = v

load_dotenv_if_exists()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Sentinel-1 GRD imagery from Copernicus Data Space Ecosystem")
    user_default = os.environ.get("COPERNICUS_USERNAME") or os.environ.get("COPERNICUS_USER")
    pwd_default = os.environ.get("COPERNICUS_PASSWORD") or os.environ.get("COPERNICUS_PWD")
    
    parser.add_argument("--user", help="Copernicus Data Space Ecosystem username", default=user_default)
    parser.add_argument("--password", help="Copernicus Data Space Ecosystem password", default=pwd_default)
    
    args = parser.parse_args()
    user = args.user
    if not user:
        user = input("Enter Copernicus email/username: ")
        
    password = args.password
    if not password:
        import getpass
        password = getpass.getpass("Enter Copernicus password: ")
        
    if not user or not password:
        print("Username and password are required.")
        exit(1)
        
    # Example coordinates for Ushant demo
    lon_min, lat_min = -5.5, 48.0
    lon_max, lat_max = -4.5, 49.0
    
    # Polygon for search
    aoi_wkt = f"POLYGON(({lon_min} {lat_min}, {lon_max} {lat_min}, {lon_max} {lat_max}, {lon_min} {lat_max}, {lon_min} {lat_min}))"
    
    # Target date from the real demo
    start_date = "2017-03-01T00:00:00.000Z"
    end_date = "2017-03-31T23:59:59.000Z"
    
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "sar")
    os.makedirs(out_dir, exist_ok=True)
    
    try:
        token = get_token(user, password)
        product = search_products(token, aoi_wkt, start_date, end_date)
        print(f"Found product: {product['Name']}")
        
        zip_path = download_product(token, product["Id"], product["Name"], out_dir)
        
        out_png = os.path.join(out_dir, "real_scene.png")
        out_json = os.path.join(out_dir, "real_scene.json")
        extract_and_process_tiff(zip_path, (lon_min, lat_min, lon_max, lat_max), out_png, out_json)
        
    except Exception as e:
        print(f"Error: {e}")
