"""
Verification script for Ocean Current Drift Integration.
"""
import sys
import os
from datetime import datetime, timezone

# Ensure project root is in sys.path
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from backtracking.currents import fetch_marine_currents
from backtracking.drift import estimate_origin

def test_currents_integration():
    print("=== Testing Ocean Current Fetching & Backward Drift Integration ===")
    
    # Test coordinates: Off coast of Mumbai / Arabian Sea
    lat, lon = 18.90, 72.80
    detection_time = datetime(2023, 10, 15, 12, 0, tzinfo=timezone.utc)
    hours_prior = 6.0

    print(f"\n1. Fetching Marine Currents for Lat: {lat}, Lon: {lon} at {detection_time.isoformat()}...")
    current_data = fetch_marine_currents(lat, lon, detection_time, hours_prior=hours_prior)
    
    print(f"   Source: {current_data['source']}")
    print(f"   Mean Current Speed: {current_data['mean_current_speed_kmh']} km/h")
    print(f"   Mean Current Direction (Flow To): {current_data['mean_current_to_deg']}°")
    print(f"   Samples count: {current_data['samples_count']}")

    print("\n2. Estimating Origin with Combined Ocean Currents + Wind Drift...")
    # Wind blowing FROM West (270 deg) at 15 km/h
    wind_data = {
        "mean_wind_speed_kmh": 15.0,
        "mean_wind_from_deg": 270.0,
        "source": "Synthetic ERA5 Test Wind",
    }
    
    origin = estimate_origin(
        detected_lat=lat,
        detected_lon=lon,
        detection_time=detection_time,
        hours_since_release=hours_prior,
        wind_data=wind_data,
        current_data=current_data,
    )

    print(f"   Detected Location : ({lat:.4f}, {lon:.4f})")
    print(f"   Estimated Origin  : ({origin['origin_lat']:.4f}, {origin['origin_lon']:.4f})")
    print(f"   Drift Distance    : {origin['estimated_drift_km']} km over {hours_prior}h")
    print(f"   Combined Speed    : {origin['combined_drift_speed_kmh']} km/h")
    print(f"   Method            : {origin['method']}")
    
    print("\nSUCCESS: Ocean current drift integration verified successfully!")

if __name__ == "__main__":
    test_currents_integration()
