"""Seed the prediction log with sample data for testing."""
import requests
import random
import time

BASE = "http://127.0.0.1:8000"

print("Seeding 20 predictions into the log...")
for i in range(20):
    body = {f"feature_{j}": round(random.gauss(0, 1), 4) for j in range(20)}
    r = requests.post(f"{BASE}/predict", json=body)
    if r.status_code == 200:
        d = r.json()
        print(f"  [{i+1:2d}] prediction={d['prediction']}  prob={d['probability']:.3f}  risk={d['risk_level']}")
    else:
        print(f"  [{i+1:2d}] ERROR {r.status_code}: {r.text[:100]}")
    time.sleep(0.05)

print("\nDone. Refresh the Prediction Log page in the dashboard.")
