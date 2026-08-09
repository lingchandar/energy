"""Full end-to-end health check for QuantAlpha backend."""
import requests
import json
import sys

BASE = "http://localhost:8000"

def test(name, url):
    try:
        r = requests.get(url, timeout=60)
        print(f"  [{r.status_code}] {name}")
        return r
    except requests.ConnectionError:
        print(f"  [FAIL] {name} — Connection refused (server not running?)")
        return None
    except Exception as e:
        print(f"  [FAIL] {name} — {e}")
        return None

print("=" * 50)
print("  QuantAlpha Backend — Full Health Check")
print("=" * 50)

# Test 1: Root endpoint
print("\n1. Root endpoint...")
r = test("GET /", f"{BASE}/")
if r and r.status_code == 200:
    print(f"     Response: {r.json()}")
else:
    print("     BACKEND IS NOT RUNNING! Please start uvicorn first.")
    sys.exit(1)

# Test 2: Recommend endpoint
print("\n2. Recommend endpoint (RELIANCE)...")
r = test("GET /api/recommend/RELIANCE", f"{BASE}/api/recommend/RELIANCE")
if r and r.status_code == 200:
    data = r.json()
    print(f"     Score: {data.get('composite_score', 'N/A')}")
    print(f"     Action: {data.get('recommendation', 'N/A')}")
    print(f"     Confidence: {data.get('confidence_pct', 'N/A')}%")
    
# Test 3: Recommend endpoint (INFY)
print("\n3. Recommend endpoint (INFY)...")
r = test("GET /api/recommend/INFY", f"{BASE}/api/recommend/INFY")
if r and r.status_code == 200:
    data = r.json()
    print(f"     Score: {data.get('composite_score', 'N/A')}")
    print(f"     Action: {data.get('recommendation', 'N/A')}")

# Test 4: Dashboard snapshot (what the frontend needs)
print("\n4. Dashboard snapshot (frontend API)...")
r = test("GET /api/v1/dashboard/snapshot", f"{BASE}/api/v1/dashboard/snapshot")
if r and r.status_code == 200:
    data = r.json()
    print(f"     Indices: {len(data.get('indices', []))} items")
    print(f"     Sectors: {len(data.get('sectors', []))} items")
    pos = data.get('rankedStocks', {}).get('POSITION', [])
    print(f"     POSITION stocks: {len(pos)} items")
    for s in pos:
        stock = s.get('stock', {})
        rec = s.get('recommendation', {})
        print(f"       {stock.get('symbol')}: Score={s.get('overallScore')}, Action={rec.get('action')}, Price={stock.get('currentPrice')}")
    
    swing = data.get('rankedStocks', {}).get('SWING', [])
    lt = data.get('rankedStocks', {}).get('LONG_TERM', [])
    print(f"     SWING stocks: {len(swing)} items")
    print(f"     LONG_TERM stocks: {len(lt)} items")

print("\n" + "=" * 50)
print("  Health Check Complete!")
print("=" * 50)
