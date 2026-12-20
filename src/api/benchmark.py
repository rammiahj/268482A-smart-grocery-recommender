"""API performance test (RQ5, serving side).

Part 1  In-process latency of each service function (no network), 1,000 random users:
        mean / p50 / p95 / p99 in milliseconds and single-thread throughput.
Part 2  End-to-end HTTP test against a real uvicorn server, /users/{id}/list,
        at concurrency 1, 4 and 16: requests per second and latency percentiles.

Outputs: reports/api_latency.csv, reports/api_throughput.csv, reports/figures/12_api_latency.png

Usage:
  python -m src.api.benchmark
  python -m src.api.benchmark --users 300 --requests 200     # quicker
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.api.service import GroceryService
from src.config import FIGURES_DIR, RANDOM_SEED, ROOT


def pct(a):
    a = np.asarray(a) * 1000
    return {"mean_ms": a.mean(), "p50_ms": np.percentile(a, 50), "p95_ms": np.percentile(a, 95),
            "p99_ms": np.percentile(a, 99)}


def in_process(svc: GroceryService, users) -> pd.DataFrame:
    funcs = {
        "shopping_list (LightGBM)": lambda u: svc.shopping_list(u),
        "recommendations (item CF)": lambda u: svc.recommendations(u, 10),
        "bought_together (rules)": lambda u: svc.bought_together_for_user(u, 10),
        "full_list (combined)": lambda u: svc.full_list(u),
    }
    rows = []
    for name, fn in funcs.items():
        fn(users[0])  # warm-up
        times = []
        for u in users:
            t0 = time.perf_counter(); fn(int(u)); times.append(time.perf_counter() - t0)
        rows.append({"function": name, "calls": len(users), **pct(times),
                     "throughput_per_s_single_thread": len(times) / sum(times)})
        print(f"{name:<28} p50 {rows[-1]['p50_ms']:.2f} ms  p95 {rows[-1]['p95_ms']:.2f} ms")
    return pd.DataFrame(rows)


def http_test(users, n_requests: int, port: int = 8765) -> pd.DataFrame:
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api.main:app", "--port", str(port),
                               "--log-level", "warning"], cwd=str(ROOT))
    base = f"http://127.0.0.1:{port}"
    try:
        t0 = time.time()
        while True:
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    print("server ready:", json.loads(r.read()))
                    break
            except Exception:
                if time.time() - t0 > 600 or server.poll() is not None:
                    raise RuntimeError("API server did not start")
                time.sleep(2)

        def one(u):
            t = time.perf_counter()
            with urllib.request.urlopen(f"{base}/users/{int(u)}/list", timeout=30) as r:
                r.read()
            return time.perf_counter() - t

        rows = []
        for conc in (1, 4, 16):
            batch = np.resize(users, n_requests)
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=conc) as ex:
                lat = list(ex.map(one, batch))
            wall = time.perf_counter() - start
            rows.append({"concurrency": conc, "requests": n_requests, "requests_per_s": n_requests / wall, **pct(lat)})
            print(f"HTTP concurrency {conc:>2}: {rows[-1]['requests_per_s']:.1f} req/s, p95 {rows[-1]['p95_ms']:.1f} ms")
        return pd.DataFrame(rows)
    finally:
        server.terminate()
        server.wait(timeout=30)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=1000)
    ap.add_argument("--requests", type=int, default=500)
    ap.add_argument("--skip-http", action="store_true")
    args = ap.parse_args()

    svc = GroceryService.load()
    print(f"service start-up (load models and data): {svc.load_seconds:.1f}s")
    users = np.random.default_rng(RANDOM_SEED).choice(svc.users, size=min(args.users, len(svc.users)), replace=False)

    lat = in_process(svc, users)
    lat["startup_seconds"] = svc.load_seconds
    lat.to_csv(ROOT / "reports" / "api_latency.csv", index=False)
    del svc

    if not args.skip_http:
        thr = http_test(users, args.requests)
        thr.to_csv(ROOT / "reports" / "api_throughput.csv", index=False)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    y = np.arange(len(lat))
    ax.barh(y - 0.2, lat["p50_ms"], 0.4, label="p50", color="#2E7D4F")
    ax.barh(y + 0.2, lat["p95_ms"], 0.4, label="p95", color="#A9B3AC")
    ax.set_yticks(y, lat["function"]); ax.invert_yaxis()
    ax.set_xlabel("latency per request (ms)"); ax.set_title("Service latency per function (in-process)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIGURES_DIR / "12_api_latency.png", dpi=150)
    print("\n", lat.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
