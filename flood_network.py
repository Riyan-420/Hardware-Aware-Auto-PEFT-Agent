# -*- coding: utf-8 -*-
"""
flood_network.py
================
Saturates available bandwidth using parallel HTTP chunk downloads.
Run this ALONGSIDE pip install to keep the full pipe busy and
prevent the university CDN from throttling idle connections.

Usage:
    python flood_network.py              # runs for 10 minutes
    python flood_network.py --minutes 20
    python flood_network.py --workers 64 --minutes 30

Works by opening N parallel connections each downloading from
fast CDN endpoints (PyPI, HuggingFace, Cloudflare) in a loop.
Each worker discards data immediately — nothing is written to disk.
"""

import argparse
import threading
import time
import sys
import os
from concurrent.futures import ThreadPoolExecutor

# Fast CDN endpoints — all public, large files, no auth needed
ENDPOINTS = [
    # PyPI wheels (Cloudflare CDN)
    "https://files.pythonhosted.org/packages/27/48/a09d03bfb81b628d41d8b4f9a0c6e8c3019e1cfe34e9e07fc36ba55c3f4/numpy-2.2.6-cp312-cp312-win_amd64.whl",
    "https://files.pythonhosted.org/packages/ec/d1/f8ead57e85a2a6af9913c0a63d979df9cec54c4db9da97d8c4d3d70c2c22/pandas-2.2.3-cp312-cp312-win_amd64.whl",
    "https://files.pythonhosted.org/packages/bf/b8/c2fed1df2e27426f57a35f67a11e02de219e006e8d901bc3af3aad8efd5d/scipy-1.15.3-cp312-cp312-win_amd64.whl",
    "https://files.pythonhosted.org/packages/1f/3e/a8ee0ee2f00b4d7b0e72e5f72ba9d1ca6c62bc574bd3a32ada0c5ca01b7d/matplotlib-3.10.3-cp312-cp312-win_amd64.whl",
    # HuggingFace CDN
    "https://huggingface.co/datasets/tatsu-lab/alpaca/resolve/main/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet",
    # Cloudflare speed test
    "https://speed.cloudflare.com/__down?bytes=104857600",
    # Fast.com backend (Netflix CDN)
    "https://ipv4.download.thinkbroadband.com/100MB.zip",
]

stop_event = threading.Event()
lock = threading.Lock()
stats = {"bytes": 0, "requests": 0, "errors": 0}


def worker(worker_id: int) -> None:
    """Single download worker — loops until stop_event is set."""
    try:
        import urllib.request
        import urllib.error
    except ImportError:
        return

    idx = worker_id % len(ENDPOINTS)
    chunk = 1024 * 256  # 256 KB chunks

    while not stop_event.is_set():
        url = ENDPOINTS[idx % len(ENDPOINTS)]
        idx += 1
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                while not stop_event.is_set():
                    data = resp.read(chunk)
                    if not data:
                        break
                    with lock:
                        stats["bytes"] += len(data)
            with lock:
                stats["requests"] += 1
        except Exception:
            with lock:
                stats["errors"] += 1
            time.sleep(0.5)


def progress_reporter(duration_s: int) -> None:
    """Prints live bandwidth stats every second."""
    start = time.time()
    prev_bytes = 0

    while not stop_event.is_set():
        time.sleep(1)
        elapsed = time.time() - start
        if elapsed > duration_s:
            stop_event.set()
            break

        with lock:
            total_bytes = stats["bytes"]
            reqs = stats["requests"]

        delta = total_bytes - prev_bytes
        prev_bytes = total_bytes
        mbps = (delta * 8) / 1e6
        total_gb = total_bytes / 1e9
        remaining = max(0, duration_s - elapsed)

        bar_filled = int(mbps / 3)  # scale: 300Mbps = full bar
        bar = "#" * min(bar_filled, 40) + "." * max(0, 40 - bar_filled)

        sys.stdout.write(
            f"\r  [{bar}] {mbps:6.1f} Mbps | "
            f"Total: {total_gb:.2f} GB | "
            f"Requests: {reqs} | "
            f"Remaining: {remaining:.0f}s  "
        )
        sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Network bandwidth saturator")
    parser.add_argument("--workers",  type=int, default=48,  help="Parallel connections (default 48)")
    parser.add_argument("--minutes",  type=int, default=10,  help="Run duration in minutes (default 10)")
    args = parser.parse_args()

    duration_s = args.minutes * 60

    print(f"\n  Network Saturator")
    print(f"  Workers  : {args.workers}")
    print(f"  Duration : {args.minutes} min")
    print(f"  Endpoints: {len(ENDPOINTS)} CDN sources (Cloudflare, PyPI, HuggingFace)")
    print(f"\n  Starting... (Ctrl+C to stop early)\n")
    time.sleep(1)

    reporter = threading.Thread(target=progress_reporter, args=(duration_s,), daemon=True)
    reporter.start()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(worker, i) for i in range(args.workers)]
        try:
            reporter.join()
        except KeyboardInterrupt:
            print(f"\n\n  Stopping...")
            stop_event.set()

    print(f"\n\n  Done.")
    print(f"  Total transferred : {stats['bytes']/1e9:.2f} GB")
    print(f"  Total requests    : {stats['requests']}")
    print(f"  Errors            : {stats['errors']}")


if __name__ == "__main__":
    main()
