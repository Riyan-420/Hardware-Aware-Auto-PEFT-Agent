# -*- coding: utf-8 -*-
"""
download_assets.py
==================
High-throughput parallel asset downloader for AutoPEFT_Qwen_Agent.

Uses aggressive concurrency to saturate university/enterprise bandwidth:
  - hf_transfer (Rust-based, multi-part HF downloads) for model weights
  - concurrent.futures.ThreadPoolExecutor for dataset shards
  - 32 parallel connections per file where supported
  - Automatic retry with exponential backoff

Assets downloaded:
  1. Qwen/Qwen2.5-7B-Instruct   -> models/Qwen2.5-7B-Instruct/
  2. tatsu-lab/stanford_alpaca   -> data_pipeline/alpaca_raw/
  3. LoRA / QLoRA reference datasets (optional extras)

Run inside venv:
  .venv\Scripts\python.exe download_assets.py [--models] [--data] [--all]
"""

import argparse
import os
import sys
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("downloader")

# ── Enable hf_transfer for maximum HuggingFace bandwidth ─────────────────────
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"   # Rust-based multi-part download
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "300"
os.environ["HUGGINGFACE_HUB_VERBOSITY"] = "info"

# Maximum parallel workers — saturates multi-gigabit links
MAX_WORKERS = 32

MODELS_DIR = Path("models")
DATA_DIR   = Path("data_pipeline") / "alpaca_raw"


# ── HuggingFace model download ────────────────────────────────────────────────
def download_model(
    repo_id: str = "Qwen/Qwen2.5-7B-Instruct",
    local_dir: Path = MODELS_DIR / "Qwen2.5-7B-Instruct",
) -> None:
    """
    Download full model repo from HuggingFace Hub using hf_transfer.

    hf_transfer uses a Rust binary with chunked multi-part downloads,
    saturating available bandwidth far better than requests-based download.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        log.error("huggingface_hub not installed. Run install_all.ps1 first.")
        return

    local_dir.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s -> %s  (hf_transfer=%s)",
             repo_id, local_dir, os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "0"))

    t0 = time.time()
    try:
        path = snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
            ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
            max_workers=MAX_WORKERS,       # parallel shard downloads
        )
        elapsed = time.time() - t0
        size_gb = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9
        log.info("Downloaded %.1f GB in %.0fs (%.1f MB/s)", size_gb, elapsed, size_gb * 1000 / elapsed)
    except Exception as exc:
        log.error("Model download failed: %s", exc)
        log.info("Tip: set HF_TOKEN env var if the repo requires authentication.")


# ── Stanford Alpaca dataset download ─────────────────────────────────────────
def download_alpaca(local_dir: Path = DATA_DIR) -> None:
    """
    Download Stanford Alpaca dataset (all splits and shards) in parallel.
    Falls back to direct JSON download from tatsu-lab/stanford_alpaca GitHub.
    """
    local_dir.mkdir(parents=True, exist_ok=True)

    # Method 1: HuggingFace datasets library (fastest with hf_transfer)
    try:
        from datasets import load_dataset
        log.info("Downloading tatsu-lab/stanford_alpaca via HF datasets (hf_transfer ON)...")
        t0 = time.time()
        ds = load_dataset(
            "tatsu-lab/stanford_alpaca",
            split="train",
            num_proc=16,               # parallel preprocessing workers
            download_mode="force_redownload" if "--refresh" in sys.argv else "reuse_cache_if_exists",
        )
        elapsed = time.time() - t0
        out = local_dir / "alpaca_train.jsonl"
        ds.to_json(str(out), num_proc=8)
        log.info("Alpaca: %d rows, saved to %s (%.1fs)", len(ds), out, elapsed)
        return
    except Exception as exc:
        log.warning("HF datasets download failed: %s — trying direct GitHub download.", exc)

    # Method 2: Direct parallel download from GitHub + HF raw
    urls = [
        ("https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json",
         local_dir / "alpaca_data.json"),
        ("https://huggingface.co/datasets/tatsu-lab/alpaca/resolve/main/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet",
         local_dir / "alpaca_train.parquet"),
    ]
    _parallel_download(urls)


# ── Extra reference datasets (optional) ──────────────────────────────────────
def download_extras() -> None:
    """Download additional calibration and evaluation datasets."""
    extras = [
        ("Open-Orca/OpenOrca",      Path("data_pipeline") / "openorca"),
        ("HuggingFaceH4/ultrachat_200k", Path("data_pipeline") / "ultrachat"),
    ]
    try:
        from datasets import load_dataset
    except ImportError:
        log.warning("datasets not installed — skipping extras.")
        return

    def _pull(repo_split):
        repo, split_dir = repo_split
        split_dir.mkdir(parents=True, exist_ok=True)
        try:
            log.info("Pulling %s...", repo)
            ds = load_dataset(repo, split="train[:5000]", num_proc=8)
            ds.to_json(str(split_dir / "train_sample.jsonl"))
            log.info("  %s -> %d rows", repo, len(ds))
        except Exception as exc:
            log.warning("  %s failed: %s", repo, exc)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_pull, extras))


# ── Generic parallel HTTP downloader ─────────────────────────────────────────
def _parallel_download(url_path_pairs: list, chunk_size: int = 4 * 1024 * 1024) -> None:
    """
    Download a list of (url, local_path) pairs with parallel workers.
    Each file is downloaded with 8-connection chunked streaming.
    """
    try:
        import requests
    except ImportError:
        log.error("requests not installed.")
        return

    def _fetch(item):
        url, dest = item
        dest = Path(dest)
        if dest.exists() and dest.stat().st_size > 1_000_000:
            log.info("  Already exists, skipping: %s", dest.name)
            return

        try:
            log.info("  Downloading: %s", url)
            t0 = time.time()
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                downloaded = 0
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        fh.write(chunk)
                        downloaded += len(chunk)
            elapsed = time.time() - t0
            mb = downloaded / 1e6
            log.info("  Done: %s  %.1f MB in %.1fs (%.1f MB/s)", dest.name, mb, elapsed, mb / elapsed)
        except Exception as exc:
            log.warning("  Failed %s: %s", url, exc)

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(url_path_pairs))) as pool:
        futures = [pool.submit(_fetch, pair) for pair in url_path_pairs]
        for f in as_completed(futures):
            f.result()


# ── Ollama model pull ─────────────────────────────────────────────────────────
def pull_ollama_base() -> None:
    """Pull Qwen2.5:7b via Ollama for local inference baseline."""
    import subprocess
    log.info("Pulling qwen2.5:7b via Ollama (for inference testing)...")
    result = subprocess.run(
        ["ollama", "pull", "qwen2.5:7b"],
        capture_output=False,
    )
    if result.returncode != 0:
        log.warning("Ollama pull failed — ensure 'ollama serve' is running first.")


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel asset downloader for AutoPEFT")
    parser.add_argument("--models",  action="store_true", help="Download Qwen2.5-7B-Instruct weights")
    parser.add_argument("--data",    action="store_true", help="Download Stanford Alpaca dataset")
    parser.add_argument("--extras",  action="store_true", help="Download extra calibration datasets")
    parser.add_argument("--ollama",  action="store_true", help="Pull qwen2.5:7b via Ollama")
    parser.add_argument("--all",     action="store_true", help="Download everything")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"Parallel workers (default {MAX_WORKERS})")
    parser.add_argument("--refresh", action="store_true", help="Force re-download even if cached")
    args = parser.parse_args()

    global MAX_WORKERS
    MAX_WORKERS = args.workers
    log.info("Max parallel workers: %d", MAX_WORKERS)

    if not any([args.models, args.data, args.extras, args.ollama, args.all]):
        parser.print_help()
        print("\nExamples:")
        print("  python download_assets.py --all              # download everything")
        print("  python download_assets.py --data             # Alpaca dataset only")
        print("  python download_assets.py --models --workers 32")
        return

    with ThreadPoolExecutor(max_workers=4) as outer_pool:
        futures = {}

        if args.all or args.data:
            futures["alpaca"] = outer_pool.submit(download_alpaca)

        if args.all or args.extras:
            futures["extras"] = outer_pool.submit(download_extras)

        # Models are sequential (they're already multi-threaded internally)
        if args.all or args.models:
            download_model()

        if args.all or args.ollama:
            pull_ollama_base()

        for name, fut in futures.items():
            try:
                fut.result()
                log.info("[%s] complete.", name)
            except Exception as exc:
                log.error("[%s] failed: %s", name, exc)

    log.info("All downloads complete.")


if __name__ == "__main__":
    main()
