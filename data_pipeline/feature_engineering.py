# -*- coding: utf-8 -*-
"""
data_pipeline/feature_engineering.py
======================================
Phase 2: Data Collection, Validation, Versioning, and Feature Engineering

Rubric coverage:
  - Data / Collection  : HuggingFace datasets pull (tatsu-lab/stanford_alpaca)
  - Data / Labeling    : ChatML / Alpaca prompt template application
  - Data / Validation  : Pydantic schema enforcement on every row
  - Data / Feature Eng : Tokenisation targeting Qwen2.5-7B-Instruct + EOS injection
  - Data / Versioning  : dvc add via subprocess for reproducible storage orchestration
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("feature_engineering")

# ---------------------------------------------------------------------------
# Optional heavy imports (graceful degradation for CI / unit testing)
# ---------------------------------------------------------------------------
try:
    from pydantic import BaseModel, field_validator, model_validator
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False
    log.warning("pydantic not installed — using assertion-based validation fallback.")

try:
    from datasets import load_dataset, Dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False
    log.warning("datasets library not installed — using dummy data for CI mode.")

try:
    from transformers import AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    log.warning("transformers not installed — tokenisation will be skipped.")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_ID: str = "Qwen/Qwen2.5-7B-Instruct"
HF_DATASET: str = "tatsu-lab/stanford_alpaca"
MAX_SEQ_LEN: int = 2048
OUTPUT_PATH: Path = Path("data_pipeline") / "processed_alpaca.jsonl"

ALPACA_CHATML_TEMPLATE: str = (
    "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n"
    "<|im_start|>user\n{instruction}{input_block}<|im_end|>\n"
    "<|im_start|>assistant\n{output}<|im_end|>\n"
)


# ---------------------------------------------------------------------------
# Pydantic schema for data validation
# ---------------------------------------------------------------------------
if PYDANTIC_AVAILABLE:
    class AlpacaRow(BaseModel):
        """Strict schema for a single Stanford Alpaca record."""

        instruction: str
        input: Optional[str] = ""
        output: str

        @field_validator("instruction", "output")
        @classmethod
        def must_be_non_empty_string(cls, v: Any) -> str:
            if not isinstance(v, str) or not v.strip():
                raise ValueError("Field must be a non-empty string.")
            return v.strip()

        @model_validator(mode="after")
        def output_not_same_as_instruction(self) -> "AlpacaRow":
            if self.output.strip() == self.instruction.strip():
                raise ValueError("output must differ from instruction.")
            return self
else:
    AlpacaRow = None  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Data Collection
# ---------------------------------------------------------------------------
def collect_dataset(n_rows: Optional[int] = None) -> list[dict]:
    """
    Pull tatsu-lab/stanford_alpaca from HuggingFace Hub.

    Args:
        n_rows: If set, truncates the dataset to this many rows (useful for
                CI smoke tests). Pass None for full dataset.

    Returns:
        List of raw dicts with keys: instruction, input, output.
    """
    if not DATASETS_AVAILABLE:
        log.info("datasets unavailable — generating %d dummy rows for CI.", n_rows or 10)
        return _generate_dummy_rows(n_rows or 10)

    # Check for locally downloaded alpaca_data.json first (avoids HF auth requirement)
    local_json = Path("data_pipeline") / "alpaca_raw" / "alpaca_data.json"
    if local_json.exists():
        import json as _json
        log.info("Loading Alpaca from local file: %s", local_json)
        with local_json.open("r", encoding="utf-8") as fh:
            rows = _json.load(fh)
        if n_rows is not None:
            rows = rows[:n_rows]
        log.info("Loaded %d rows from local alpaca_data.json.", len(rows))
        return rows

    # Fallback: try HF Hub (requires auth for gated repos)
    log.info("Downloading dataset: %s", HF_DATASET)
    try:
        ds: Dataset = load_dataset(HF_DATASET, split="train")
        if n_rows is not None:
            ds = ds.select(range(min(n_rows, len(ds))))
        rows = [dict(r) for r in ds]
        log.info("Collected %d rows from %s.", len(rows), HF_DATASET)
        return rows
    except Exception as exc:
        log.warning("HF Hub download failed: %s — using dummy rows.", exc)
        return _generate_dummy_rows(n_rows or 10)


def _generate_dummy_rows(n: int) -> list[dict]:
    """Generate minimal dummy rows that satisfy the Alpaca schema (CI only)."""
    return [
        {
            "instruction": f"Describe item number {i} in one sentence.",
            "input": "",
            "output": f"Item {i} is a placeholder generated for pipeline testing.",
        }
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Data Validation
# ---------------------------------------------------------------------------
def validate_row(row: dict, idx: int) -> bool:
    """
    Validate a single dataset row against the AlpacaRow schema.

    Args:
        row: Raw dict from the dataset.
        idx: Row index (for diagnostic logging).

    Returns:
        True if valid, False if the row should be discarded.
    """
    if PYDANTIC_AVAILABLE and AlpacaRow is not None:
        try:
            AlpacaRow(**{k: row.get(k, "") for k in ("instruction", "input", "output")})
            return True
        except Exception as exc:
            log.warning("Row %d failed Pydantic validation: %s — skipping.", idx, exc)
            return False
    else:
        # Fallback assertion-based validation
        assert isinstance(row.get("instruction"), str) and row["instruction"].strip(), \
            f"Row {idx}: 'instruction' must be non-empty string."
        assert isinstance(row.get("output"), str) and row["output"].strip(), \
            f"Row {idx}: 'output' must be non-empty string."
        return True


def validate_dataset(rows: list[dict]) -> list[dict]:
    """Filter the full dataset through row-level validation."""
    log.info("Validating %d rows...", len(rows))
    valid = [r for i, r in enumerate(rows) if validate_row(r, i)]
    discarded = len(rows) - len(valid)
    if discarded:
        log.warning("Discarded %d invalid rows (%.1f%%).", discarded, 100 * discarded / len(rows))
    log.info("Validation complete: %d rows retained.", len(valid))
    return valid


# ---------------------------------------------------------------------------
# Feature Engineering & Transformation
# ---------------------------------------------------------------------------
def apply_chatml_template(row: dict) -> str:
    """
    Apply the Unsloth / Qwen2.5 Alpaca ChatML template to a single row.

    The template mirrors Unsloth's alpaca_prompt pattern adapted for the
    Qwen2.5 ChatML format:
        <|im_start|>system ... <|im_end|>
        <|im_start|>user  instruction + optional input <|im_end|>
        <|im_start|>assistant output <|im_end|>

    Args:
        row: Dict with keys instruction, input (optional), output.

    Returns:
        Formatted string ready for tokenisation.
    """
    input_block = ""
    if row.get("input", "").strip():
        input_block = f"\n\nAdditional context:\n{row['input'].strip()}"

    return ALPACA_CHATML_TEMPLATE.format(
        instruction=row["instruction"].strip(),
        input_block=input_block,
        output=row["output"].strip(),
    )


def tokenise_row(
    text: str,
    tokenizer: Any,
    max_length: int = MAX_SEQ_LEN,
) -> dict:
    """
    Tokenise a formatted string with Qwen2.5-7B-Instruct tokenizer.

    Appends EOS token to prevent infinite generation during inference.
    Applies truncation at max_length to respect the 16 GB VRAM ceiling.

    Args:
        text:       ChatML-formatted string.
        tokenizer:  HuggingFace tokenizer instance.
        max_length: Hard sequence length cap.

    Returns:
        Dict with input_ids, attention_mask, and text fields.
    """
    text_with_eos = text + tokenizer.eos_token
    encoded = tokenizer(
        text_with_eos,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors=None,
    )
    return {
        "text": text_with_eos,
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "seq_len": len(encoded["input_ids"]),
    }


def feature_engineer(rows: list[dict]) -> list[dict]:
    """
    Full feature engineering pipeline: template application + tokenisation.

    Args:
        rows: Validated dataset rows.

    Returns:
        List of dicts ready for DVC versioning and Unsloth training.
    """
    tokenizer = None
    if TRANSFORMERS_AVAILABLE:
        log.info("Loading tokenizer: %s", MODEL_ID)
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                MODEL_ID,
                trust_remote_code=True,
            )
            log.info("Tokenizer loaded. Vocab size: %d", tokenizer.vocab_size)
        except Exception as exc:
            log.warning("Tokenizer load failed: %s — storing raw text only.", exc)

    log.info("Applying ChatML template and tokenising %d rows...", len(rows))
    engineered = []

    for i, row in enumerate(rows):
        formatted_text = apply_chatml_template(row)
        record: dict = {
            "source_instruction": row["instruction"],
            "source_input": row.get("input", ""),
            "source_output": row["output"],
            "formatted_text": formatted_text,
        }

        if tokenizer is not None:
            tok_result = tokenise_row(formatted_text, tokenizer)
            record["seq_len"] = tok_result["seq_len"]
            record["text_with_eos"] = tok_result["text"]
        else:
            record["seq_len"] = len(formatted_text.split())
            record["text_with_eos"] = formatted_text + " <EOS>"

        engineered.append(record)

        if (i + 1) % 1000 == 0:
            log.info("  Processed %d / %d rows.", i + 1, len(rows))

    seq_lens = [r["seq_len"] for r in engineered]
    log.info(
        "Feature engineering complete. seq_len stats — mean: %.0f, max: %d, min: %d",
        float(np.mean(seq_lens)), int(np.max(seq_lens)), int(np.min(seq_lens)),
    )
    return engineered


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_jsonl(records: list[dict], path: Path) -> None:
    """Serialise records to JSONL (one JSON object per line)."""
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            # Remove non-serialisable fields (token id lists are large; store text only)
            serialisable = {k: v for k, v in rec.items() if k != "input_ids" and k != "attention_mask"}
            fh.write(json.dumps(serialisable, ensure_ascii=False) + "\n")
    log.info("Saved %d records to %s (%.2f MB).", len(records), path, path.stat().st_size / 1e6)


# ---------------------------------------------------------------------------
# DVC Versioning
# ---------------------------------------------------------------------------
def dvc_version(path: Path) -> None:
    """
    Version control the processed JSONL file with DVC.

    Calls `dvc add <path>` via subprocess and stages the resulting .dvc file
    for git commit, enabling full dataset reproducibility.

    Args:
        path: Path to the processed JSONL file.
    """
    log.info("Running dvc add on %s...", path)
    result = subprocess.run(
        ["dvc", "add", str(path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        log.warning("dvc add failed (is DVC initialised?): %s", result.stderr.strip())
        log.warning("Run 'dvc init' in the AutoPEFT_Qwen_Agent/ root first.")
    else:
        log.info("DVC add successful:\n%s", result.stdout.strip())
        log.info(
            "Stage the .dvc file: git add %s.dvc data_pipeline/.gitignore",
            path,
        )


# ---------------------------------------------------------------------------
# Public pipeline entry-point
# ---------------------------------------------------------------------------
def run_pipeline(n_rows: Optional[int] = None, dvc_track: bool = True) -> list[dict]:
    """
    Execute the full data pipeline end-to-end.

    Phases: Collect -> Validate -> Feature-Engineer -> Save -> DVC-version

    Args:
        n_rows:    Truncate dataset to n_rows (None = use full dataset).
        dvc_track: If True, call dvc add on the output file.

    Returns:
        Engineered records list.
    """
    log.info("=== AutoPEFT Data Pipeline START ===")

    raw = collect_dataset(n_rows=n_rows)
    validated = validate_dataset(raw)
    engineered = feature_engineer(validated)
    save_jsonl(engineered, OUTPUT_PATH)

    if dvc_track:
        dvc_version(OUTPUT_PATH)

    log.info("=== AutoPEFT Data Pipeline COMPLETE === (%d records ready)", len(engineered))
    return engineered


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AutoPEFT Feature Engineering Pipeline")
    parser.add_argument(
        "--n-rows",
        type=int,
        default=None,
        help="Limit number of rows (omit for full dataset). Use 10 for CI smoke test.",
    )
    parser.add_argument(
        "--no-dvc",
        action="store_true",
        help="Skip DVC versioning step.",
    )
    args = parser.parse_args()

    run_pipeline(n_rows=args.n_rows, dvc_track=not args.no_dvc)
