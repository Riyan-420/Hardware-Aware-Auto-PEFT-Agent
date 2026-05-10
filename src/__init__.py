# -*- coding: utf-8 -*-
"""
AutoPEFT_Qwen_Agent.src
========================
Core modules for the Autonomous Auto-PEFT Agent targeting
NVIDIA RTX 5080 (Blackwell) and Intel Core Ultra 9 NPU.

Public API surface:
    config_space       - PEFT hyperparameter search space definitions
    telemetry_manager  - pynvml-based VRAM monitoring and ceiling enforcement
    surrogate_model    - MLP + GRU dual-head surrogate network (AutoPEFTSurrogate)
    bayesian_optimizer - BoTorch EI-per-unit-cost acquisition loop
    unsloth_trainer    - Unsloth 4-bit fine-tuning script with gradient checkpointing
    export_ipex_ollama - GGUF export and Intel NPU inference packaging
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("autopeft-qwen-agent")
except PackageNotFoundError:
    __version__ = "0.1.0-dev"

__all__ = [
    "config_space",
    "telemetry_manager",
    "surrogate_model",
    "bayesian_optimizer",
    "unsloth_trainer",
    "export_ipex_ollama",
]
