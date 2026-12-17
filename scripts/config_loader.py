"""
Centralized YAML configuration loader and validator.

Loads settings from config/config.yaml, validates required sections and value
constraints, resolves project-relative paths, and exposes cached accessors.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "config" / "config.yaml"

REQUIRED_SECTIONS = (
    "application",
    "paths",
    "ingestion",
    "embeddings",
    "vector_db",
    "retrieval",
    "reranker",
    "llm",
    "security",
    "evaluation",
    "logging",
)


class ConfigValidationError(ValueError):
    """Raised when config/config.yaml fails schema or constraint validation."""


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate structure, types, and numeric bounds of the loaded configuration."""
    if not isinstance(cfg, dict):
        raise ConfigValidationError("Configuration root must be a YAML mapping.")

    for section in REQUIRED_SECTIONS:
        if section not in cfg or not isinstance(cfg[section], dict):
            raise ConfigValidationError(f"Missing or invalid config section: '{section}'.")

    ing = cfg["ingestion"]
    if int(ing.get("chunk_size", 0)) <= 0:
        raise ConfigValidationError("ingestion.chunk_size must be > 0.")
    if int(ing.get("chunk_overlap", -1)) < 0 or int(ing["chunk_overlap"]) >= int(ing["chunk_size"]):
        raise ConfigValidationError("ingestion.chunk_overlap must be >= 0 and < ingestion.chunk_size.")
    if not ing.get("supported_formats"):
        raise ConfigValidationError("ingestion.supported_formats must be a non-empty list.")

    vdb = cfg["vector_db"]
    if not vdb.get("collection_name"):
        raise ConfigValidationError("vector_db.collection_name must be non-empty.")
    if int(vdb.get("vector_size", 0)) <= 0:
        raise ConfigValidationError("vector_db.vector_size must be > 0.")

    ret = cfg["retrieval"]
    if int(ret.get("top_k", 0)) <= 0 or int(ret.get("candidate_k", 0)) <= 0:
        raise ConfigValidationError("retrieval.top_k and retrieval.candidate_k must be > 0.")
    hybrid = ret.get("hybrid", {})
    strategy = hybrid.get("fusion_strategy", "rrf")
    if strategy not in ("rrf", "weighted"):
        raise ConfigValidationError(f"Invalid retrieval.hybrid.fusion_strategy: {strategy!r}.")
    sw = float(hybrid.get("semantic_weight", 0.5))
    bw = float(hybrid.get("bm25_weight", 0.5))
    if sw < 0 or bw < 0 or (sw + bw) <= 0:
        raise ConfigValidationError("retrieval.hybrid weights must be non-negative and sum > 0.")

    llm = cfg["llm"]
    temp = float(llm.get("temperature", 0.0))
    if not (0.0 <= temp <= 2.0):
        raise ConfigValidationError("llm.temperature must be between 0.0 and 2.0.")
    if int(llm.get("timeout_seconds", 0)) <= 0:
        raise ConfigValidationError("llm.timeout_seconds must be > 0.")

    sec = cfg["security"]
    if not sec.get("roles"):
        raise ConfigValidationError("security.roles must define at least one role.")

    ev = cfg["evaluation"]
    if not ev.get("k_values") or any(int(k) <= 0 for k in ev["k_values"]):
        raise ConfigValidationError("evaluation.k_values must contain positive integers.")

    return cfg


@lru_cache(maxsize=4)
def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load, validate, and cache configuration from YAML (with optional env override)."""
    env_override = os.getenv("SEKA_CONFIG_PATH")
    path = Path(config_path or env_override or DEFAULT_CONFIG_PATH)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return validate_config(raw)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (ROOT / p)


def get_path(key: str, cfg: dict[str, Any] | None = None) -> Path:
    """Return a resolved Path from the `paths` section of the configuration."""
    conf = cfg or load_config()
    if key not in conf["paths"]:
        raise KeyError(f"Unknown path key in config.yaml: {key!r}")
    return resolve_path(conf["paths"][key])
