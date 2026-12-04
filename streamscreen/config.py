"""Config loading: config.example.yaml provides defaults, config.yaml overrides."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "config.example.yaml"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path: str | Path | None = None) -> dict:
    cfg = yaml.safe_load(EXAMPLE.read_text())
    p = Path(path) if path else ROOT / "config.yaml"
    if p.exists():
        cfg = _merge(cfg, yaml.safe_load(p.read_text()) or {})
        cfg["_source"] = str(p)
    else:
        cfg["_source"] = str(EXAMPLE)
    return cfg
