"""JSON-safe saved image pipeline interface for a synthetic fixture."""
from __future__ import annotations
import json
from pathlib import Path
SCHEMA_VERSION = 1
RECORD_KEYS = {"record_id", "group_id", "pixels", "label"}
SPLITS = {"train": ["t010-01", "t010-02", "t010-04", "t010-05"], "validation": ["t010-03"], "test": ["t010-06"]}
DEFAULT_CONFIG = {"schema_version": 1, "input_shape": [4, 4], "pixel_range": [0, 255], "positive_score_threshold": 0.25}

def validate_records(records: list[dict]) -> None:
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty list")
    seen = set()
    for r in records:
        if not isinstance(r, dict) or set(r) != RECORD_KEYS:
            raise ValueError("each record must contain record_id, group_id, pixels, and label")
        for k in ("record_id", "group_id"):
            if not isinstance(r[k], str) or not r[k].strip():
                raise ValueError(f"{k} must be a non-empty string")
        if r["record_id"] in seen:
            raise ValueError("record_id values must be unique")
        seen.add(r["record_id"])
        p = r["pixels"]
        if not isinstance(p, list) or len(p) != 4 or any(not isinstance(row, list) or len(row) != 4 for row in p):
            raise ValueError("pixels must have shape 4x4")
        if any(type(v) is not int or not 0 <= v <= 255 for row in p for v in row):
            raise ValueError("pixels must be integers in [0, 255]")
        if type(r["label"]) is not int or r["label"] not in (0, 1):
            raise ValueError("label must be integer 0 or 1")
    if seen != {x for ids in SPLITS.values() for x in ids}:
        raise ValueError("fixture IDs must match explicit train/validation/test splits")
    if any(set(SPLITS[a]) & set(SPLITS[b]) for a,b in (("train","validation"),("train","test"),("validation","test"))):
        raise ValueError("split IDs must be disjoint")

def validate_config(c: dict) -> None:
    if not isinstance(c, dict) or set(c) != set(DEFAULT_CONFIG):
        raise ValueError("config must contain schema_version, input_shape, pixel_range, and positive_score_threshold")
    if type(c["schema_version"]) is not int or c["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"unsupported config schema_version: {c['schema_version']!r}")
    if c["input_shape"] != [4, 4]:
        raise ValueError("input_shape must be [4, 4]")
    if c["pixel_range"] != [0, 255]:
        raise ValueError("pixel_range must be [0, 255]")
    t = c["positive_score_threshold"]
    if type(t) not in (int, float) or not 0 <= t <= 1:
        raise ValueError("positive_score_threshold must be between 0 and 1")

def save_config(config: dict, path: Path) -> None:
    validate_config(config)
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    validate_config(config)
    return config

def predict(records: list[dict], config: dict) -> list[dict]:
    validate_records(records)
    validate_config(config)
    scale = 255 * config["input_shape"][0] * config["input_shape"][1]
    output = []
    for r in records:
        score = sum(v for row in r["pixels"] for v in row) / scale
        output.append({"record_id": r["record_id"], "score": score,
                       "label": int(score >= config["positive_score_threshold"])})
    return output

