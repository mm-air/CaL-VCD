from __future__ import annotations

import csv
import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {path}")


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(jsonable(row), ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(jsonable(row), ensure_ascii=False) + "\n")
    print(f"Saved: {path}")


def write_summary_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys = sorted({key for row in rows for key in row})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {path}")


def read_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}")
        return data

    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def csv_list(value: Any, cast=str) -> List[Any]:
    if isinstance(value, (list, tuple)):
        return [cast(item) for item in value]
    return [cast(item.strip()) for item in str(value).split(",") if item.strip()]


def compact_text(value: Any, max_chars: int = 120) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip()
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}...<truncated len={len(text)}>"


def looks_like_long_embedded_payload(value: Any, min_len: int = 500) -> bool:
    if not isinstance(value, str):
        return False
    text = re.sub(r"\s+", "", value.strip())
    if len(text) < min_len:
        return False
    if text.startswith("data:image"):
        return True
    allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
    sample = text[:2000]
    return sum(char in allowed for char in sample) / max(1, len(sample)) > 0.95


def safe_short_id(value: Any, fallback: str) -> str:
    if value is None or isinstance(value, (dict, list, tuple)):
        return fallback
    text = str(value).strip()
    if not text or looks_like_long_embedded_payload(text, min_len=200):
        return fallback
    return compact_text(text, 80)


def normalise_yes_no(text: str) -> str:
    first = re.split(r"[.\n]", str(text).strip(), maxsplit=1)[0]
    first = first.replace(",", " ").strip().lower()
    words = re.findall(r"[a-z']+", first)
    if not words:
        return "No"
    if words[0] in {"yes", "yeah", "yep"}:
        return "Yes"
    if words[0] in {"no", "nope"}:
        return "No"
    if "no" in words or "not" in words or "n't" in first:
        return "No"
    if "yes" in words:
        return "Yes"
    return "Yes"


def label_to_int(label: Any) -> Optional[int]:
    if label is None:
        return None
    text = str(label).strip().lower()
    text = re.sub(r"^[\s'\"`]+|[\s'\"`.,;:!?]+$", "", text)
    compact = re.sub(r"[^a-z0-9]+", "", text)
    if compact in {"yes", "y", "true", "1"}:
        return 1
    if compact in {"no", "n", "false", "0"}:
        return 0
    return None


def yes_no_counts(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    tp = fp = tn = fn = valid = 0
    for row in rows:
        pred = label_to_int(row.get("prediction_norm"))
        label = label_to_int(row.get("label"))
        if pred is None or label is None:
            continue
        valid += 1
        if pred == 1 and label == 1:
            tp += 1
        elif pred == 1 and label == 0:
            fp += 1
        elif pred == 0 and label == 0:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "num_examples": valid,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Accuracy": (tp + tn) / valid if valid else 0.0,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Yes_ratio": (tp + fp) / valid if valid else 0.0,
    }


def render_prompt(question: Any, benchmark_config: Dict[str, Any], prompts: Dict[str, str]) -> str:
    style = str(benchmark_config["prompt_style"])
    if style not in prompts:
        raise KeyError(f"Unknown prompt_style={style!r}; available={sorted(prompts)}")
    return str(prompts[style]).format(question=str(question).strip())


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    output = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(output.get(key), dict):
            output[key] = deep_merge(output[key], value)
        else:
            output[key] = deepcopy(value)
    return output


def resolve_path(value: Any, base_dir: Path) -> Path:
    expanded = Path(os.path.expandvars(str(value))).expanduser()
    return expanded if expanded.is_absolute() else (base_dir / expanded).resolve()


def _resolve_paths(paths: Dict[str, Any], base_dir: Path) -> Dict[str, Any]:
    resolved: Dict[str, Any] = {}
    for key, value in paths.items():
        if isinstance(value, dict):
            resolved[key] = _resolve_paths(value, base_dir)
        elif value is None:
            resolved[key] = None
        else:
            resolved[key] = resolve_path(value, base_dir)
    return resolved


def load_benchmark_config(
    config_path: Path,
    benchmark: str,
    variant: Optional[str] = None,
) -> tuple[Dict[str, Any], Dict[str, str], Dict[str, Any]]:
    config_path = Path(config_path).expanduser().resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if benchmark not in raw.get("benchmarks", {}):
        raise KeyError(
            f"Benchmark {benchmark!r} is not configured in {config_path}. "
            f"Available: {sorted(raw.get('benchmarks', {}))}"
        )

    benchmark_config = deepcopy(raw["benchmarks"][benchmark])
    variants = benchmark_config.pop("variants", None)
    default_variant = benchmark_config.pop("default_variant", None)
    selected_variant = variant or default_variant
    if variants:
        if selected_variant is None:
            raise ValueError(f"Benchmark {benchmark!r} requires a variant.")
        if selected_variant not in variants:
            raise KeyError(
                f"Unknown variant {selected_variant!r} for {benchmark!r}; "
                f"available={sorted(variants)}"
            )
        benchmark_config = deep_merge(benchmark_config, variants[selected_variant])
    elif variant is not None:
        raise ValueError(f"Benchmark {benchmark!r} does not define variants.")

    benchmark_config["name"] = benchmark
    benchmark_config["variant"] = selected_variant
    benchmark_config["config_file"] = config_path
    benchmark_config["config_dir"] = config_path.parent
    benchmark_config["paths"] = _resolve_paths(
        benchmark_config.get("paths", {}),
        config_path.parent,
    )

    prompts = dict(raw.get("prompts", {}))
    required = ["module", "prompt_style", "max_new_tokens", "visual_null_profile"]
    missing = [key for key in required if key not in benchmark_config]
    if missing:
        raise KeyError(f"Benchmark {benchmark!r} is missing configuration keys: {missing}")
    if benchmark_config["prompt_style"] not in prompts:
        raise KeyError(
            f"Prompt style {benchmark_config['prompt_style']!r} is not defined "
            f"in the prompts section."
        )
    if int(benchmark_config["max_new_tokens"]) < 1:
        raise ValueError("max_new_tokens must be at least 1")
    return benchmark_config, prompts, raw


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    return value
