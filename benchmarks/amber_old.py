#The official AMBER repo provides its own inference.py script. This script essentially calls that script

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from .common import load_json, render_prompt, save_json


def load_examples(
    config: Dict[str, Any],
    cache_dir: Path,
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    del cache_dir, max_items
    rows = load_json(config["paths"]["query_file"])
    image_dir = config["paths"]["image_dir"]
    answer_style = str(config["prompt_style"])
    examples: List[Dict[str, Any]] = []
    for item in rows:
        examples.append({
            "id": item.get("id", len(examples) + 1),
            "benchmark": "amber",
            "subset": config["evaluation_type"],
            "category": None,
            "image": item["image"],
            "image_path": image_dir / item["image"],
            "question": item["query"],
            "label": item.get("label"),
            "answer_style": answer_style,
            "raw": item,
        })
    return examples


def build_prompt(example: Dict[str, Any], config: Dict[str, Any], prompts: Dict[str, str]) -> str:
    return render_prompt(example["question"], config, prompts)


def prepare_prediction(example: Dict[str, Any], response: str, config: Dict[str, Any]) -> Dict[str, Any]:
    del example, response, config
    return {}


def save_outputs(rows: List[Dict[str, Any]], out_dir: Path, method: str, config: Dict[str, Any]) -> None:
    del rows, out_dir, method, config


def parse_metrics(stdout: str) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    section = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.endswith(":"):
            section = line[:-1].replace(" ", "_")
            continue
        match = re.match(r"^([A-Za-z][A-Za-z0-9 _/-]*):\s*([0-9.]+)$", line)
        if match:
            name = match.group(1).strip().replace(" ", "_")
            key = f"{section}_{name}" if section else name
            metrics[key] = float(match.group(2))
    return metrics


def evaluate(
    rows: List[Dict[str, Any]],
    out_dir: Path,
    method: str,
    config: Dict[str, Any],
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    del max_items
    task = str(config.get("task", config.get("variant", "generative")))
    pred_file = out_dir / f"{method}_{task}.json"
    save_json(pred_file, [{"id": row["id"], "response": row["response"]} for row in rows])

    result = subprocess.run(
        [
            sys.executable,
            "inference.py",
            "--inference_data",
            str(pred_file.resolve()),
            "--evaluation_type",
            str(config["evaluation_type"]),
        ],
        cwd=str(config["paths"]["evaluator_dir"]),
        text=True,
        capture_output=True,
    )
    payload = {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "metrics": parse_metrics(result.stdout),
    }
    save_json(out_dir / f"{method}_{task}_eval.json", payload)
    return [{
        "method": method,
        "benchmark": "amber",
        "task": task,
        "returncode": result.returncode,
        **payload["metrics"],
    }]
