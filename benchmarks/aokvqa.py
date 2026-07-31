from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

from .common import load_json, render_prompt, save_json


def normalise_answer(text: Any) -> str:
    answer = re.sub(r"\s+", " ", str(text).strip().lower())
    answer = answer.strip("\"'`")
    return re.sub(r"[.!?,;:]+$", "", answer).strip()


def annotation_file(config: Dict[str, Any]) -> Path:
    split = str(config.get("split", "val"))
    version = str(config.get("version", "v1p0"))
    explicit = config["paths"].get("annotation_file")
    if explicit is not None:
        return explicit
    return config["paths"]["annotations_dir"] / f"aokvqa_{version}_{split}.json"


def load_raw(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    path = annotation_file(config)
    if not path.exists():
        raise FileNotFoundError(f"A-OKVQA annotation file not found: {path}")
    rows = load_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected an A-OKVQA JSON list in {path}")
    return rows


def load_examples(
    config: Dict[str, Any],
    cache_dir: Path,
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    del cache_dir, max_items
    split = str(config.get("split", "val"))
    image_split = "test" if split.startswith("test") else split
    coco_root = config["paths"]["coco_root"]

    examples: List[Dict[str, Any]] = []
    for position, row in enumerate(load_raw(config)):
        question_id = str(row.get("question_id", position))
        image_id = int(row["image_id"])
        image_path = coco_root / f"{image_split}2017" / f"{image_id:012d}.jpg"
        examples.append({
            "id": question_id,
            "question_id": question_id,
            "benchmark": "aokvqa",
            "subset": split,
            "category": "direct_answer",
            "image": image_path.name,
            "image_id": image_id,
            "image_path": image_path,
            "question": str(row["question"]),
            "label": None,
            "direct_answers": list(row.get("direct_answers") or []),
            "difficult_direct_answer": bool(row.get("difficult_direct_answer", False)),
            "choices": list(row.get("choices") or []),
            "correct_choice_idx": row.get("correct_choice_idx"),
            "answer_style": config["prompt_style"],
            "raw": row,
        })
    return examples


def build_prompt(example: Dict[str, Any], config: Dict[str, Any], prompts: Dict[str, str]) -> str:
    return render_prompt(example["question"], config, prompts)


def prepare_prediction(example: Dict[str, Any], response: str, config: Dict[str, Any]) -> Dict[str, Any]:
    del config
    return {
        "question_id": str(example.get("question_id", example.get("id"))),
        "image_id": example.get("image_id"),
        "direct_answers": example.get("direct_answers", []),
        "difficult_direct_answer": example.get("difficult_direct_answer", False),
        "prediction_norm": normalise_answer(response),
    }


def save_outputs(rows: List[Dict[str, Any]], out_dir: Path, method: str, config: Dict[str, Any]) -> None:
    del config
    predictions = {
        str(row.get("question_id", row.get("id"))): {
            "direct_answer": row.get("prediction_norm", normalise_answer(row.get("response", "")))
        }
        for row in rows
    }
    save_json(out_dir / f"{method}_aokvqa_predictions.json", predictions)


def calculate_score(
    dataset: List[Dict[str, Any]],
    predictions: Dict[str, str],
    split: str,
) -> Dict[str, Any]:
    evaluable = [
        row for row in dataset
        if not bool(row.get("difficult_direct_answer", False))
    ]
    scores: List[float] = []
    matched = 0
    for row in evaluable:
        question_id = str(row["question_id"])
        if question_id not in predictions:
            scores.append(0.0)
            continue
        matched += 1
        num_matches = sum(
            predictions[question_id] == answer
            for answer in list(row.get("direct_answers") or [])
        )
        scores.append(min(1.0, num_matches / 3.0))

    accuracy = sum(scores) / len(scores) * 100.0 if scores else 0.0
    return {
        "benchmark": "aokvqa",
        "subset": "direct_answer",
        "split": split,
        "num_examples": len(evaluable),
        "num_predictions": matched,
        "Accuracy": accuracy / 100.0,
        "Accuracy_pct": accuracy,
        "scoring": "official_exact_match_min_1_num_matches_over_3",
        "prediction_preprocessing": "lowercase_strip_whitespace_quotes_terminal_punctuation",
        "difficult_direct_answers_excluded": True,
    }


def evaluate(
    rows: List[Dict[str, Any]],
    out_dir: Path,
    method: str,
    config: Dict[str, Any],
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    dataset = load_raw(config)
    if max_items is not None:
        dataset = dataset[:max_items]
    predictions = {
        str(row.get("question_id", row.get("id"))): row.get(
            "prediction_norm",
            normalise_answer(row.get("response", "")),
        )
        for row in rows
    }
    result = calculate_score(dataset, predictions, str(config.get("split", "val")))
    save_json(out_dir / f"{method}_aokvqa_eval.json", [result])
    return [{"method": method, **result}]
