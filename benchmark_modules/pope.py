from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from .common import csv_list, normalise_yes_no, read_json_or_jsonl, render_prompt, save_json, write_jsonl, yes_no_counts


def load_examples(
    config: Dict[str, Any],
    cache_dir: Path,
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    del cache_dir, max_items
    annotations_dir = config["paths"]["annotations_dir"]
    image_dir = config["paths"]["image_dir"]
    splits = csv_list(config.get("splits", ["random", "popular", "adversarial"]))

    examples: List[Dict[str, Any]] = []
    for split in splits:
        candidates = [
            annotations_dir / f"coco_pope_{split}.json",
            annotations_dir / f"pope_{split}.json",
            annotations_dir / f"{split}.json",
        ]
        path = next((candidate for candidate in candidates if candidate.exists()), None)
        if path is None:
            raise FileNotFoundError(
                f"Could not find POPE split {split!r} under {annotations_dir}. "
                f"Tried: {candidates}"
            )
        for row in read_json_or_jsonl(path):
            image_name = row.get("image") or row.get("image_path") or row.get("file_name")
            question = row.get("text") or row.get("question") or row.get("query")
            label = row.get("label") or row.get("answer")
            if image_name is None or question is None:
                raise ValueError(f"Malformed POPE row in {path}: {row}")
            examples.append({
                "id": f"{split}_{row.get('question_id', len(examples) + 1)}",
                "benchmark": "pope",
                "subset": split,
                "category": split,
                "image": image_name,
                "image_path": image_dir / image_name,
                "question": question,
                "label": label,
                "answer_style": config["prompt_style"],
                "raw": row,
            })
    return examples


def build_prompt(example: Dict[str, Any], config: Dict[str, Any], prompts: Dict[str, str]) -> str:
    return render_prompt(example["question"], config, prompts)


def prepare_prediction(example: Dict[str, Any], response: str, config: Dict[str, Any]) -> Dict[str, Any]:
    del example, config
    return {"prediction_norm": normalise_yes_no(response)}


def save_outputs(rows: List[Dict[str, Any]], out_dir: Path, method: str, config: Dict[str, Any]) -> None:
    del config
    answers = [
        {"question": row["question"], "answer": row.get("prediction_norm", row["response"])}
        for row in rows
    ]
    write_jsonl(out_dir / f"{method}_pope_answers.jsonl", answers)


def evaluate(
    rows: List[Dict[str, Any]],
    out_dir: Path,
    method: str,
    config: Dict[str, Any],
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    del config, max_items
    summary: List[Dict[str, Any]] = []
    for subset in sorted({row.get("subset") for row in rows}):
        subset_rows = [row for row in rows if row.get("subset") == subset]
        summary.append({"benchmark": "pope", "subset": subset, **yes_no_counts(subset_rows)})
    summary.append({"benchmark": "pope", "subset": "overall", **yes_no_counts(rows)})
    save_json(out_dir / f"{method}_pope_eval.json", summary)
    return [{"method": method, **row} for row in summary]
