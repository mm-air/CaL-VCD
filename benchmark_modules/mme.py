from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .common import label_to_int, normalise_yes_no, render_prompt, save_json, yes_no_counts


MME_PERCEPTION = {
    "existence", "count", "position", "color", "posters", "celebrity",
    "scene", "landmark", "artwork", "ocr", "OCR",
}
MME_COGNITION = {
    "commonsense_reasoning", "commonsense", "numerical_calculation",
    "text_translation", "code_reasoning",
}


def find_image(root: Path, category_dir: Path, image_name: str) -> Path:
    image_name = image_name.strip()
    candidates = [
        category_dir / image_name,
        root / image_name,
        root / "images" / image_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = list(root.rglob(Path(image_name).name))
    return matches[0] if matches else category_dir / image_name


def parse_line(
    line: str,
    default_image_name: Optional[str] = None,
) -> Optional[Tuple[str, str, str]]:
    raw = line.strip()
    if not raw:
        return None

    def clean_label(value: str) -> str:
        return value.strip().strip("'\"`.,;:!? ")

    def from_parts(parts: List[str]) -> Optional[Tuple[str, str, str]]:
        parts = [part.strip() for part in parts if part is not None and part.strip()]
        if len(parts) < 2:
            return None

        if re.search(r"\.(jpg|jpeg|png|bmp|webp)$", parts[0], flags=re.IGNORECASE):
            image_name = parts[0]
            search_start = 1
        else:
            if default_image_name is None:
                return None
            image_name = default_image_name
            search_start = 0

        label_index = None
        for index in range(len(parts) - 1, search_start - 1, -1):
            if label_to_int(parts[index]) is not None:
                label_index = index
                break
        if label_index is None or label_index <= search_start - 1:
            return None

        question = " ".join(parts[search_start:label_index]).strip()
        if not image_name or not question:
            return None
        return image_name, question, clean_label(parts[label_index])

    parsed = from_parts(raw.split("\t"))
    if parsed is not None:
        return parsed

    try:
        parsed = from_parts(next(csv.reader([raw])))
        if parsed is not None:
            return parsed
    except Exception:
        pass

    match = re.match(
        r"^\s*(\S+?\.(?:jpg|jpeg|png|bmp|webp))\s+(.+?)\s+"
        r"([Yy]es|[Nn]o|[Yy]|[Nn]|1|0|true|false)[\s'\"`.,;:!?]*$",
        raw,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1), match.group(2).strip(), clean_label(match.group(3))

    if default_image_name is not None:
        match = re.match(
            r"^\s*(.+?)\s+([Yy]es|[Nn]o|[Yy]|[Nn]|1|0|true|false)"
            r"[\s'\"`.,;:!?]*$",
            raw,
            flags=re.IGNORECASE,
        )
        if match:
            return default_image_name, match.group(1).strip(), clean_label(match.group(2))
    return None


def load_examples(
    config: Dict[str, Any],
    cache_dir: Path,
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    del cache_dir, max_items
    root = config["paths"]["root"]
    if not root.exists():
        raise FileNotFoundError(f"MME directory not found: {root}")

    annotation_files = sorted(path for path in root.rglob("*.txt") if path.is_file())
    if not annotation_files:
        raise FileNotFoundError(f"No MME .txt annotation files found under {root}")

    examples: List[Dict[str, Any]] = []
    for annotation_path in annotation_files:
        if annotation_path.name.lower() in {"readme.txt", "license.txt"}:
            continue

        category = annotation_path.parent.name
        if category.lower() in {"mme_benchmark_release_version", "mme"}:
            category = annotation_path.stem

        default_image_name = None
        for suffix in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            candidate = annotation_path.with_suffix(suffix)
            if candidate.exists():
                default_image_name = candidate.name
                break
        if default_image_name is None:
            default_image_name = annotation_path.with_suffix(".jpg").name

        with annotation_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line_no, line in enumerate(handle, start=1):
                parsed = parse_line(line, default_image_name=default_image_name)
                if parsed is None:
                    continue
                image_name, question, label = parsed
                examples.append({
                    "id": f"{category}_{annotation_path.stem}_{line_no}",
                    "benchmark": "mme",
                    "subset": category,
                    "category": category,
                    "image": image_name,
                    "image_path": find_image(root, annotation_path.parent, image_name),
                    "question": question,
                    "label": label,
                    "answer_style": config["prompt_style"],
                    "raw": {
                        "annotation_file": str(annotation_path),
                        "line_no": line_no,
                    },
                })

    if not examples:
        raise RuntimeError(
            f"Found .txt files under {root}, but no yes/no MME examples could be parsed."
        )
    return examples


def build_prompt(example: Dict[str, Any], config: Dict[str, Any], prompts: Dict[str, str]) -> str:
    question = str(example["question"]).strip()
    if "yes or no" not in question.lower():
        question = f"{question}\nPlease answer yes or no."
    return render_prompt(question, config, prompts)


def prepare_prediction(example: Dict[str, Any], response: str, config: Dict[str, Any]) -> Dict[str, Any]:
    del example, config
    return {"prediction_norm": normalise_yes_no(response)}


def save_outputs(rows: List[Dict[str, Any]], out_dir: Path, method: str, config: Dict[str, Any]) -> None:
    del config
    by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[str(row.get("category"))].append(row)

    answer_dir = out_dir / f"{method}_mme_answers"
    answer_dir.mkdir(parents=True, exist_ok=True)
    for category, category_rows in by_category.items():
        with (answer_dir / f"{category}.txt").open("w", encoding="utf-8") as handle:
            for row in category_rows:
                handle.write(
                    f"{row.get('image')}\t{row.get('question')}\t{row.get('label')}\t"
                    f"{row.get('prediction_norm', row.get('response'))}\n"
                )
    print(f"Saved: {answer_dir}")


def group_name(category: str) -> str:
    lower = str(category).lower()
    if lower in {value.lower() for value in MME_PERCEPTION}:
        return "perception"
    if lower in {value.lower() for value in MME_COGNITION}:
        return "cognition"
    return "other"


def evaluate(
    rows: List[Dict[str, Any]],
    out_dir: Path,
    method: str,
    config: Dict[str, Any],
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    del config, max_items
    summary: List[Dict[str, Any]] = []
    category_scores: List[Dict[str, Any]] = []

    for category in sorted({str(row.get("category")) for row in rows}):
        category_rows = [row for row in rows if str(row.get("category")) == category]
        counts = yes_no_counts(category_rows)
        by_image: Dict[str, List[bool]] = defaultdict(list)
        for row in category_rows:
            prediction = label_to_int(row.get("prediction_norm"))
            label = label_to_int(row.get("label"))
            if prediction is not None and label is not None:
                by_image[str(row.get("image"))].append(prediction == label)

        accuracy_plus = (
            sum(1 for values in by_image.values() if values and all(values)) / len(by_image)
            if by_image else 0.0
        )
        category_row = {
            "benchmark": "mme",
            "subset": category,
            "category": category,
            "mme_group": group_name(category),
            **counts,
            "Accuracy_plus": accuracy_plus,
            "MME_score": 100.0 * counts["Accuracy"] + 100.0 * accuracy_plus,
        }
        summary.append(category_row)
        category_scores.append(category_row)

    for group in ["perception", "cognition", "other"]:
        group_rows = [row for row in category_scores if row["mme_group"] == group]
        if group_rows:
            summary.append({
                "benchmark": "mme",
                "subset": f"{group}_total",
                "mme_group": group,
                "num_categories": len(group_rows),
                "MME_score": sum(float(row["MME_score"]) for row in group_rows),
                "Accuracy_mean": sum(float(row["Accuracy"]) for row in group_rows) / len(group_rows),
                "Accuracy_plus_mean": sum(float(row["Accuracy_plus"]) for row in group_rows) / len(group_rows),
            })

    summary.append({
        "benchmark": "mme",
        "subset": "overall_total",
        "num_categories": len(category_scores),
        "MME_score": sum(float(row["MME_score"]) for row in category_scores),
        "Accuracy_mean": (
            sum(float(row["Accuracy"]) for row in category_scores) / len(category_scores)
            if category_scores else 0.0
        ),
        "Accuracy_plus_mean": (
            sum(float(row["Accuracy_plus"]) for row in category_scores) / len(category_scores)
            if category_scores else 0.0
        ),
    })
    save_json(out_dir / f"{method}_mme_eval.json", summary)
    return [{"method": method, **row} for row in summary]
