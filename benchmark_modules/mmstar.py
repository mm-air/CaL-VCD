from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .common import read_json_or_jsonl, render_prompt, save_json, write_jsonl


SCORE_TEMPLATE: Dict[str, Dict[str, int]] = {
    "coarse perception": {
        "image scene and topic": 0,
        "image style & quality": 0,
        "image emotion": 0,
    },
    "fine-grained perception": {
        "object counting": 0,
        "recognition": 0,
        "localization": 0,
    },
    "instance reasoning": {
        "single-instance reasoning": 0,
        "cross-instance attribute reasoning": 0,
        "cross-instance relation reasoning": 0,
    },
    "logical reasoning": {
        "code & sequence reasoning": 0,
        "diagram reasoning": 0,
        "common reasoning": 0,
    },
    "science & technology": {
        "biology & chemistry & physics": 0,
        "electronics & energy & mechanical eng.": 0,
        "geography & earth science & agriculture": 0,
    },
    "math": {
        "geometry": 0,
        "numeric commonsense and calculation": 0,
        "statistical reasoning": 0,
    },
}


def resolve_image_path(
    raw_value: Any,
    annotation_path: Path,
    image_root: Optional[Path],
) -> Path:
    if raw_value is None:
        raise ValueError(f"Missing image value in dataset row from {annotation_path}")
    candidate = Path(str(raw_value).strip()).expanduser()
    candidates = [candidate]
    if not candidate.is_absolute():
        candidates.extend([annotation_path.parent / candidate])
        if image_root is not None:
            candidates.extend([image_root / candidate, image_root / candidate.name])

    seen = set()
    for path in candidates:
        key = str(path)
        if key not in seen and path.exists():
            return path
        seen.add(key)
    if image_root is not None:
        return image_root / candidate.name
    return candidate if candidate.is_absolute() else annotation_path.parent / candidate


def load_examples(
    config: Dict[str, Any],
    cache_dir: Path,
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    del cache_dir, max_items
    annotation_file = config["paths"]["annotation_file"]
    image_dir = config["paths"].get("image_dir")
    if not annotation_file.exists():
        raise FileNotFoundError(f"MMStar annotation file not found: {annotation_file}")

    examples: List[Dict[str, Any]] = []
    for position, row in enumerate(read_json_or_jsonl(annotation_file)):
        question = row.get("question")
        answer = row.get("answer")
        if question is None or answer is None:
            raise ValueError(f"Malformed MMStar row at position {position}: {row}")

        meta = row.get("meta_info") if isinstance(row.get("meta_info"), dict) else {}
        raw_image = row.get("image_path") or row.get("image") or meta.get("image_path")
        image_path = resolve_image_path(raw_image, annotation_file, image_dir)
        examples.append({
            "id": row.get("index", row.get("id", position)),
            "benchmark": "mmstar",
            "subset": row.get("category"),
            "category": row.get("category"),
            "l2_category": row.get("l2_category"),
            "bench": row.get("bench") or meta.get("source") or "MMStar",
            "image": str(raw_image) if raw_image is not None else image_path.name,
            "image_path": image_path,
            "question": str(question),
            "label": str(answer),
            "answer_style": config["prompt_style"],
            "raw": row,
        })
    return examples


def build_prompt(example: Dict[str, Any], config: Dict[str, Any], prompts: Dict[str, str]) -> str:
    return render_prompt(example["question"], config, prompts)


def prediction_letter(prediction: Any) -> str:
    value = str(prediction).lower().strip().replace("\n", " ")
    try:
        if value and value[0] in "abcd":
            return value[0].upper()
        if len(value) > 1 and value[0] == "(" and value[1] in "abcd":
            return value[1].upper()
        if value.startswith("option ") and len(value) > 7 and value[7] in "abcd":
            return value[7].upper()
        if value.startswith("the answer is ") and len(value) > 14 and value[14] in "abcd":
            return value[14].upper()
    except Exception:
        pass
    return ""


def official_correct(prediction: Any, answer: Any) -> bool:
    value = str(prediction).lower().strip().replace("\n", " ")
    target = str(answer).lower().strip().replace("\n", " ")
    try:
        return (
            target == value[0]
            or (value[0] == "(" and target == value[1])
            or (value[0:7] == "option " and target == value[7])
            or (value[0:14] == "the answer is " and target == value[14])
        )
    except Exception:
        return False


def prepare_prediction(example: Dict[str, Any], response: str, config: Dict[str, Any]) -> Dict[str, Any]:
    del config
    return {
        "l2_category": example.get("l2_category"),
        "bench": example.get("bench", "MMStar"),
        "prediction_norm": prediction_letter(response),
    }


def write_official_xlsx(path: Path, rows: List[Dict[str, Any]]) -> bool:
    try:
        from openpyxl import Workbook
    except Exception as exc:
        print(f"WARNING: could not write MMStar xlsx ({type(exc).__name__}: {exc})")
        return False

    columns = [
        "index", "question", "answer", "prediction",
        "bench", "category", "l2_category", "image",
    ]
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "MMStar"
    worksheet.append(columns)
    for row in rows:
        worksheet.append([
            row.get("id"),
            row.get("question"),
            row.get("label"),
            row.get("response"),
            row.get("bench", "MMStar"),
            row.get("category"),
            row.get("l2_category"),
            row.get("image"),
        ])
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    print(f"Saved: {path}")
    return True


def save_outputs(rows: List[Dict[str, Any]], out_dir: Path, method: str, config: Dict[str, Any]) -> None:
    del config
    official_rows = [{
        "index": row.get("id"),
        "question": row.get("question"),
        "answer": row.get("label"),
        "prediction": row.get("response"),
        "prediction_norm": row.get("prediction_norm"),
        "bench": row.get("bench", "MMStar"),
        "category": row.get("category"),
        "l2_category": row.get("l2_category"),
        "image": row.get("image"),
    } for row in rows]
    save_json(out_dir / f"{method}_mmstar_official.json", official_rows)
    write_jsonl(out_dir / f"{method}_mmstar_official.jsonl", official_rows)
    write_official_xlsx(out_dir / f"{method}_mmstar_official.xlsx", rows)


def calculate_scores(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    correct = {key: dict(value) for key, value in SCORE_TEMPLATE.items()}
    counts = {key: dict(value) for key, value in SCORE_TEMPLATE.items()}

    for row in rows:
        category = str(row.get("category"))
        l2_category = str(row.get("l2_category"))
        if category not in counts or l2_category not in counts[category]:
            raise ValueError(
                f"Unknown MMStar category pair: {category!r}, {l2_category!r}"
            )
        counts[category][l2_category] += 1
        if official_correct(row.get("response", ""), row.get("label", "")):
            correct[category][l2_category] += 1

    scores: Dict[str, float] = {"final score": 0.0}
    summary: List[Dict[str, Any]] = []
    total_correct = total_count = 0

    for category, l2_values in correct.items():
        category_correct = category_count = 0
        for l2_category, num_correct in l2_values.items():
            num_total = counts[category][l2_category]
            accuracy = float(num_correct) / num_total if num_total else 0.0
            scores[f"{category}({l2_category})"] = accuracy
            summary.append({
                "benchmark": "mmstar",
                "subset": l2_category,
                "category": category,
                "l2_category": l2_category,
                "num_examples": num_total,
                "num_correct": num_correct,
                "Accuracy": accuracy,
                "Accuracy_pct": 100.0 * accuracy,
            })
            category_correct += num_correct
            category_count += num_total

        scores[category] = float(category_correct) / 250.0
        observed = float(category_correct) / category_count if category_count else 0.0
        summary.append({
            "benchmark": "mmstar",
            "subset": category,
            "category": category,
            "num_examples": category_count,
            "num_correct": category_correct,
            "Accuracy": observed,
            "Accuracy_pct": 100.0 * observed,
            "Official_fixed_denominator_score": scores[category],
        })
        total_correct += category_correct
        total_count += category_count

    scores["final score"] = float(total_correct) / 1500.0
    observed = float(total_correct) / total_count if total_count else 0.0
    summary.append({
        "benchmark": "mmstar",
        "subset": "overall",
        "num_examples": total_count,
        "num_correct": total_correct,
        "Accuracy": observed,
        "Accuracy_pct": 100.0 * observed,
        "Official_final_score": scores["final score"],
        "official_full_denominator": 1500,
    })
    return summary, scores


def evaluate(
    rows: List[Dict[str, Any]],
    out_dir: Path,
    method: str,
    config: Dict[str, Any],
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    del config, max_items
    summary, scores = calculate_scores(rows)
    save_json(out_dir / f"{method}_mmstar_eval.json", summary)
    save_json(out_dir / f"{method}_mmstar_official_score.json", scores)
    return [{"method": method, **row} for row in summary]
