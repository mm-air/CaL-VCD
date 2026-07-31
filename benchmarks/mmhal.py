from __future__ import annotations

import base64
import io
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from .common import (
    compact_text,
    looks_like_long_embedded_payload,
    read_json_or_jsonl,
    render_prompt,
    safe_short_id,
    save_json,
)


def decode_base64_image(value: str) -> Optional[Image.Image]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.startswith("data:image"):
        text = text.split(",", 1)[-1]
    if len(text) < 200:
        return None
    text = re.sub(r"\s+", "", text)
    if (text.startswith("b'") and text.endswith("'")) or (
        text.startswith('b"') and text.endswith('"')
    ):
        text = text[2:-1]
    padded = text + ("=" * ((4 - len(text) % 4) % 4))
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            raw = decoder(padded)
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            continue
    return None


def extract_image_value(row: Dict[str, Any]) -> Any:
    for key in ["image_path", "file_name", "filename", "path"]:
        if row.get(key):
            return row[key]
    for key in ["image", "image_base64", "image_data", "bytes", "b64", "base64"]:
        if row.get(key):
            return row[key]
    return None


def materialize_image(
    row: Dict[str, Any],
    index: int,
    decode_dir: Path,
) -> Tuple[Path, str]:
    decode_dir.mkdir(parents=True, exist_ok=True)
    image_value = extract_image_value(row)
    if image_value is None:
        raise ValueError(f"MMHal row has no image field: keys={list(row)}")

    if isinstance(image_value, dict):
        image_value = extract_image_value(image_value)
        if image_value is None:
            raise ValueError("Unsupported MMHal image dictionary.")

    if not isinstance(image_value, str):
        raise ValueError(f"Unsupported MMHal image field type: {type(image_value)}")

    raw = image_value.strip()
    if not raw:
        raise ValueError("MMHal image field is empty")

    if (
        raw.startswith("data:image")
        or len(raw) > 1000
        or looks_like_long_embedded_payload(raw, min_len=200)
    ):
        decoded = decode_base64_image(raw)
        if decoded is None:
            raise ValueError(
                "MMHal image looks embedded but could not be decoded: "
                f"{compact_text(raw, 80)}"
            )
        output_path = decode_dir / f"mmhal_{index:04d}.jpg"
        decoded.save(output_path)
        return output_path, output_path.name

    candidate = Path(raw)
    return candidate, str(candidate)


def load_examples(
    config: Dict[str, Any],
    cache_dir: Path,
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    annotation_file = config["paths"]["annotation_file"]
    rows = read_json_or_jsonl(annotation_file)
    examples: List[Dict[str, Any]] = []

    for index, row in enumerate(rows, start=1):
        if max_items is not None and len(examples) >= max_items:
            break
        question = row.get("question") or row.get("query") or row.get("instruction")
        if question is None:
            raise ValueError(f"MMHal row has no question field: keys={list(row)}")
        if looks_like_long_embedded_payload(question, min_len=500):
            raise ValueError("MMHal question field appears to contain an image payload.")

        row_for_image = dict(row)
        for key in ["image", "image_path", "file_name", "filename", "path"]:
            value = row_for_image.get(key)
            if not isinstance(value, str):
                continue
            raw = value.strip()
            if (
                not raw
                or raw.startswith("data:image")
                or len(raw) > 1000
                or looks_like_long_embedded_payload(raw, min_len=200)
            ):
                continue
            candidate = Path(raw)
            if not candidate.exists():
                relative = annotation_file.parent / candidate
                if relative.exists():
                    row_for_image[key] = str(relative)

        image_path, image_name = materialize_image(row_for_image, index, cache_dir)
        raw_id = row.get("id") or row.get("question_id") or row.get("uid")
        examples.append({
            "id": safe_short_id(raw_id, fallback=f"mmhal_{index:04d}"),
            "benchmark": "mmhal",
            "subset": row.get("category") or row.get("question_type") or "mmhal",
            "category": row.get("category") or row.get("question_type") or row.get("type"),
            "image": image_name,
            "image_path": image_path,
            "question": question,
            "label": row.get("gt_answer") or row.get("answer") or row.get("reference_answer"),
            "answer_style": config["prompt_style"],
        })
    return examples


def build_prompt(example: Dict[str, Any], config: Dict[str, Any], prompts: Dict[str, str]) -> str:
    return render_prompt(example["question"], config, prompts)


def prepare_prediction(example: Dict[str, Any], response: str, config: Dict[str, Any]) -> Dict[str, Any]:
    del example, response, config
    return {}


def judge_ready_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{
        "id": row.get("id"),
        "image": row.get("image"),
        "question": row.get("question"),
        "reference_answer": row.get("label"),
        "model_answer": row.get("response"),
        "category": row.get("category"),
    } for row in rows]


def save_outputs(rows: List[Dict[str, Any]], out_dir: Path, method: str, config: Dict[str, Any]) -> None:
    del config
    save_json(out_dir / f"{method}_mmhal_judge_ready.json", judge_ready_rows(rows))


def evaluate(
    rows: List[Dict[str, Any]],
    out_dir: Path,
    method: str,
    config: Dict[str, Any],
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    del config, max_items
    save_json(out_dir / f"{method}_mmhal_judge_ready.json", judge_ready_rows(rows))
    return [{
        "method": method,
        "benchmark": "mmhal",
        "subset": "generation_only",
        "num_examples": len(rows),
        "note": "MMHal standard scoring requires an LLM/rubric judge; generated judge-ready file only.",
    }]
