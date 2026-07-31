#!/usr/bin/env python
"""Universal CaL-VCD runner for AMBER, POPE, MME, CHAIR, MMHal, MMStar and A-OKVQA.

Benchmark loading, prompt construction, output formatting and deterministic
metrics remain centralized in this file. CaL-VCD method settings come from the
clean ``cal_vcd.py`` configuration and its benchmark profiles.
"""

import argparse
import base64
import csv
import contextlib
import io
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parent

from cal_vcd import CaLVCDConfig, generate

from model_adapters.llava_hf import LLaVAHFAdapter
from model_adapters.instructblip_hf import InstructBLIPHFAdapter
from model_adapters.minigpt4_official import MiniGPT4Adapter
from model_adapters.qwen3_vl_hf import Qwen3VLHFAdapter


def log_stats(logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize per-token CaL-VCD diagnostics."""
    out: Dict[str, Any] = {
        'num_steps': 0,
        'triggered_steps': 0,
        'changed_choice_steps': 0,
        'candidate_checked': 0,
        'candidate_corrected': 0,
        'candidate_skipped': 0,
        'candidate_gate_active': 0,
        'candidate_gate_skipped': 0,
        'localized_counterfactual_used_candidates': 0,
        'localized_counterfactual_fallback_candidates': 0,
        'visual_null_checked': 0,
        'visual_null_suppression_applied_steps': 0,
        'visual_null_suppressed_tokens': 0,
    }
    reasons: Dict[str, int] = defaultdict(int)
    for row in logs:
        if row.get('event') == 'timing_summary':
            continue
        out['num_steps'] += 1
        if row.get('triggered'):
            out['triggered_steps'] += 1
        if row.get('changed_choice'):
            out['changed_choice_steps'] += 1
        reasons[str(row.get('reason', 'unknown'))] += 1
        guard = row.get('guard') or {}
        out['candidate_checked'] += int(guard.get('checked', 0))
        out['candidate_corrected'] += int(guard.get('corrected', 0))
        out['candidate_skipped'] += int(guard.get('skipped', 0))
        out['candidate_gate_active'] += int(guard.get('candidate_gate_active', 0))
        out['candidate_gate_skipped'] += int(guard.get('candidate_gate_skipped', 0))
        out['localized_counterfactual_used_candidates'] += int(guard.get('localized_counterfactual_used_candidates', 0))
        out['localized_counterfactual_fallback_candidates'] += int(guard.get('localized_counterfactual_fallback_candidates', 0))
        out['visual_null_checked'] += int(guard.get('visual_null_checked', 0))
        out['visual_null_suppression_applied_steps'] += int(guard.get('visual_null_suppression_applied', 0))
        out['visual_null_suppressed_tokens'] += int(guard.get('visual_null_suppressed_tokens', 0))
    out['reason_counts'] = dict(reasons)
    return out


# ============================================================
# Generic IO helpers
# ============================================================


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {path}")


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved: {path}")


def write_summary_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys = sorted({key for row in rows for key in row})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {path}")


def csv_list(text: str, cast=str) -> List[Any]:
    return [cast(x.strip()) for x in str(text).split(",") if x.strip()]


def compact_text(value: Any, max_chars: int = 120) -> str:
    """Return a safe one-line representation for logs.

    MMHal JSONL files may store the image itself as a very long base64 string.
    Never print that raw value to stdout/stderr.
    """
    text = str(value)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}...<truncated len={len(text)}>"


def looks_like_long_embedded_payload(value: Any, min_len: int = 500) -> bool:
    """Heuristic guard for accidentally treating base64/image payloads as IDs/questions."""
    if not isinstance(value, str):
        return False
    text = re.sub(r"\s+", "", value.strip())
    if len(text) < min_len:
        return False
    # Long base64/data payloads are mostly alphanumeric plus +/= or start as data URIs.
    if text.startswith("data:image"):
        return True
    allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
    frac_allowed = sum(ch in allowed for ch in text[:2000]) / max(1, min(len(text), 2000))
    return frac_allowed > 0.95


def safe_short_id(value: Any, fallback: str) -> str:
    """Use dataset IDs when short, otherwise replace embedded payload-like IDs."""
    if value is None or isinstance(value, (dict, list, tuple)):
        return fallback
    text = str(value).strip()
    if not text or looks_like_long_embedded_payload(text, min_len=200):
        return fallback
    return compact_text(text, 80)


def read_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read either a JSON list or a JSONL file of dictionaries."""
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    if text[0] == "[":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}")
        return data

    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {e}") from e
    return rows


# ============================================================
# Prompt / answer normalization
# ============================================================


def make_chat_prompt(question: str, answer_style: str) -> str:
    question = str(question).strip()

    if answer_style == "open":
        return f"USER: <image>\n{question}\nASSISTANT:"

    if answer_style == "yes_no":
        return f"USER: <image>\n{question}\nAnswer yes or no only.\nASSISTANT:"

    if answer_style == "mme_yes_no":
        q_lower = question.lower()
        if "yes or no" not in q_lower:
            question = f"{question}\nPlease answer yes or no."
        return f"USER: <image>\n{question}\nASSISTANT:"

    if answer_style == "caption":
        if not question:
            question = "Describe this image in detail."
        return f"USER: <image>\n{question}\nASSISTANT:"

    if answer_style == "multiple_choice":
        # Matches the official VLMEvalKit/MMStar instruction used for LLM-style
        # generation: return the choice letter directly. The MMStar dataset's
        # materialised question already contains its Options: A/B/C/D text.
        instruction = (
            "Answer with the option's letter from the given choices directly, "
            "such as answer letter 'A' only."
        )
        return f"USER: <image>\n{question}\n{instruction}\nASSISTANT:"

    if answer_style == "short_answer":
        return (
            f"USER: <image>\n{question}\n"
            "Answer using only a short lowercase phrase. "
            "Do not include an explanation or punctuation.\n"
            "ASSISTANT:"
        )

    raise ValueError(f"Unknown answer_style: {answer_style}")


def normalise_aokvqa_answer(text: Any) -> str:
    """Prepare a generated A-OKVQA answer for official exact matching.

    Raw model output is preserved separately in each prediction row. This
    helper only standardises superficial generation formatting before the
    unchanged official exact-string scoring rule is applied.
    """
    answer = str(text).strip().lower()
    answer = re.sub(r"\s+", " ", answer)
    answer = answer.strip("\"'`")
    answer = re.sub(r"[.!?,;:]+$", "", answer).strip()
    return answer


def normalise_yes_no(text: str) -> str:
    """POPE/MME-style yes/no parser.

    Matches the official POPE spirit: keep the first sentence, remove commas,
    and treat any explicit 'no' or 'not' as no; otherwise yes.
    """
    text = str(text).strip()
    first = re.split(r"[.\n]", text, maxsplit=1)[0]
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

    # Conservative fallback used by many yes/no eval scripts: non-no is yes.
    return "Yes"


def label_to_int(label: Any) -> Optional[int]:
    """Convert common yes/no label spellings to 1/0.

    MME/POPE copies in the wild are not perfectly consistent: labels may be
    `yes`, `Yes`, `yes.`, `no`, `No.`, `1`, `0`, etc. Keep this permissive
    for labels only; generated answers are normalised separately.
    """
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


# ============================================================
# AMBER evaluator bridge
# ============================================================


def parse_amber_metrics(stdout: str) -> Dict[str, float]:
    metrics, section = {}, None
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


def run_amber_eval(amber_dir: Path, pred_file: Path, eval_type: str) -> Dict[str, Any]:
    result = subprocess.run(
        [
            sys.executable,
            "inference.py",
            "--inference_data",
            str(Path(pred_file).resolve()),
            "--evaluation_type",
            eval_type,
        ],
        cwd=str(amber_dir),
        text=True,
        capture_output=True,
    )
    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "metrics": parse_amber_metrics(result.stdout),
    }


# ============================================================
# Benchmark loading
# ============================================================


def load_amber_examples(args) -> List[Dict[str, Any]]:
    rows = load_json(Path(args.query_file))
    image_dir = Path(args.image_dir)
    answer_style = "open" if args.task == "generative" else "yes_no"

    examples = []
    for item in rows:
        examples.append({
            "id": item.get("id", len(examples) + 1),
            "benchmark": "amber",
            "subset": args.evaluation_type or ("g" if args.task == "generative" else "d"),
            "category": None,
            "image": item["image"],
            "image_path": image_dir / item["image"],
            "question": item["query"],
            "label": item.get("label"),
            "answer_style": answer_style,
            "raw": item,
        })
    return examples


def load_pope_examples(args) -> List[Dict[str, Any]]:
    pope_dir = Path(args.pope_dir)
    image_dir = Path(args.pope_image_dir)
    splits = csv_list(args.pope_splits)

    examples: List[Dict[str, Any]] = []
    for split in splits:
        candidates = [
            pope_dir / f"coco_pope_{split}.json",
            pope_dir / f"pope_{split}.json",
            pope_dir / f"{split}.json",
        ]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError(
                f"Could not find POPE split '{split}' under {pope_dir}. Tried: {candidates}"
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
                "answer_style": "yes_no",
                "raw": row,
            })

    return examples


def find_mme_image(root: Path, category_dir: Path, image_name: str) -> Path:
    image_name = image_name.strip()
    candidates = [
        category_dir / image_name,
        root / image_name,
        root / "images" / image_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    # Fallback: recursive search by basename. This is slower but robust to zip layouts.
    basename = Path(image_name).name
    matches = list(root.rglob(basename))
    if matches:
        return matches[0]
    return category_dir / image_name


def parse_mme_line(line: str, default_image_name: Optional[str] = None) -> Optional[Tuple[str, str, str]]:
    """Parse one MME annotation line.

    MME release layouts differ. The official-style release commonly stores one
    image and one same-stem .txt file together, where each .txt line is only:
        question<TAB>Yes
        question<TAB>No

    Other mirrors instead include the image name in each line:
        image.jpg<TAB>question<TAB>yes
        image.jpg,question,yes
        image.jpg question text ... yes

    Return (image_name, question, label) or None for non-example/readme lines.
    If the line omits image_name, default_image_name is used.
    """
    raw = line.strip()
    if not raw:
        return None

    def clean_label(value: str) -> str:
        return value.strip().strip("'\"`.,;:!? ")

    def from_parts(parts: List[str]) -> Optional[Tuple[str, str, str]]:
        parts = [p.strip() for p in parts if p is not None and p.strip() != ""]
        if len(parts) < 2:
            return None

        # Case A: image name is explicitly present in the first field.
        if re.search(r"\.(jpg|jpeg|png|bmp|webp)$", parts[0], flags=re.IGNORECASE):
            image_name = parts[0]
            search_start = 1
        else:
            # Case B: official MME paired layout. The image is the same stem as
            # the annotation .txt file, so load_mme_examples passes it in here.
            if default_image_name is None:
                return None
            image_name = default_image_name
            search_start = 0

        # Prefer a yes/no-looking field after the question. Some copies append
        # extra metadata after the label, so scan from the end backwards.
        label_idx = None
        for idx in range(len(parts) - 1, search_start - 1, -1):
            if label_to_int(parts[idx]) is not None:
                label_idx = idx
                break
        if label_idx is None or label_idx <= search_start - 1:
            return None

        label = clean_label(parts[label_idx])
        question = " ".join(parts[search_start:label_idx]).strip()
        if not image_name or not question:
            return None
        return image_name, question, label

    # Official paired format and many mirrors: tab-separated.
    parsed = from_parts(raw.split("\t"))
    if parsed is not None:
        return parsed

    # Some mirrors become CSV-like.
    try:
        csv_parts = next(csv.reader([raw]))
        parsed = from_parts(csv_parts)
        if parsed is not None:
            return parsed
    except Exception:
        pass

    # Last-resort whitespace parser: image filename first, yes/no label last.
    m = re.match(
        r"^\s*(\S+?\.(?:jpg|jpeg|png|bmp|webp))\s+(.+?)\s+([Yy]es|[Nn]o|[Yy]|[Nn]|1|0|true|false)[\s'\"`.,;:!?]*$",
        raw,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1), m.group(2).strip(), clean_label(m.group(3))

    # Last-resort whitespace parser for paired files: question ... yes/no.
    if default_image_name is not None:
        m = re.match(
            r"^\s*(.+?)\s+([Yy]es|[Nn]o|[Yy]|[Nn]|1|0|true|false)[\s'\"`.,;:!?]*$",
            raw,
            flags=re.IGNORECASE,
        )
        if m:
            return default_image_name, m.group(1).strip(), clean_label(m.group(2))

    return None


def load_mme_examples(args) -> List[Dict[str, Any]]:
    root = Path(args.mme_dir)
    if not root.exists():
        raise FileNotFoundError(f"MME directory not found: {root}")

    txt_files = sorted(p for p in root.rglob("*.txt") if p.is_file())
    if not txt_files:
        raise FileNotFoundError(f"No MME .txt annotation files found under {root}")

    examples: List[Dict[str, Any]] = []
    for txt_path in txt_files:
        # Skip obvious readme/license files.
        if txt_path.name.lower() in {"readme.txt", "license.txt"}:
            continue

        category = txt_path.parent.name
        if category.lower() in {"mme_benchmark_release_version", "mme"}:
            category = txt_path.stem

        # In the common MME release layout, each annotation file is paired
        # with an image of the same stem in the same category directory, e.g.:
        #   artwork/339.jpg
        #   artwork/339.txt   lines: question<TAB>Yes/No
        default_image_name = None
        for suffix in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            candidate = txt_path.with_suffix(suffix)
            if candidate.exists():
                default_image_name = candidate.name
                break
        if default_image_name is None:
            # Fall back to jpg. find_mme_image can still recover via recursive
            # basename search if a mirror stores the image elsewhere.
            default_image_name = txt_path.with_suffix(".jpg").name

        with txt_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                parsed = parse_mme_line(line, default_image_name=default_image_name)
                if parsed is None:
                    continue
                image_name, question, label = parsed
                examples.append({
                    "id": f"{category}_{txt_path.stem}_{line_no}",
                    "benchmark": "mme",
                    "subset": category,
                    "category": category,
                    "image": image_name,
                    "image_path": find_mme_image(root, txt_path.parent, image_name),
                    "question": question,
                    "label": label,
                    "answer_style": "mme_yes_no",
                    "raw": {"annotation_file": str(txt_path), "line_no": line_no},
                })

    if not examples:
        raise RuntimeError(
            f"Found .txt files under {root}, but no yes/no MME examples could be parsed. "
            "Inspect the MME zip layout and adjust parse_mme_line if needed."
        )
    return examples


def maybe_decode_base64_image(value: str) -> Optional[Image.Image]:
    """Decode a base64/data-URI image string into a PIL RGB image.

    The InternVL MMHal convenience JSONL stores images inline. Depending on the
    mirror, this may be a plain base64 string without padding, a data URI, or a
    string with whitespace/newlines. This function is deliberately permissive,
    but it only succeeds if PIL can open the decoded bytes as an image.
    """
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None

    if text.startswith("data:image"):
        text = text.split(",", 1)[-1]

    # Avoid treating ordinary short filenames as base64.
    if len(text) < 200:
        return None

    # Remove whitespace/newlines sometimes inserted into JSONL base64 fields.
    text = re.sub(r"\s+", "", text)

    # If the value looks like a Python bytes repr, unwrap it.
    if (text.startswith("b'") and text.endswith("'")) or (text.startswith('b"') and text.endswith('"')):
        text = text[2:-1]

    # Restore missing padding.
    padded = text + ("=" * ((4 - len(text) % 4) % 4))

    decoders = [
        lambda s: base64.b64decode(s, validate=False),
        lambda s: base64.urlsafe_b64decode(s),
    ]

    for decoder in decoders:
        try:
            raw = decoder(padded)
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            continue

    return None


def extract_image_value(row: Dict[str, Any]) -> Any:
    """Find the image payload/path in an MMHal row.

    Prefer explicit path-like keys first. If those are absent, fall back to the
    inline `image` field used by mmhal-bench_with_image.jsonl.
    """
    for key in ["image_path", "file_name", "filename", "path"]:
        if row.get(key):
            return row.get(key)
    for key in ["image", "image_base64", "image_data", "bytes", "b64", "base64"]:
        if row.get(key):
            return row.get(key)
    return None


def materialize_mmhal_image(row: Dict[str, Any], idx: int, decode_dir: Path) -> Tuple[Path, str]:
    """Return a local image path for an MMHal row without ever treating long base64 as a filename.

    Important: mmhal-bench_with_image.jsonl stores each image as a huge inline
    base64 string in the `image` field. Calling Path(long_base64).exists() can
    leak that entire string through OS errors or progress messages. Therefore
    this function decodes long/base64-looking strings *before* any filesystem
    operation and never returns the raw payload as a path/name.
    """
    decode_dir.mkdir(parents=True, exist_ok=True)

    image_value = extract_image_value(row)

    if image_value is None:
        raise ValueError(f"MMHal row has no image/image_path field: keys={list(row.keys())}")

    # Some exports use dictionaries like {"bytes": "...base64..."} or
    # {"path": "..."} for image fields.
    if isinstance(image_value, dict):
        nested = extract_image_value(image_value)
        if nested is None:
            raise ValueError(
                "Unsupported MMHal image dict field; "
                f"keys={list(image_value.keys())}, row_keys={list(row.keys())}"
            )
        image_value = nested

    if isinstance(image_value, str):
        raw = image_value.strip()
        if not raw:
            raise ValueError("MMHal image field is empty")

        # Base64/data-URI branch first. Do NOT construct Path(raw) for long
        # embedded payloads: an OSError can print the whole 2M-character string.
        if looks_like_long_embedded_payload(raw, min_len=200) or raw.startswith("data:image") or len(raw) > 1000:
            decoded = maybe_decode_base64_image(raw)
            if decoded is None:
                raise ValueError(
                    "MMHal image field looks like a long embedded image string, "
                    "but it could not be decoded as an image. "
                    f"prefix={compact_text(raw, 80)}"
                )
            out_path = decode_dir / f"mmhal_{idx:04d}.jpg"
            decoded.save(out_path)
            return out_path, out_path.name

        # Short path branch only. This is safe to pass to pathlib.
        candidate = Path(raw)
        if candidate.exists():
            return candidate, str(candidate)

        # Otherwise it is probably a short missing path. Let the main loop report it.
        return candidate, str(candidate)

    raise ValueError(f"Unsupported MMHal image field type: {type(image_value)}")


def load_mmhal_examples(args, decode_dir: Path) -> List[Dict[str, Any]]:
    path = Path(args.mmhal_file)
    rows = read_json_or_jsonl(path)
    examples: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        if args.max_items is not None and len(examples) >= args.max_items:
            break
        question = row.get("question") or row.get("query") or row.get("instruction")
        if question is None:
            raise ValueError(f"MMHal row has no question/query/instruction field: {row.keys()}")
        if looks_like_long_embedded_payload(question, min_len=500):
            raise ValueError(
                "MMHal question/query/instruction field looks like an embedded image payload. "
                f"keys={list(row.keys())}; prefix={compact_text(question, 80)}"
            )

        raw_id = row.get("id") or row.get("question_id") or row.get("uid")
        safe_id = safe_short_id(raw_id, fallback=f"mmhal_{idx:04d}")

        # If image is a relative path, make it relative to the JSONL folder before materializing.
        # Critical MMHal safety: the common mmhal-bench_with_image.jsonl stores each
        # image as a 2M-character base64 string under the key "image". Never pass
        # such a value into Path(...), because pathlib/OS errors can print the whole
        # payload to the terminal before the runner creates any output directory.
        row_for_image = dict(row)
        for key in ["image", "image_path", "file_name", "filename", "path"]:
            value = row_for_image.get(key)
            if not isinstance(value, str):
                continue
            raw = value.strip()
            if not raw:
                continue
            if raw.startswith("data:image") or len(raw) > 1000 or looks_like_long_embedded_payload(raw, min_len=200):
                continue
            p = Path(raw)
            if not p.exists():
                rel = path.parent / p
                if rel.exists():
                    row_for_image[key] = str(rel)

        image_path, image_name = materialize_mmhal_image(row_for_image, idx, decode_dir)
        examples.append({
            "id": safe_id,
            "benchmark": "mmhal",
            "subset": row.get("category") or row.get("question_type") or "mmhal",
            "category": row.get("category") or row.get("question_type") or row.get("type"),
            "image": image_name,
            "image_path": image_path,
            "question": question,
            "label": row.get("gt_answer") or row.get("answer") or row.get("reference_answer"),
            "answer_style": "open",
        })
    return examples



# ============================================================
# MMStar and A-OKVQA loading/evaluation helpers
# ============================================================

MMSTAR_SCORE_TEMPLATE: Dict[str, Dict[str, int]] = {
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


def resolve_dataset_image_path(
    raw_value: Any,
    annotation_path: Path,
    image_root: Optional[Path] = None,
) -> Path:
    """Resolve a materialised dataset image using common project-relative layouts."""
    if raw_value is None:
        raise ValueError(f"Missing image value in dataset row from {annotation_path}")
    raw = str(raw_value).strip()
    if not raw:
        raise ValueError(f"Empty image value in dataset row from {annotation_path}")

    candidate = Path(raw).expanduser()
    candidates = [candidate]
    if not candidate.is_absolute():
        candidates.extend([
            annotation_path.parent / candidate,
            ROOT / candidate,
        ])
        if image_root is not None:
            candidates.extend([
                image_root / candidate,
                image_root / candidate.name,
            ])

    seen = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        if path.exists():
            return path

    # Return the most useful expected path so the main loop's missing-image
    # diagnostics remain readable.
    if image_root is not None:
        return image_root / candidate.name
    return candidate if candidate.is_absolute() else ROOT / candidate


def load_mmstar_examples(args) -> List[Dict[str, Any]]:
    path = Path(args.mmstar_file)
    if not path.exists():
        raise FileNotFoundError(f"MMStar annotation file not found: {path}")
    rows = read_json_or_jsonl(path)
    image_root = Path(args.mmstar_image_dir) if args.mmstar_image_dir else None

    examples: List[Dict[str, Any]] = []
    for position, row in enumerate(rows):
        question = row.get("question")
        answer = row.get("answer")
        category = row.get("category")
        l2_category = row.get("l2_category")
        if question is None or answer is None:
            raise ValueError(f"Malformed MMStar row at position {position}: {row}")

        raw_image = (
            row.get("image_path")
            or row.get("image")
            or (row.get("meta_info") or {}).get("image_path")
        )
        image_path = resolve_dataset_image_path(raw_image, path, image_root=image_root)
        meta_info = row.get("meta_info") if isinstance(row.get("meta_info"), dict) else {}
        item_id = row.get("index", row.get("id", position))
        examples.append({
            "id": item_id,
            "benchmark": "mmstar",
            "subset": category,
            "category": category,
            "l2_category": l2_category,
            "bench": row.get("bench") or meta_info.get("source") or "MMStar",
            "image": str(raw_image) if raw_image is not None else image_path.name,
            "image_path": image_path,
            "question": str(question),
            "label": str(answer),
            "answer_style": "multiple_choice",
            "raw": row,
        })
    return examples


def load_aokvqa_raw(args) -> List[Dict[str, Any]]:
    split = str(args.aokvqa_split)
    version = str(args.aokvqa_version)
    path = Path(args.aokvqa_dir) / f"aokvqa_{version}_{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"A-OKVQA annotation file not found: {path}")
    rows = load_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected an A-OKVQA JSON list in {path}")
    return rows


def load_aokvqa_examples(args) -> List[Dict[str, Any]]:
    rows = load_aokvqa_raw(args)
    split = str(args.aokvqa_split)
    coco_root = Path(args.aokvqa_coco_dir)
    image_split = "test" if split.startswith("test") else split

    examples: List[Dict[str, Any]] = []
    for position, row in enumerate(rows):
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
            "answer_style": "short_answer",
            "raw": row,
        })
    return examples


def mmstar_official_correct(prediction: Any, answer: Any) -> bool:
    """Reproduce the official MMStar option-letter matching exactly."""
    predict = str(prediction).lower().strip().replace("\n", " ")
    target = str(answer).lower().strip().replace("\n", " ")
    try:
        if target == predict[0]:
            return True
        if predict[0] == "(" and target == predict[1]:
            return True
        if predict[0:7] == "option " and target == predict[7]:
            return True
        if predict[0:14] == "the answer is " and target == predict[14]:
            return True
    except Exception:
        pass
    return False


def mmstar_prediction_letter(prediction: Any) -> str:
    """Return the option letter recognized by the official matching forms."""
    predict = str(prediction).lower().strip().replace("\n", " ")
    try:
        if predict and predict[0] in "abcd":
            return predict[0].upper()
        if len(predict) > 1 and predict[0] == "(" and predict[1] in "abcd":
            return predict[1].upper()
        if predict.startswith("option ") and len(predict) > 7 and predict[7] in "abcd":
            return predict[7].upper()
        if predict.startswith("the answer is ") and len(predict) > 14 and predict[14] in "abcd":
            return predict[14].upper()
    except Exception:
        pass
    return ""


def evaluate_mmstar(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Evaluate MMStar with the official parser and official score layout.

    The official top-level category and final scores divide by 250 and 1500,
    respectively. That exactly matches a full MMStar run. For capped smoke runs,
    the returned summary rows also expose observed-subset accuracy.
    """
    correct = {k: dict(v) for k, v in MMSTAR_SCORE_TEMPLATE.items()}
    counts = {k: dict(v) for k, v in MMSTAR_SCORE_TEMPLATE.items()}

    for row in rows:
        category = str(row.get("category"))
        l2_category = str(row.get("l2_category"))
        if category not in counts or l2_category not in counts[category]:
            raise ValueError(
                f"Unknown MMStar category pair: category={category!r}, "
                f"l2_category={l2_category!r}"
            )
        counts[category][l2_category] += 1
        if mmstar_official_correct(row.get("response", ""), row.get("label", "")):
            correct[category][l2_category] += 1

    official_scores: Dict[str, float] = {"final score": 0.0}
    summary: List[Dict[str, Any]] = []
    total_correct = 0
    total_count = 0

    for category, l2_values in correct.items():
        category_correct = 0
        category_count = 0
        for l2_category, num_correct in l2_values.items():
            num_total = counts[category][l2_category]
            l2_accuracy = float(num_correct) / float(num_total) if num_total else 0.0
            official_scores[f"{category}({l2_category})"] = l2_accuracy
            summary.append({
                "benchmark": "mmstar",
                "subset": l2_category,
                "category": category,
                "l2_category": l2_category,
                "num_examples": num_total,
                "num_correct": num_correct,
                "Accuracy": l2_accuracy,
                "Accuracy_pct": 100.0 * l2_accuracy,
            })
            category_correct += num_correct
            category_count += num_total

        official_scores[category] = float(category_correct) / 250.0
        category_observed_accuracy = (
            float(category_correct) / float(category_count) if category_count else 0.0
        )
        summary.append({
            "benchmark": "mmstar",
            "subset": category,
            "category": category,
            "num_examples": category_count,
            "num_correct": category_correct,
            "Accuracy": category_observed_accuracy,
            "Accuracy_pct": 100.0 * category_observed_accuracy,
            "Official_fixed_denominator_score": official_scores[category],
        })
        total_correct += category_correct
        total_count += category_count

    official_scores["final score"] = float(total_correct) / 1500.0
    observed_accuracy = float(total_correct) / float(total_count) if total_count else 0.0
    summary.append({
        "benchmark": "mmstar",
        "subset": "overall",
        "num_examples": total_count,
        "num_correct": total_correct,
        "Accuracy": observed_accuracy,
        "Accuracy_pct": 100.0 * observed_accuracy,
        "Official_final_score": official_scores["final score"],
        "official_full_denominator": 1500,
    })
    return summary, official_scores


def evaluate_aokvqa_direct_answer(
    dataset: List[Dict[str, Any]],
    predictions: Dict[str, str],
) -> Dict[str, Any]:
    """Reproduce the official A-OKVQA direct-answer scorer exactly.

    Difficult direct-answer items are excluded. Matching is case-sensitive,
    punctuation-sensitive exact string equality, as in the official script.
    """
    evaluable = [
        row for row in dataset
        if not bool(row.get("difficult_direct_answer", False))
    ]
    scores: List[float] = []
    matched_prediction_count = 0
    for row in evaluable:
        qid = str(row["question_id"])
        if qid not in predictions:
            scores.append(0.0)
            continue
        matched_prediction_count += 1
        prediction = predictions[qid]
        direct_answers = list(row.get("direct_answers") or [])
        num_match = sum(prediction == answer for answer in direct_answers)
        scores.append(min(1.0, num_match / 3.0))

    accuracy = (sum(scores) / len(scores) * 100.0) if scores else 0.0
    return {
        "benchmark": "aokvqa",
        "subset": "direct_answer",
        "split": None,
        "num_examples": len(evaluable),
        "num_predictions": matched_prediction_count,
        "Accuracy": accuracy / 100.0,
        "Accuracy_pct": accuracy,
        "scoring": "official_exact_match_min_1_num_matches_over_3",
        "prediction_preprocessing": "lowercase_strip_whitespace_quotes_terminal_punctuation",
        "difficult_direct_answers_excluded": True,
    }


def write_mmstar_official_xlsx(path: Path, rows: List[Dict[str, Any]]) -> bool:
    """Write the columns consumed by the official MMStar evaluator.

    This is best-effort so a missing openpyxl dependency cannot destroy an
    otherwise completed multi-hour generation run. JSON/JSONL remain canonical.
    """
    try:
        from openpyxl import Workbook  # type: ignore
    except Exception as exc:
        print(f"WARNING: could not write MMStar xlsx ({type(exc).__name__}: {exc})")
        return False

    columns = [
        "index", "question", "answer", "prediction",
        "bench", "category", "l2_category", "image",
    ]
    wb = Workbook()
    ws = wb.active
    ws.title = "MMStar"
    ws.append(columns)
    for row in rows:
        ws.append([
            row.get("id"),
            row.get("question"),
            row.get("label"),
            row.get("response"),
            row.get("bench", "MMStar"),
            row.get("category"),
            row.get("l2_category"),
            row.get("image"),
        ])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    print(f"Saved: {path}")
    return True



# ============================================================
# CHAIR caption generation + embedded CHAIR-Lite evaluator
# ============================================================

COCO_DOUBLE_WORDS = [
    "motor bike", "motor cycle", "air plane", "traffic light", "street light", "traffic signal", "stop light",
    "fire hydrant", "stop sign", "parking meter", "suit case", "sports ball", "baseball bat", "baseball glove",
    "tennis racket", "wine glass", "hot dog", "cell phone", "mobile phone", "teddy bear", "hair drier",
    "potted plant", "bow tie", "laptop computer", "stove top oven", "home plate", "train track",
]
ANIMAL_WORDS = ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "animal", "cub"]
VEHICLE_WORDS = ["jet", "train"]


def chair_safe_float(num: float, denom: float) -> float:
    denom = float(denom)
    if denom == 0.0:
        return 0.0
    return float(num) / denom


def simple_tokenize(text: str) -> List[str]:
    try:
        import nltk  # type: ignore
        return nltk.word_tokenize(text.lower())
    except Exception:
        return re.findall(r"[a-zA-Z]+(?:'[a-z]+)?|\d+", text.lower())


def simple_singularize(word: str) -> str:
    # Lightweight substitute for pattern.en.singularize for COCO object matching.
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ves"):
        return word[:-3] + "f"
    if len(word) > 3 and word.endswith("ses"):
        return word[:-2]
    if len(word) > 3 and word.endswith("es") and not word.endswith(("ses", "xes", "zes")):
        return word[:-1]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


class ChairLite:
    """Small embedded CHAIR evaluator for COCO-caption-style outputs.

    This avoids shelling out to scripts/main_table/evaluate_main_table_run.py while
    preserving the same lightweight synonym/annotation matching logic.
    """

    def __init__(self, image_ids, annotation_dir: Path, synonyms_file: Path, use_train: bool = False):
        self.image_ids = set(int(x) for x in image_ids)
        self.imid_to_objects: Dict[int, set] = {imid: set() for imid in self.image_ids}
        self.annotation_dir = annotation_dir
        self.synonyms_file = synonyms_file
        self.use_train = use_train
        self.mscoco_objects: List[str] = []
        self.inverse_synonym_dict: Dict[str, str] = {}
        self.double_word_dict: Dict[str, str] = {}
        self._load_synonyms()
        self._init_double_words()

    def _load_synonyms(self) -> None:
        if not self.synonyms_file.exists():
            raise FileNotFoundError(f"CHAIR synonyms file not found: {self.synonyms_file}")
        for line in self.synonyms_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            synonyms = [x.strip().lower() for x in line.split(",") if x.strip()]
            if not synonyms:
                continue
            root = synonyms[0]
            self.mscoco_objects.extend(synonyms)
            for syn in synonyms:
                self.inverse_synonym_dict[syn] = root

    def _init_double_words(self) -> None:
        for word in COCO_DOUBLE_WORDS:
            self.double_word_dict[word] = word
        for word in ANIMAL_WORDS:
            self.double_word_dict[f"baby {word}"] = word
            self.double_word_dict[f"adult {word}"] = word
        for word in VEHICLE_WORDS:
            self.double_word_dict[f"passenger {word}"] = word
        self.double_word_dict["bow tie"] = "tie"
        self.double_word_dict["toilet seat"] = "toilet"
        self.double_word_dict["wine glas"] = "wine glass"

    def caption_to_words(self, caption: str) -> Tuple[List[str], List[str], List[int], List[str]]:
        words0 = [simple_singularize(w) for w in simple_tokenize(caption)]
        i = 0
        raw_words: List[str] = []
        idxs_raw: List[int] = []
        while i < len(words0):
            idxs_raw.append(i)
            two = " ".join(words0[i:i + 2])
            if two in self.double_word_dict:
                raw_words.append(self.double_word_dict[two])
                i += 2
            else:
                raw_words.append(words0[i])
                i += 1
        words = raw_words
        if "toilet" in words and "seat" in words:
            words = [w for w in words if w != "seat"]
        idxs = [idxs_raw[idx] for idx, word in enumerate(words) if word in self.inverse_synonym_dict and idx < len(idxs_raw)]
        obj_words = [word for word in words if word in self.inverse_synonym_dict]
        node_words = [self.inverse_synonym_dict[word] for word in obj_words]
        return obj_words, node_words, idxs, words

    def _annotation_files(self, prefix: str) -> List[Path]:
        files = [self.annotation_dir / f"{prefix}_val2014.json"]
        if self.use_train:
            files.append(self.annotation_dir / f"{prefix}_train2014.json")
        return [p for p in files if p.exists()]

    def get_annotations_from_segments(self) -> None:
        for path in self._annotation_files("instances"):
            data = load_json(path)
            id_to_name = {cat["id"]: str(cat["name"]).lower() for cat in data.get("categories", [])}
            for ann in data.get("annotations", []):
                imid = int(ann.get("image_id"))
                if imid not in self.imid_to_objects:
                    continue
                name = id_to_name.get(ann.get("category_id"))
                if name in self.inverse_synonym_dict:
                    self.imid_to_objects[imid].add(self.inverse_synonym_dict[name])

    def get_annotations_from_captions(self) -> None:
        for path in self._annotation_files("captions"):
            data = load_json(path)
            for ann in data.get("annotations", []):
                imid = int(ann.get("image_id"))
                if imid not in self.imid_to_objects:
                    continue
                _, node_words, _, _ = self.caption_to_words(str(ann.get("caption", "")))
                self.imid_to_objects[imid].update(node_words)

    def get_annotations(self) -> None:
        if not self._annotation_files("instances"):
            raise FileNotFoundError(f"No instances_val2014.json found in {self.annotation_dir}")
        if not self._annotation_files("captions"):
            raise FileNotFoundError(f"No captions_val2014.json found in {self.annotation_dir}")
        self.get_annotations_from_segments()
        self.get_annotations_from_captions()

    def compute(self, captions: List[Dict[str, Any]]) -> Dict[str, Any]:
        num_caps = 0
        hallucinated_caps = 0
        hallucinated_word_count = 0
        coco_word_count = 0
        total_caption_len = 0
        sentences = []
        for row in captions:
            imid = int(row["image_id"])
            cap = str(row.get("caption", ""))
            words, node_words, idxs, raw_words = self.caption_to_words(cap)
            cap_len = len(simple_tokenize(cap))
            total_caption_len += cap_len
            gt_objects = self.imid_to_objects.get(imid, set())
            hallucinated = []
            hallucination_idxs = []
            cap_hallucinated = False
            coco_word_count += len(node_words)
            for word, node_word, idx in zip(words, node_words, idxs):
                if node_word not in gt_objects:
                    hallucinated_word_count += 1
                    hallucinated.append((word, node_word))
                    hallucination_idxs.append(idx)
                    cap_hallucinated = True
            num_caps += 1
            if cap_hallucinated:
                hallucinated_caps += 1
            sentences.append({
                "image_id": imid,
                "caption": cap,
                "mscoco_hallucinated_words": hallucinated,
                "mscoco_gt_words": sorted(gt_objects),
                "mscoco_generated_words": node_words,
                "hallucination_idxs": hallucination_idxs,
                "words": raw_words,
                "metrics": {
                    "CHAIRs": int(cap_hallucinated),
                    "CHAIRi": chair_safe_float(len(hallucinated), len(words)),
                    "caption_len": cap_len,
                },
            })
        chair_s = chair_safe_float(hallucinated_caps, num_caps)
        chair_i = chair_safe_float(hallucinated_word_count, coco_word_count)
        avg_len = chair_safe_float(total_caption_len, num_caps)
        return {
            "overall_metrics": {
                "CHAIRs": chair_s,
                "CHAIRi": chair_i,
                "CHAIRs_pct": round(chair_s * 100, 2),
                "CHAIRi_pct": round(chair_i * 100, 2),
                "avg_len": round(avg_len, 4),
                "total_caption_len": total_caption_len,
                "num_caps": num_caps,
                "hallucinated_caps": hallucinated_caps,
                "hallucinated_word_count": hallucinated_word_count,
                "coco_word_count": coco_word_count,
            },
            "sentences": sentences,
        }


def load_chair_examples(args) -> List[Dict[str, Any]]:
    # Load COCO-style images for CHAIR caption generation.
    image_dir = Path(args.chair_image_dir)
    ann_file = Path(args.chair_ann_file) if getattr(args, "chair_ann_file", None) else None
    rows: List[Dict[str, Any]] = []

    if ann_file is not None and ann_file.exists():
        obj = load_json(ann_file)
        images = obj.get("images", obj if isinstance(obj, list) else [])
        for i, im in enumerate(images):
            file_name = im.get("file_name") or im.get("image") or im.get("filename")
            if not file_name:
                continue
            image_id = im.get("id", im.get("image_id", i))
            rows.append({
                "id": image_id,
                "image": file_name,
                "image_path": str(image_dir / file_name),
                "question": args.chair_prompt,
                "label": None,
                "subset": "chair",
                "category": "captioning",
                "answer_style": "caption",
            })
    else:
        patterns = ["*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"]
        paths = []
        for pat in patterns:
            paths.extend(sorted(image_dir.glob(pat)))
        for i, path in enumerate(paths):
            stem_digits = re.findall(r"\d+", path.stem)
            image_id = int(stem_digits[-1]) if stem_digits else i
            rows.append({
                "id": image_id,
                "image": path.name,
                "image_path": str(path),
                "question": args.chair_prompt,
                "label": None,
                "subset": "chair",
                "category": "captioning",
                "answer_style": "caption",
            })
    return rows


def chair_caps_from_prediction_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    caps: List[Dict[str, Any]] = []
    for row in rows:
        image_id = row.get("image_id", row.get("id"))
        caption = row.get("caption", row.get("response", row.get("answer", "")))
        if image_id is None:
            continue
        try:
            image_id = int(image_id)
        except Exception:
            m = re.search(r"(\d+)", str(image_id))
            if not m:
                continue
            image_id = int(m.group(1))
        caps.append({"image_id": image_id, "caption": str(caption)})
    return caps


def evaluate_chair_generation(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    lengths_words = []
    lengths_chars = []
    for row in rows:
        text = str(row.get("response", "")).strip()
        lengths_words.append(len(re.findall(r"\w+", text)))
        lengths_chars.append(len(text))
    n = len(rows)
    return [{
        "benchmark": "chair",
        "subset": "generation_fallback",
        "num_examples": n,
        "avg_caption_words": (sum(lengths_words) / n) if n else 0.0,
        "avg_caption_chars": (sum(lengths_chars) / n) if n else 0.0,
        "note": "Fallback only. Embedded CHAIR evaluator could not produce metrics.",
    }]


def evaluate_chair_predictions(rows: List[Dict[str, Any]], args, out_dir: Path, method: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    caps = chair_caps_from_prediction_rows(rows)
    info: Dict[str, Any] = {
        "evaluator": "embedded_chair_lite",
        "num_candidate_captions": len(caps),
    }
    if not caps:
        info["error"] = "no_evaluable_captions"
        save_json(out_dir / f"{method}_chair_eval_info.json", info)
        return [], info

    annotation_dir = Path(getattr(args, "chair_coco_annotation_dir", "data/benchmarks/coco/annotations"))
    synonyms_file = Path(getattr(args, "chair_synonyms", "data/benchmarks/evaluators/chair_official/data/synonyms.txt"))
    use_train = bool(getattr(args, "chair_use_train", False))
    try:
        evaluator = ChairLite([c["image_id"] for c in caps], annotation_dir, synonyms_file, use_train=use_train)
        evaluator.get_annotations()
        detailed = evaluator.compute(caps)
        write_jsonl(out_dir / f"{method}_chair_captions_evaluable.jsonl", caps)
        save_json(out_dir / f"{method}_chair_detailed_eval.json", detailed)
        metrics = dict(detailed.get("overall_metrics", {}))
        row = {
            "benchmark": "chair",
            "subset": "all",
            "num_examples": int(metrics.get("num_caps", len(caps))),
            "chair_s": float(metrics.get("CHAIRs", 0.0)),
            "chair_i": float(metrics.get("CHAIRi", 0.0)),
            "chair_s_pct": float(metrics.get("CHAIRs_pct", 0.0)),
            "chair_i_pct": float(metrics.get("CHAIRi_pct", 0.0)),
            "avg_caption_len": float(metrics.get("avg_len", 0.0)),
            "hallucinated_caps": int(metrics.get("hallucinated_caps", 0)),
            "hallucinated_word_count": int(metrics.get("hallucinated_word_count", 0)),
            "coco_word_count": int(metrics.get("coco_word_count", 0)),
        }
        info.update({
            "annotation_dir": str(annotation_dir),
            "synonyms_file": str(synonyms_file),
            "use_train": use_train,
            "success": True,
        })
        save_json(out_dir / f"{method}_chair_eval_info.json", info)
        return [row], info
    except Exception as exc:
        info.update({
            "annotation_dir": str(annotation_dir),
            "synonyms_file": str(synonyms_file),
            "use_train": use_train,
            "success": False,
            "error": repr(exc),
        })
        save_json(out_dir / f"{method}_chair_eval_info.json", info)
        return [], info


def load_examples(args, decode_dir: Path) -> List[Dict[str, Any]]:
    if args.benchmark == "amber":
        return load_amber_examples(args)
    if args.benchmark == "pope":
        return load_pope_examples(args)
    if args.benchmark == "mme":
        return load_mme_examples(args)
    if args.benchmark == "chair":
        return load_chair_examples(args)
    if args.benchmark == "mmhal":
        return load_mmhal_examples(args, decode_dir=decode_dir)
    if args.benchmark == "mmstar":
        return load_mmstar_examples(args)
    if args.benchmark == "aokvqa":
        return load_aokvqa_examples(args)
    raise ValueError(f"Unknown benchmark: {args.benchmark}")


# ============================================================
# Deterministic metric calculators
# ============================================================


def yes_no_counts(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    tp = fp = tn = fn = 0
    valid = 0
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
        elif pred == 0 and label == 1:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    acc = (tp + tn) / valid if valid else 0.0
    yes_ratio = (tp + fp) / valid if valid else 0.0
    return {
        "num_examples": valid,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Yes_ratio": yes_ratio,
    }


def evaluate_pope(pred_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    summary = []
    for subset in sorted({r.get("subset") for r in pred_rows}):
        subset_rows = [r for r in pred_rows if r.get("subset") == subset]
        summary.append({"benchmark": "pope", "subset": subset, **yes_no_counts(subset_rows)})
    summary.append({"benchmark": "pope", "subset": "overall", **yes_no_counts(pred_rows)})
    return summary


MME_PERCEPTION = {
    "existence", "count", "position", "color", "posters", "celebrity",
    "scene", "landmark", "artwork", "ocr", "OCR",
}
MME_COGNITION = {
    "commonsense_reasoning", "commonsense", "numerical_calculation",
    "text_translation", "code_reasoning",
}


def mme_group_name(category: str) -> str:
    c = str(category)
    c_lower = c.lower()
    if c in MME_PERCEPTION or c_lower in {x.lower() for x in MME_PERCEPTION}:
        return "perception"
    if c in MME_COGNITION or c_lower in {x.lower() for x in MME_COGNITION}:
        return "cognition"
    return "other"


def evaluate_mme(pred_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    summary: List[Dict[str, Any]] = []
    category_scores = []

    for category in sorted({str(r.get("category")) for r in pred_rows}):
        rows = [r for r in pred_rows if str(r.get("category")) == category]
        counts = yes_no_counts(rows)

        # MME ACC+: an image is correct only if all yes/no questions for that image are correct.
        by_image: Dict[str, List[bool]] = defaultdict(list)
        for row in rows:
            pred = label_to_int(row.get("prediction_norm"))
            label = label_to_int(row.get("label"))
            if pred is None or label is None:
                continue
            by_image[str(row.get("image"))].append(pred == label)
        acc_plus = (
            sum(1 for vals in by_image.values() if vals and all(vals)) / len(by_image)
            if by_image else 0.0
        )
        acc = counts["Accuracy"]
        score = 100.0 * acc + 100.0 * acc_plus
        group = mme_group_name(category)
        category_row = {
            "benchmark": "mme",
            "subset": category,
            "category": category,
            "mme_group": group,
            **counts,
            "Accuracy_plus": acc_plus,
            "MME_score": score,
        }
        summary.append(category_row)
        category_scores.append(category_row)

    for group in ["perception", "cognition", "other"]:
        rows = [r for r in category_scores if r["mme_group"] == group]
        if rows:
            summary.append({
                "benchmark": "mme",
                "subset": f"{group}_total",
                "mme_group": group,
                "num_categories": len(rows),
                "MME_score": sum(float(r["MME_score"]) for r in rows),
                "Accuracy_mean": sum(float(r["Accuracy"]) for r in rows) / len(rows),
                "Accuracy_plus_mean": sum(float(r["Accuracy_plus"]) for r in rows) / len(rows),
            })

    summary.append({
        "benchmark": "mme",
        "subset": "overall_total",
        "num_categories": len(category_scores),
        "MME_score": sum(float(r["MME_score"]) for r in category_scores),
        "Accuracy_mean": (
            sum(float(r["Accuracy"]) for r in category_scores) / len(category_scores)
            if category_scores else 0.0
        ),
        "Accuracy_plus_mean": (
            sum(float(r["Accuracy_plus"]) for r in category_scores) / len(category_scores)
            if category_scores else 0.0
        ),
    })
    return summary


# ============================================================
# CaL-VCD configuration
# ============================================================


def resolve_visual_null_profile(args) -> str:
    """Resolve the paper profile used by the selected benchmark."""
    if args.visual_null_profile != 'auto':
        return args.visual_null_profile
    if args.benchmark in {'pope', 'mme'}:
        return 'binary'
    if args.benchmark == 'amber':
        return 'open_ended' if args.task == 'generative' else 'binary'
    if args.benchmark in {'chair', 'mmhal'}:
        return 'open_ended'
    return 'disabled'


def build_config(args) -> CaLVCDConfig:
    profile = resolve_visual_null_profile(args)
    if profile == 'binary':
        cfg = CaLVCDConfig.for_binary_tasks()
    elif profile == 'open_ended':
        cfg = CaLVCDConfig.for_open_ended_tasks()
    elif profile == 'visual_null_only':
        cfg = CaLVCDConfig.for_visual_null_only()
    elif profile == 'disabled':
        cfg = CaLVCDConfig.without_visual_null()
    else:
        raise ValueError(f'Unknown visual-null profile: {profile}')

    cfg.seed = int(args.seed)
    cfg.max_new_tokens = int(args.max_new_tokens)
    cfg.vocab_dir = Path(args.vocab_dir)
    cfg.top_p = float(args.top_p)
    cfg.temperature = float(args.temperature)
    cfg.top_p_min_tokens_to_keep = int(args.top_p_min_tokens_to_keep)
    cfg.candidate_top_k = int(args.candidate_top_k)
    cfg.candidate_instability_threshold = float(args.candidate_instability_threshold)
    cfg.candidate_alpha = float(args.candidate_alpha)
    cfg.use_plausibility_constraint = bool(args.use_plausibility_constraint)
    cfg.use_hesitation_gate = not bool(args.disable_hesitation_gate)
    cfg.use_localized_counterfactuals = not bool(args.disable_localized_counterfactuals)

    if args.visual_null_type is not None:
        cfg.visual_null_type = args.visual_null_type

    return cfg.normalized()


# ============================================================
# Model adapters
# ============================================================


def build_adapter(args):
    if args.adapter == 'llava_hf':
        return LLaVAHFAdapter(
            model_id=args.model_id,
            device_map=args.device_map,
            torch_dtype=args.torch_dtype,
            trust_remote_code=args.trust_remote_code,
        )


    if args.adapter == 'instructblip_hf':
        return InstructBLIPHFAdapter(
            model_id=args.model_id,
            device_map=args.device_map,
            torch_dtype=args.torch_dtype,
            trust_remote_code=args.trust_remote_code,
        )

    if args.adapter == 'minigpt4_official':
        return MiniGPT4Adapter(
            model_id=args.model_id,
            minigpt4_repo_path=args.minigpt4_repo_path,
            cfg_path=args.minigpt4_cfg_path,
            device=args.minigpt4_device,
            torch_dtype=args.torch_dtype,
            trust_remote_code=args.trust_remote_code,
        )

    if args.adapter == 'qwen3_vl_hf':
        return Qwen3VLHFAdapter(
            model_id=args.model_id,
            device_map=args.device_map,
            torch_dtype=args.torch_dtype,
            trust_remote_code=args.trust_remote_code,
            min_pixels=args.qwen_min_pixels,
            max_pixels=args.qwen_max_pixels,
        )

    raise ValueError(f'Unknown adapter: {args.adapter}')


def validate_methods(methods: List[str]) -> None:
    supported = {'greedy', 'top_p', 'cal_vcd', 'cal_vcd_top_p'}
    unsupported = [method for method in methods if method not in supported]
    if unsupported:
        raise ValueError(f'Unsupported methods {unsupported}; choose from {sorted(supported)}')


# ============================================================
# Command-line arguments
# ============================================================


def add_method_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group('CaL-VCD')
    group.add_argument('--methods', default='cal_vcd', help='Comma-separated: greedy, top_p, cal_vcd, cal_vcd_top_p.')
    group.add_argument('--run_name', default=None)
    group.add_argument('--seed', type=int, default=42)

    group.add_argument('--top_p', type=float, default=0.90)
    group.add_argument('--temperature', type=float, default=1.0)
    group.add_argument('--top_p_min_tokens_to_keep', type=int, default=1)

    group.add_argument('--candidate_top_k', type=int, default=10)
    group.add_argument('--candidate_instability_threshold', type=float, default=0.04)
    group.add_argument('--candidate_alpha', type=float, default=1.0)
    group.add_argument('--use_plausibility_constraint', action='store_true')
    group.add_argument('--disable_hesitation_gate', action='store_true')
    group.add_argument('--disable_localized_counterfactuals', action='store_true')

    group.add_argument(
        '--visual_null_profile',
        choices=['auto', 'binary', 'open_ended', 'visual_null_only', 'disabled'],
        default='auto',
        help=(
            'auto uses binary for POPE/MME/AMBER-discriminative, open_ended for '
            'AMBER-generative/CHAIR/MMHal, and disabled for MMStar/A-OKVQA.'
        ),
    )
    group.add_argument(
        '--visual_null_type',
        choices=['gray', 'black', 'noise', 'zero_visual_embeddings', 'shuffle_visual_tokens'],
        default=None,
        help='Optional override of the selected profile visual-null type.',
    )

    group.add_argument('--save_diagnostics', action='store_true')
    group.add_argument(
        '--show_generate_output',
        action='store_true',
        help='Show output emitted inside generate(); otherwise capture it in per-method log files.',
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Run and model.
    parser.add_argument('--benchmark', choices=['amber', 'pope', 'mme', 'chair', 'mmhal', 'mmstar', 'aokvqa'], required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--adapter', choices=['llava_hf', 'instructblip_hf', 'minigpt4_official', 'qwen3_vl_hf'], default='llava_hf')
    parser.add_argument('--model_id', default='llava-hf/llava-1.5-7b-hf')
    parser.add_argument('--device_map', default='auto')
    parser.add_argument('--torch_dtype', choices=['float16', 'bfloat16', 'float32', 'auto'], default='float16')
    parser.add_argument('--trust_remote_code', action='store_true')
    parser.add_argument('--vocab_dir', default='data/vocab')
    parser.add_argument('--max_items', type=int, default=None)
    parser.add_argument('--max_new_tokens', type=int, default=None)
    parser.add_argument('--run_eval', action='store_true')

    # MiniGPT-4 adapter.
    parser.add_argument('--minigpt4_repo_path', default=None)
    parser.add_argument('--minigpt4_cfg_path', default=None)
    parser.add_argument('--minigpt4_device', default=None)

    # Qwen3-VL adapter.
    parser.add_argument('--qwen_min_pixels', type=int, default=None)
    parser.add_argument('--qwen_max_pixels', type=int, default=None)

    # AMBER.
    parser.add_argument('--task', choices=['generative', 'discriminative'], default='generative')
    parser.add_argument('--query_file', default='amber/AMBER/data/query/query_generative.json')
    parser.add_argument('--image_dir', default='amber/images')
    parser.add_argument('--amber_dir', default='amber/AMBER')
    parser.add_argument('--evaluation_type', default=None)

    # POPE.
    parser.add_argument('--pope_dir', default='data/benchmarks/pope/coco')
    parser.add_argument('--pope_image_dir', default='data/benchmarks/pope/val2014')
    parser.add_argument('--pope_splits', default='random,popular,adversarial')

    # MME.
    parser.add_argument('--mme_dir', default='data/benchmarks/mme/MME_Benchmark_release_version')

    # CHAIR.
    parser.add_argument('--chair_image_dir', default='data/benchmarks/pope/val2014')
    parser.add_argument('--chair_ann_file', default='data/benchmarks/coco/annotations/captions_val2014.json')
    parser.add_argument('--chair_coco_annotation_dir', default='data/benchmarks/coco/annotations')
    parser.add_argument('--chair_synonyms', default='data/benchmarks/evaluators/chair_official/data/synonyms.txt')
    parser.add_argument('--chair_use_train', action='store_true')
    parser.add_argument('--chair_prompt', default='Describe this image in detail.')

    # MMHal.
    parser.add_argument('--mmhal_file', default='data/benchmarks/mmhal-bench/mmhal-bench_with_image.jsonl')

    # MMStar.
    parser.add_argument('--mmstar_file', default='data/benchmarks/mmstar/mmstar_val.jsonl')
    parser.add_argument('--mmstar_image_dir', default='data/benchmarks/mmstar/images')

    # A-OKVQA.
    parser.add_argument('--aokvqa_dir', default='data/benchmarks/aokvqa')
    parser.add_argument('--aokvqa_coco_dir', default='data/benchmarks/coco')
    parser.add_argument('--aokvqa_split', choices=['train', 'val', 'test', 'test_w_ans'], default='val')
    parser.add_argument('--aokvqa_version', default='v1p0')

    add_method_args(parser)
    return parser


# ============================================================
# Timing helpers
# ============================================================

def extract_timing_from_logs(logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    for item in reversed(logs or []):
        if isinstance(item, dict) and item.get("event") == "timing_summary":
            return dict(item.get("timing") or {})
    return {}


def summarize_timing_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    numeric = [
        "total_wall_time_sec", "num_generated_tokens", "ms_per_token", "num_steps",
        "num_forward_logits", "num_forward_attn", "num_forward_hidden",
        "num_visual_null_forwards", "num_candidate_counterfactual_forwards",
        "avg_forward_passes_per_step", "avg_active_candidates_per_step",
        "avg_corrected_candidates_per_step",
    ]
    out: Dict[str, Any] = {"num_examples": len(rows)}
    for key in numeric:
        vals = [float(r.get(key, 0.0)) for r in rows if r.get(key) is not None]
        if vals:
            out[key] = sum(vals) / len(vals)
    out["total_wall_time_sec_sum"] = sum(float(r.get("total_wall_time_sec", 0.0)) for r in rows)
    out["num_generated_tokens_sum"] = sum(int(r.get("num_generated_tokens", 0)) for r in rows)
    if out["num_generated_tokens_sum"] > 0:
        out["ms_per_token_global"] = 1000.0 * out["total_wall_time_sec_sum"] / out["num_generated_tokens_sum"]
    return out


def main() -> None:
    p = build_arg_parser()
    args = p.parse_args()

    if args.evaluation_type is None:
        args.evaluation_type = "g" if args.task == "generative" else "d"

    # Default decoding lengths by benchmark.
    if args.max_new_tokens is None:
        if args.benchmark in {"pope", "mme"}:
            args.max_new_tokens = 5
        elif args.benchmark == "amber":
            args.max_new_tokens = 128 if args.task == "generative" else 5
        elif args.benchmark == "chair":
            args.max_new_tokens = 128
        elif args.benchmark == "mmhal":
            args.max_new_tokens = 128
        elif args.benchmark == "mmstar":
            # Official MMStar examples use 32 generation tokens. The prompt asks
            # for one letter, so compliant models normally stop much earlier.
            args.max_new_tokens = 32
        else:  # aokvqa
            args.max_new_tokens = 16

    run_name = args.run_name or "_".join(csv_list(args.methods))
    base_out = Path(args.output_dir) / args.benchmark
    decode_dir = base_out / "_decoded_images"

    examples = load_examples(args, decode_dir=decode_dir)
    if args.max_items is not None:
        examples = examples[:args.max_items]
        sample_folder = f"samples_{len(examples)}"
    else:
        sample_folder = "samples_all"

    out_dir = base_out / sample_folder / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = csv_list(args.methods)
    cfg = build_config(args)
    validate_methods(methods)
    adapter = build_adapter(args)
    projected_null_modes = {"zero_visual_embeddings", "shuffle_visual_tokens"}
    if (
        cfg.use_visual_null_suppression
        and cfg.visual_null_type in projected_null_modes
        and not callable(getattr(adapter, "forward_logits_visual_null", None))
    ):
        raise ValueError(
            f"--visual_null_type {cfg.visual_null_type} requires "
            "an adapter with projected-visual null support. The supplied implementation "
            "currently supports --adapter llava_hf only."
        )
    adapter.load(
        require_attentions=(
            any(m in {'cal_vcd', 'cal_vcd_top_p'} for m in methods)
            and bool(cfg.use_localized_counterfactuals)
            and not bool(cfg.visual_null_only)
        )
    )

    predictions: Dict[str, List[Dict[str, Any]]] = {method: [] for method in methods}
    timing_rows: Dict[str, List[Dict[str, Any]]] = {method: [] for method in methods}
    skipped: List[Dict[str, Any]] = []

    for idx, ex in enumerate(examples, start=1):
        image_path = Path(ex["image_path"])
        if not image_path.exists():
            print(f"Missing image, skipping: {image_path}")
            skipped.append({"id": ex.get("id"), "image_path": str(image_path), "reason": "missing_image"})
            continue

        print(
            f"\n[{idx}/{len(examples)}] benchmark={args.benchmark} "
            f"subset={ex.get('subset')} id={ex.get('id')} image={ex.get('image')}",
            flush=True,
        )

        image = Image.open(image_path).convert("RGB")
        prompt = make_chat_prompt(ex["question"], ex["answer_style"])

        for method in methods:
            print(f"  {method}", flush=True)
            if args.show_generate_output:
                response, logs = generate(adapter=adapter, image=image, user_prompt=prompt, mode=method, cfg=cfg, prompt_is_formatted=True, max_new_tokens=args.max_new_tokens)
            else:
                # Some generation stacks accidentally print raw prompt/image metadata.
                # Capture it so MMHal inline base64 payloads cannot flood stdout.
                generate_log_path = out_dir / f"{method}_generate_stdout_stderr.log"
                with generate_log_path.open("a", encoding="utf-8") as gen_log:
                    gen_log.write(f"\n--- example={idx} id={compact_text(ex.get('id'), 80)} image={compact_text(ex.get('image'), 80)} ---\n")
                    with contextlib.redirect_stdout(gen_log), contextlib.redirect_stderr(gen_log):
                        response, logs = generate(adapter=adapter, image=image, user_prompt=prompt, mode=method, cfg=cfg, prompt_is_formatted=True, max_new_tokens=args.max_new_tokens)
            response = response.strip()
            timing = extract_timing_from_logs(logs)
            if timing:
                timing_rows[method].append({
                    "id": ex.get("id"),
                    "benchmark": args.benchmark,
                    "subset": ex.get("subset"),
                    "category": ex.get("category"),
                    "image": ex.get("image"),
                    "method": method,
                    **timing,
                })

            pred_row = {
                "id": ex.get("id"),
                "benchmark": args.benchmark,
                "subset": ex.get("subset"),
                "category": ex.get("category"),
                "image": ex.get("image"),
                "question": ex.get("question"),
                "label": ex.get("label"),
                "response": response,
            }

            if ex["answer_style"] in {"yes_no", "mme_yes_no"}:
                pred_row["prediction_norm"] = normalise_yes_no(response)

            if ex["answer_style"] == "caption":
                pred_row["image_id"] = ex.get("id")
                pred_row["caption"] = response

            if args.benchmark == "mmstar":
                pred_row["l2_category"] = ex.get("l2_category")
                pred_row["bench"] = ex.get("bench", "MMStar")
                pred_row["prediction_norm"] = mmstar_prediction_letter(response)

            if args.benchmark == "aokvqa":
                pred_row["question_id"] = str(ex.get("question_id", ex.get("id")))
                pred_row["image_id"] = ex.get("image_id")
                pred_row["direct_answers"] = ex.get("direct_answers", [])
                pred_row["difficult_direct_answer"] = ex.get("difficult_direct_answer", False)
                pred_row["prediction_norm"] = normalise_aokvqa_answer(response)

            predictions[method].append(pred_row)

            if args.save_diagnostics:
                append_jsonl(
                    out_dir / f"{method}_diagnostics.jsonl",
                    {
                        "id": ex.get("id"),
                        "benchmark": args.benchmark,
                        "subset": ex.get("subset"),
                        "category": ex.get("category"),
                        "image": ex.get("image"),
                        "method": method,
                        **log_stats(logs),
                    },
                )

    save_json(out_dir / "run_config.json", {
        "runner_args": vars(args),
        "resolved_visual_null_profile": resolve_visual_null_profile(args),
        "method_config": cfg.to_dict(),
        "methods": methods,
        "num_loaded_examples": len(examples),
        "num_skipped": len(skipped),
    })
    if skipped:
        save_json(out_dir / "skipped_examples.json", skipped)

    # Save per-sample timing and aggregate timing summaries.
    for method, trows in timing_rows.items():
        if trows:
            write_jsonl(out_dir / f"{method}_timing_per_sample.jsonl", trows)
            save_json(out_dir / f"{method}_timing_summary.json", summarize_timing_rows(trows))

    summary_rows: List[Dict[str, Any]] = []

    for method, rows in predictions.items():
        # Universal prediction files.
        save_json(out_dir / f"{method}_predictions.json", rows)
        write_jsonl(out_dir / f"{method}_predictions.jsonl", rows)

        # Benchmark-compatible answer files.
        if args.benchmark == "chair":
            chair_coco_rows = [
                {"image_id": row.get("id"), "caption": row.get("response", "")}
                for row in rows
            ]
            save_json(out_dir / f"{method}_chair_coco_captions.json", chair_coco_rows)
            write_jsonl(out_dir / f"{method}_chair_coco_captions.jsonl", chair_coco_rows)

        if args.benchmark == "pope":
            pope_answers = [
                {"question": row["question"], "answer": row.get("prediction_norm", row["response"])}
                for row in rows
            ]
            write_jsonl(out_dir / f"{method}_pope_answers.jsonl", pope_answers)

        if args.benchmark == "mme":
            # One txt per category in the common MME eval-tool style:
            # image \t question \t ground_truth \t prediction
            by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for row in rows:
                by_category[str(row.get("category"))].append(row)
            mme_answer_dir = out_dir / f"{method}_mme_answers"
            mme_answer_dir.mkdir(parents=True, exist_ok=True)
            for category, cat_rows in by_category.items():
                with (mme_answer_dir / f"{category}.txt").open("w", encoding="utf-8") as f:
                    for row in cat_rows:
                        f.write(
                            f"{row.get('image')}\t{row.get('question')}\t{row.get('label')}\t"
                            f"{row.get('prediction_norm', row.get('response'))}\n"
                        )
            print(f"Saved: {mme_answer_dir}")

        if args.benchmark == "mmhal":
            judge_ready = [
                {
                    "id": row.get("id"),
                    "image": row.get("image"),
                    "question": row.get("question"),
                    "reference_answer": row.get("label"),
                    "model_answer": row.get("response"),
                    "category": row.get("category"),
                }
                for row in rows
            ]
            save_json(out_dir / f"{method}_mmhal_judge_ready.json", judge_ready)

        if args.benchmark == "mmstar":
            official_rows = [
                {
                    "index": row.get("id"),
                    "question": row.get("question"),
                    "answer": row.get("label"),
                    "prediction": row.get("response"),
                    "prediction_norm": row.get("prediction_norm"),
                    "bench": row.get("bench", "MMStar"),
                    "category": row.get("category"),
                    "l2_category": row.get("l2_category"),
                    "image": row.get("image"),
                }
                for row in rows
            ]
            save_json(out_dir / f"{method}_mmstar_official.json", official_rows)
            write_jsonl(out_dir / f"{method}_mmstar_official.jsonl", official_rows)
            write_mmstar_official_xlsx(out_dir / f"{method}_mmstar_official.xlsx", rows)

        if args.benchmark == "aokvqa":
            official_predictions = {
                str(row.get("question_id", row.get("id"))): {
                    "direct_answer": row.get(
                        "prediction_norm",
                        normalise_aokvqa_answer(row.get("response", "")),
                    )
                }
                for row in rows
            }
            save_json(out_dir / f"{method}_aokvqa_predictions.json", official_predictions)

        if not args.run_eval:
            continue

        if args.benchmark == "amber":
            # AMBER evaluator expects list of {id,response} in the old filename style.
            amber_rows = [{"id": row["id"], "response": row["response"]} for row in rows]
            task_name = args.task
            amber_pred_file = out_dir / f"{method}_{task_name}.json"
            save_json(amber_pred_file, amber_rows)
            result = run_amber_eval(Path(args.amber_dir), amber_pred_file, args.evaluation_type)
            save_json(out_dir / f"{method}_{task_name}_eval.json", result)
            summary_rows.append({
                "method": method,
                "benchmark": "amber",
                "task": task_name,
                "returncode": result["returncode"],
                **result["metrics"],
            })

        elif args.benchmark == "chair":
            eval_rows, eval_info = evaluate_chair_predictions(rows, args, out_dir, method)
            if eval_rows:
                save_json(out_dir / f"{method}_chair_eval.json", eval_rows)
                for erow in eval_rows:
                    summary_rows.append({"method": method, **erow})
            else:
                eval_rows = evaluate_chair_generation(rows)
                save_json(out_dir / f"{method}_chair_generation_eval.json", eval_rows)
                for erow in eval_rows:
                    summary_rows.append({"method": method, **erow})

        elif args.benchmark == "pope":
            eval_rows = evaluate_pope(rows)
            save_json(out_dir / f"{method}_pope_eval.json", eval_rows)
            for erow in eval_rows:
                summary_rows.append({"method": method, **erow})

        elif args.benchmark == "mme":
            eval_rows = evaluate_mme(rows)
            save_json(out_dir / f"{method}_mme_eval.json", eval_rows)
            for erow in eval_rows:
                summary_rows.append({"method": method, **erow})

        elif args.benchmark == "mmhal":
            # Standard MMHal scoring is LLM/rubric-judge based. Do not report a fake metric.
            judge_ready = [
                {
                    "id": row.get("id"),
                    "image": row.get("image"),
                    "question": row.get("question"),
                    "reference_answer": row.get("label"),
                    "model_answer": row.get("response"),
                    "category": row.get("category"),
                }
                for row in rows
            ]
            save_json(out_dir / f"{method}_mmhal_judge_ready.json", judge_ready)
            summary_rows.append({
                "method": method,
                "benchmark": "mmhal",
                "subset": "generation_only",
                "num_examples": len(rows),
                "note": "MMHal standard scoring requires an LLM/rubric judge; generated judge-ready file only.",
            })

        elif args.benchmark == "mmstar":
            eval_rows, official_scores = evaluate_mmstar(rows)
            save_json(out_dir / f"{method}_mmstar_eval.json", eval_rows)
            save_json(out_dir / f"{method}_mmstar_official_score.json", official_scores)
            for erow in eval_rows:
                summary_rows.append({"method": method, **erow})

        elif args.benchmark == "aokvqa":
            dataset = load_aokvqa_raw(args)
            if args.max_items is not None:
                dataset = dataset[:args.max_items]
            direct_predictions = {
                str(row.get("question_id", row.get("id"))): row.get(
                    "prediction_norm",
                    normalise_aokvqa_answer(row.get("response", "")),
                )
                for row in rows
            }
            eval_row = evaluate_aokvqa_direct_answer(dataset, direct_predictions)
            eval_row["split"] = args.aokvqa_split
            save_json(out_dir / f"{method}_aokvqa_eval.json", [eval_row])
            summary_rows.append({"method": method, **eval_row})

    if summary_rows:
        write_summary_csv(out_dir / "metrics_summary.csv", summary_rows)
        save_json(out_dir / "metrics_summary.json", summary_rows)


if __name__ == "__main__":
    main()







