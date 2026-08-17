from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .common import load_json, render_prompt, save_json, write_jsonl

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


def load_examples(
    config: Dict[str, Any],
    cache_dir: Path,
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    del cache_dir, max_items
    image_dir = config["paths"]["image_dir"]
    annotation_file = config["paths"].get("annotation_file")
    question = str(config.get("question", "Describe this image in detail."))
    rows: List[Dict[str, Any]] = []

    if annotation_file is not None and annotation_file.exists():
        obj = load_json(annotation_file)
        images = obj.get("images", obj if isinstance(obj, list) else [])
        for index, image in enumerate(images):
            file_name = image.get("file_name") or image.get("image") or image.get("filename")
            if not file_name:
                continue
            image_id = image.get("id", image.get("image_id", index))
            rows.append({
                "id": image_id,
                "benchmark": "chair",
                "image": file_name,
                "image_path": image_dir / file_name,
                "question": question,
                "label": None,
                "subset": "chair",
                "category": "captioning",
                "answer_style": config["prompt_style"],
            })
    else:
        paths: List[Path] = []
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"):
            paths.extend(sorted(image_dir.glob(pattern)))
        for index, path in enumerate(paths):
            stem_digits = re.findall(r"\d+", path.stem)
            image_id = int(stem_digits[-1]) if stem_digits else index
            rows.append({
                "id": image_id,
                "benchmark": "chair",
                "image": path.name,
                "image_path": path,
                "question": question,
                "label": None,
                "subset": "chair",
                "category": "captioning",
                "answer_style": config["prompt_style"],
            })
    return rows


def build_prompt(example: Dict[str, Any], config: Dict[str, Any], prompts: Dict[str, str]) -> str:
    return render_prompt(example["question"], config, prompts)


def prepare_prediction(example: Dict[str, Any], response: str, config: Dict[str, Any]) -> Dict[str, Any]:
    del config
    return {
        "image_id": example.get("id"),
        "caption": response,
    }


def captions_from_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    captions: List[Dict[str, Any]] = []
    for row in rows:
        image_id = row.get("image_id", row.get("id"))
        caption = row.get("caption", row.get("response", row.get("answer", "")))
        if image_id is None:
            continue
        try:
            image_id = int(image_id)
        except Exception:
            match = re.search(r"(\d+)", str(image_id))
            if not match:
                continue
            image_id = int(match.group(1))
        captions.append({"image_id": image_id, "caption": str(caption)})
    return captions


def save_outputs(rows: List[Dict[str, Any]], out_dir: Path, method: str, config: Dict[str, Any]) -> None:
    del config
    captions = [{"image_id": row.get("id"), "caption": row.get("response", "")} for row in rows]
    save_json(out_dir / f"{method}_chair_coco_captions.json", captions)
    write_jsonl(out_dir / f"{method}_chair_coco_captions.jsonl", captions)


def generation_fallback(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    word_lengths = []
    character_lengths = []
    for row in rows:
        value = str(row.get("response", "")).strip()
        word_lengths.append(len(re.findall(r"\w+", value)))
        character_lengths.append(len(value))
    count = len(rows)
    return [{
        "benchmark": "chair",
        "subset": "generation_fallback",
        "num_examples": count,
        "avg_caption_words": sum(word_lengths) / count if count else 0.0,
        "avg_caption_chars": sum(character_lengths) / count if count else 0.0,
        "note": "Fallback only. Embedded CHAIR evaluator could not produce metrics.",
    }]


def evaluate(
    rows: List[Dict[str, Any]],
    out_dir: Path,
    method: str,
    config: Dict[str, Any],
    max_items: int | None = None,
) -> List[Dict[str, Any]]:
    del max_items
    captions = captions_from_rows(rows)
    info: Dict[str, Any] = {
        "evaluator": "embedded_chair_lite",
        "num_candidate_captions": len(captions),
    }
    if not captions:
        info["error"] = "no_evaluable_captions"
        save_json(out_dir / f"{method}_chair_eval_info.json", info)
        return []

    annotation_dir = config["paths"]["coco_annotation_dir"]
    synonyms_file = config["paths"]["synonyms_file"]
    use_train = bool(config.get("use_train", False))
    try:
        evaluator = ChairLite(
            [caption["image_id"] for caption in captions],
            annotation_dir,
            synonyms_file,
            use_train=use_train,
        )
        evaluator.get_annotations()
        detailed = evaluator.compute(captions)
        write_jsonl(out_dir / f"{method}_chair_captions_evaluable.jsonl", captions)
        save_json(out_dir / f"{method}_chair_detailed_eval.json", detailed)
        metrics = dict(detailed.get("overall_metrics", {}))
        result = [{
            "benchmark": "chair",
            "subset": "all",
            "num_examples": int(metrics.get("num_caps", len(captions))),
            "chair_s": float(metrics.get("CHAIRs", 0.0)),
            "chair_i": float(metrics.get("CHAIRi", 0.0)),
            "chair_s_pct": float(metrics.get("CHAIRs_pct", 0.0)),
            "chair_i_pct": float(metrics.get("CHAIRi_pct", 0.0)),
            "avg_caption_len": float(metrics.get("avg_len", 0.0)),
            "hallucinated_caps": int(metrics.get("hallucinated_caps", 0)),
            "hallucinated_word_count": int(metrics.get("hallucinated_word_count", 0)),
            "coco_word_count": int(metrics.get("coco_word_count", 0)),
        }]
        info.update({
            "annotation_dir": str(annotation_dir),
            "synonyms_file": str(synonyms_file),
            "use_train": use_train,
            "success": True,
        })
        save_json(out_dir / f"{method}_chair_eval_info.json", info)
        save_json(out_dir / f"{method}_chair_eval.json", result)
    except Exception as exc:
        info.update({
            "annotation_dir": str(annotation_dir),
            "synonyms_file": str(synonyms_file),
            "use_train": use_train,
            "success": False,
            "error": repr(exc),
        })
        save_json(out_dir / f"{method}_chair_eval_info.json", info)
        result = generation_fallback(rows)
        save_json(out_dir / f"{method}_chair_generation_eval.json", result)

    return [{"method": method, **row} for row in result]
