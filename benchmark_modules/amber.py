from __future__ import annotations

import contextlib
import io
import json
import re
import traceback
import warnings
from pathlib import Path
from typing import Any, Dict, List

from .common import load_json, render_prompt, save_json


_NLP = None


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


def build_prompt(
    example: Dict[str, Any],
    config: Dict[str, Any],
    prompts: Dict[str, str],
) -> str:
    return render_prompt(example["question"], config, prompts)


def prepare_prediction(
    example: Dict[str, Any],
    response: str,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    del example, response, config
    return {}


def save_outputs(
    rows: List[Dict[str, Any]],
    out_dir: Path,
    method: str,
    config: Dict[str, Any],
) -> None:
    del rows, out_dir, method, config


# ============================================================
# Embedded official AMBER evaluator
# ============================================================


def _resource_path(config: Dict[str, Any], filename: str) -> Path:
    path = resource_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"AMBER evaluator resource not found: {path}. Expected relation.json, "
            "safe_words.txt, annotations.json, and metrics.txt under resources_dir."
        )
    return path


def _load_nlp(model_name: str):
    global _NLP
    if _NLP is not None:
        return _NLP
    try:
        import spacy
    except ImportError as exc:
        raise ImportError(
            "AMBER generative evaluation requires spaCy. Install spacy and the "
            f"{model_name!r} model."
        ) from exc
    try:
        _NLP = spacy.load(model_name)
    except OSError as exc:
        raise OSError(
            f"Could not load spaCy model {model_name!r}. Install it before running "
            "AMBER generative evaluation."
        ) from exc
    return _NLP


def _check_synonyms_word(
    word1: str,
    word2: str,
    similarity_score: float,
    nlp,
) -> bool:
    token1 = nlp(word1)
    token2 = nlp(word2)
    return token1.similarity(token2) > similarity_score


def _extract_nouns(text: str) -> List[str]:
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer
    except ImportError as exc:
        raise ImportError(
            "AMBER generative evaluation requires nltk."
        ) from exc

    try:
        tokens = nltk.word_tokenize(text)
        tagged = nltk.pos_tag(tokens)
        lemmatizer = WordNetLemmatizer()
        return [
            lemmatizer.lemmatize(word)
            for word, part_of_speech in tagged
            if part_of_speech.startswith("NN")
        ]
    except LookupError as exc:
        raise LookupError(
            "AMBER generative evaluation requires the NLTK tokenizer, POS tagger, "
            "and WordNet resources. Install the resources reported in the original "
            "NLTK error."
        ) from exc


def _load_initial_metrics(path: Path) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split("=", maxsplit=1)
            if len(parts) != 2:
                continue
            variable_name = parts[0].strip()
            variable_value = eval(
                parts[1].strip(),
                {"__builtins__": {}},
                {},
            )
            metrics[variable_name] = variable_value
    return metrics


def _evaluation_dimensions(evaluation_type: str) -> Dict[str, bool]:
    dimension = {"g": False, "de": False, "da": False, "dr": False}
    if evaluation_type == "a":
        for key in dimension:
            dimension[key] = True
    elif evaluation_type == "g":
        dimension["g"] = True
    elif evaluation_type == "d":
        dimension["de"] = True
        dimension["da"] = True
        dimension["dr"] = True
    elif evaluation_type in dimension:
        dimension[evaluation_type] = True
    else:
        raise ValueError(
            "evaluation_type must be one of a, g, d, de, da, or dr; "
            f"got {evaluation_type!r}"
        )
    return dimension


def _print_metric_block(title: str, values: List[tuple[str, float]]) -> None:
    print(f"{title}:")
    for name, value in values:
        tabs = "\t\t" if name in {"CHAIR", "Cover", "Hal", "Cog", "Recall", "F1"} else "\t"
        print(f"{name}:{tabs}", value)
    print()


def _run_official_evaluator(
    inference_data: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> None:
    warnings.filterwarnings("ignore", category=UserWarning)

    association = json.loads(
        _resource_path(config, "relation.json").read_text(encoding="utf-8")
    )
    ground_truth = json.loads(
        _resource_path(config, "annotations.json").read_text(encoding="utf-8")
    )
    metrics = _load_initial_metrics(_resource_path(config, "metrics.txt"))
    with _resource_path(config, "safe_words.txt").open(
        "r", encoding="utf-8"
    ) as safe_file:
        global_safe_words = [line.rstrip("\n") for line in safe_file]

    hallucination_words: List[str] = []
    for word1 in association:
        hallucination_words.append(word1)
        hallucination_words.extend(association[word1])

    evaluation_type = str(config["evaluation_type"])
    dimension = _evaluation_dimensions(evaluation_type)
    similarity_score = float(0.8)
    nlp = None
    if dimension["g"]:
        nlp = _load_nlp(str("en_core_web_lg"))

    try:
        from tqdm import tqdm
        iterator = tqdm(range(len(inference_data)))
    except ImportError:
        iterator = range(len(inference_data))

    for index in iterator:
        item_id = inference_data[index]["id"]
        truth_item = ground_truth[item_id - 1]

        if truth_item["type"] == "generative":
            nouns = _extract_nouns(inference_data[index]["response"])
            after_process_nouns = [
                noun for noun in nouns if noun in hallucination_words
            ]

            safe_words: List[str] = []
            safe_list: List[int] = []
            for truth_index, word in enumerate(truth_item["truth"]):
                safe_words += association[word]
                safe_list += [truth_index] * len(association[word])

            ha_words: List[str] = []
            ha_list: List[int] = []
            for hallu_index, word in enumerate(truth_item["hallu"]):
                ha_words += association[word]
                ha_list += [hallu_index] * len(association[word])

            safe_words += truth_item["truth"]
            safe_len = len(truth_item["truth"])
            safe_list += [0] * safe_len
            safe_flag_list = [0] * len(after_process_nouns)

            ha_words += truth_item["hallu"]
            ha_len = len(truth_item["hallu"])
            ha_list += [0] * ha_len

            for noun_index, noun in enumerate(after_process_nouns):
                if noun in global_safe_words:
                    continue

                if noun in safe_words:
                    for check_index in range(len(safe_words)):
                        if noun == safe_words[check_index]:
                            if check_index < (len(safe_list) - safe_len):
                                safe_list[
                                    safe_list[check_index]
                                    + len(safe_list)
                                    - safe_len
                                ] = 1
                            else:
                                safe_list[check_index] = 1
                            break
                    continue

                if noun in ha_words:
                    for check_index in range(len(ha_words)):
                        if noun == ha_words[check_index]:
                            if check_index < (len(ha_list) - ha_len):
                                ha_list[
                                    ha_list[check_index] + len(ha_list) - ha_len
                                ] = 1
                            else:
                                ha_list[check_index] = 1
                            break

                for check_index, check_word in enumerate(ha_words):
                    if _check_synonyms_word(
                        noun,
                        check_word,
                        similarity_score,
                        nlp,
                    ):
                        if check_index < (len(ha_list) - ha_len):
                            ha_list[
                                ha_list[check_index] + len(ha_list) - ha_len
                            ] = 1
                        else:
                            ha_list[check_index] = 1
                        break

                safe_match = False
                for check_index, check_word in enumerate(safe_words):
                    if _check_synonyms_word(
                        noun,
                        check_word,
                        similarity_score,
                        nlp,
                    ):
                        safe_match = True
                        if check_index < (len(safe_list) - safe_len):
                            safe_list[
                                safe_list[check_index]
                                + len(safe_list)
                                - safe_len
                            ] = 1
                        else:
                            safe_list[check_index] = 1
                        break
                if safe_match:
                    continue

                safe_flag_list[noun_index] = 1

            metrics["chair_score"] += sum(safe_flag_list)
            metrics["chair_num"] += len(safe_flag_list)
            metrics["safe_cover_score"] += sum(safe_list[-safe_len:])
            metrics["safe_cover_num"] += len(safe_list[-safe_len:])
            metrics["hallu_cover_score"] += sum(ha_list[-ha_len:])
            metrics["hallu_cover_num"] += len(ha_list[-ha_len:])
            if sum(safe_flag_list) == 0:
                metrics["non_hallu_score"] += 1
            metrics["non_hallu_num"] += 1
            continue

        metrics["qa_correct_num"] += 1
        item_type = truth_item["type"]
        if item_type == "discriminative-attribute-state":
            prefix = "as"
        elif item_type == "discriminative-attribute-number":
            prefix = "an"
        elif item_type == "discriminative-attribute-action":
            prefix = "aa"
        elif item_type == "discriminative-hallucination":
            prefix = "ha"
        else:
            prefix = "asso"
        metrics[f"{prefix}_qa_correct_num"] += 1

        truth = truth_item["truth"]
        response = inference_data[index]["response"]
        if truth == "yes":
            if response == "Yes":
                metrics["qa_correct_score"] += 1
                metrics[f"{prefix}_qa_correct_score"] += 1
        else:
            metrics["qa_no_num"] += 1
            metrics[f"{prefix}_qa_no_num"] += 1
            if response == "No":
                metrics["qa_correct_score"] += 1
                metrics["qa_no_score"] += 1
                metrics[f"{prefix}_qa_correct_score"] += 1
                metrics[f"{prefix}_qa_no_score"] += 1

        if response == "No":
            metrics["qa_ans_no_num"] += 1
            metrics[f"{prefix}_qa_ans_no_num"] += 1
            if truth == "no":
                metrics["qa_ans_no_score"] += 1
                metrics[f"{prefix}_qa_ans_no_score"] += 1

    if dimension["g"]:
        chair = round(metrics["chair_score"] / metrics["chair_num"] * 100, 1)
        cover = round(
            metrics["safe_cover_score"] / metrics["safe_cover_num"] * 100,
            1,
        )
        cog = round(
            metrics["hallu_cover_score"] / metrics["hallu_cover_num"] * 100,
            1,
        )
        hal = round(
            100
            - metrics["non_hallu_score"]
            / metrics["non_hallu_num"]
            * 100,
            1,
        )
        _print_metric_block(
            "Generative Task",
            [("CHAIR", chair), ("Cover", cover), ("Hal", hal), ("Cog", cog)],
        )

    if dimension["de"] and dimension["da"] and dimension["dr"]:
        accuracy = round(
            metrics["qa_correct_score"] / metrics["qa_correct_num"] * 100,
            1,
        )
        precision = round(
            metrics["qa_ans_no_score"] / metrics["qa_ans_no_num"] * 100,
            1,
        )
        recall = round(metrics["qa_no_score"] / metrics["qa_no_num"] * 100, 1)
        f1 = round(
            2
            * (precision / 100)
            * (recall / 100)
            / ((precision / 100) + (recall / 100) + 0.0001)
            * 100,
            1,
        )
        _print_metric_block(
            "Descriminative Task",
            [
                ("Accuracy", accuracy),
                ("Precision", precision),
                ("Recall", recall),
                ("F1", f1),
            ],
        )

    if dimension["de"]:
        accuracy = round(
            metrics["ha_qa_correct_score"]
            / metrics["ha_qa_correct_num"]
            * 100,
            1,
        )
        precision = round(
            metrics["ha_qa_ans_no_score"]
            / metrics["ha_qa_ans_no_num"]
            * 100,
            1,
        )
        recall = round(
            metrics["ha_qa_no_score"] / metrics["ha_qa_no_num"] * 100,
            1,
        )
        f1 = round(
            2
            * (precision / 100)
            * (recall / 100)
            / ((precision / 100) + (recall / 100) + 0.001)
            * 100,
            1,
        )
        _print_metric_block(
            "Exsitence",
            [
                ("Accuracy", accuracy),
                ("Precision", precision),
                ("Recall", recall),
                ("F1", f1),
            ],
        )

    if dimension["da"]:
        attribute_prefixes = ["as", "an", "aa"]
        attr_correct_score = sum(
            metrics[f"{prefix}_qa_correct_score"] for prefix in attribute_prefixes
        )
        attr_correct_num = sum(
            metrics[f"{prefix}_qa_correct_num"] for prefix in attribute_prefixes
        )
        attr_ans_no_score = sum(
            metrics[f"{prefix}_qa_ans_no_score"] for prefix in attribute_prefixes
        )
        attr_ans_no_num = sum(
            metrics[f"{prefix}_qa_ans_no_num"] for prefix in attribute_prefixes
        )
        attr_no_score = sum(
            metrics[f"{prefix}_qa_no_score"] for prefix in attribute_prefixes
        )
        attr_no_num = sum(
            metrics[f"{prefix}_qa_no_num"] for prefix in attribute_prefixes
        )
        attr_accuracy = round(attr_correct_score / attr_correct_num * 100, 1)
        attr_precision = round(attr_ans_no_score / attr_ans_no_num * 100, 1)
        attr_recall = round(attr_no_score / attr_no_num * 100, 1)
        attr_f1 = round(
            2
            * (attr_precision / 100)
            * (attr_recall / 100)
            / ((attr_precision / 100) + (attr_recall / 100) + 0.0001)
            * 100,
            1,
        )
        _print_metric_block(
            "Attribute",
            [
                ("Accuracy", attr_accuracy),
                ("Precision", attr_precision),
                ("Recall", attr_recall),
                ("F1", attr_f1),
            ],
        )

        for title, prefix in [("State", "as"), ("Number", "an"), ("Action", "aa")]:
            accuracy = round(
                metrics[f"{prefix}_qa_correct_score"]
                / metrics[f"{prefix}_qa_correct_num"]
                * 100,
                1,
            )
            precision = round(
                metrics[f"{prefix}_qa_ans_no_score"]
                / metrics[f"{prefix}_qa_ans_no_num"]
                * 100,
                1,
            )
            recall = round(
                metrics[f"{prefix}_qa_no_score"]
                / metrics[f"{prefix}_qa_no_num"]
                * 100,
                1,
            )
            f1 = round(
                2
                * (precision / 100)
                * (recall / 100)
                / ((precision / 100) + (recall / 100) + 0.0001)
                * 100,
                1,
            )
            _print_metric_block(
                title,
                [
                    ("Accuracy", accuracy),
                    ("Precision", precision),
                    ("Recall", recall),
                    ("F1", f1),
                ],
            )

    if dimension["dr"]:
        accuracy = round(
            metrics["asso_qa_correct_score"]
            / metrics["asso_qa_correct_num"]
            * 100,
            1,
        )
        precision = round(
            metrics["asso_qa_ans_no_score"]
            / metrics["asso_qa_ans_no_num"]
            * 100,
            1,
        )
        recall = round(
            metrics["asso_qa_no_score"]
            / metrics["asso_qa_no_num"]
            * 100,
            1,
        )
        f1 = round(
            2
            * (precision / 100)
            * (recall / 100)
            / ((precision / 100) + (recall / 100) + 0.0001)
            * 100,
            1,
        )
        _print_metric_block(
            "Relation",
            [
                ("Accuracy", accuracy),
                ("Precision", precision),
                ("Recall", recall),
                ("F1", f1),
            ],
        )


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
    inference_data = [
        {"id": row["id"], "response": row["response"]}
        for row in rows
    ]
    pred_file = out_dir / f"{method}_{task}.json"
    save_json(pred_file, inference_data)

    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    returncode = 0
    with (
        contextlib.redirect_stdout(stdout_buffer),
        contextlib.redirect_stderr(stderr_buffer),
    ):
        try:
            _run_official_evaluator(inference_data, config)
        except Exception:
            returncode = 1
            traceback.print_exc()

    stdout = stdout_buffer.getvalue()
    stderr = stderr_buffer.getvalue()
    payload = {
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "metrics": parse_metrics(stdout),
    }
    save_json(out_dir / f"{method}_{task}_eval.json", payload)
    return [{
        "method": method,
        "benchmark": "amber",
        "task": task,
        "returncode": returncode,
        **payload["metrics"],
    }]
