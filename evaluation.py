#!/usr/bin/env python
from __future__ import annotations

"""Run CaL-VCD on one benchmark configured in benchmark_config.yaml."""

import argparse
import contextlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from benchmark_modules import load_benchmark_module
from benchmark_modules.common import (
    append_jsonl,
    compact_text,
    csv_list,
    jsonable,
    load_benchmark_config,
    save_json,
    write_jsonl,
    write_summary_csv,
)
from cal_vcd import CaLVCDConfig, generate


ROOT = Path(__file__).resolve().parent
SUPPORTED_METHODS = {"greedy", "top_p", "cal_vcd", "cal_vcd_top_p"}
PROJECTED_VISUAL_NULL_MODES = {"zero_visual_embeddings", "shuffle_visual_tokens"}


# ============================================================
# Diagnostics and timing
# ============================================================


def log_stats(logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "num_steps": 0,
        "triggered_steps": 0,
        "changed_choice_steps": 0,
        "candidate_checked": 0,
        "candidate_corrected": 0,
        "candidate_skipped": 0,
        "candidate_gate_active": 0,
        "candidate_gate_skipped": 0,
        "localized_counterfactual_used_candidates": 0,
        "localized_counterfactual_fallback_candidates": 0,
        "visual_null_checked": 0,
        "visual_null_suppression_applied_steps": 0,
        "visual_null_suppressed_tokens": 0,
    }
    reasons: Dict[str, int] = defaultdict(int)
    for row in logs:
        if row.get("event") == "timing_summary":
            continue
        out["num_steps"] += 1
        out["triggered_steps"] += int(bool(row.get("triggered")))
        out["changed_choice_steps"] += int(bool(row.get("changed_choice")))
        reasons[str(row.get("reason", "unknown"))] += 1
        guard = row.get("guard") or {}
        out["candidate_checked"] += int(guard.get("checked", 0))
        out["candidate_corrected"] += int(guard.get("corrected", 0))
        out["candidate_skipped"] += int(guard.get("skipped", 0))
        out["candidate_gate_active"] += int(guard.get("candidate_gate_active", 0))
        out["candidate_gate_skipped"] += int(guard.get("candidate_gate_skipped", 0))
        out["localized_counterfactual_used_candidates"] += int(
            guard.get("localized_counterfactual_used_candidates", 0)
        )
        out["localized_counterfactual_fallback_candidates"] += int(
            guard.get("localized_counterfactual_fallback_candidates", 0)
        )
        out["visual_null_checked"] += int(guard.get("visual_null_checked", 0))
        out["visual_null_suppression_applied_steps"] += int(
            guard.get("visual_null_suppression_applied", 0)
        )
        out["visual_null_suppressed_tokens"] += int(
            guard.get("visual_null_suppressed_tokens", 0)
        )
    out["reason_counts"] = dict(reasons)
    return out


def extract_timing(logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    for item in reversed(logs or []):
        if isinstance(item, dict) and item.get("event") == "timing_summary":
            return dict(item.get("timing") or {})
    return {}


def summarize_timing(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    numeric = [
        "total_wall_time_sec",
        "num_generated_tokens",
        "ms_per_token",
        "num_steps",
        "num_forward_logits",
        "num_forward_attn",
        "num_forward_hidden",
        "num_visual_null_forwards",
        "num_candidate_counterfactual_forwards",
        "avg_forward_passes_per_step",
        "avg_active_candidates_per_step",
        "avg_corrected_candidates_per_step",
    ]
    result: Dict[str, Any] = {"num_examples": len(rows)}
    for key in numeric:
        values = [float(row.get(key, 0.0)) for row in rows if row.get(key) is not None]
        if values:
            result[key] = sum(values) / len(values)
    result["total_wall_time_sec_sum"] = sum(
        float(row.get("total_wall_time_sec", 0.0)) for row in rows
    )
    result["num_generated_tokens_sum"] = sum(
        int(row.get("num_generated_tokens", 0)) for row in rows
    )
    if result["num_generated_tokens_sum"] > 0:
        result["ms_per_token_global"] = (
            1000.0
            * result["total_wall_time_sec_sum"]
            / result["num_generated_tokens_sum"]
        )
    return result


# ============================================================
# CaL-VCD configuration
# ============================================================


def resolve_visual_null_profile(
    requested_profile: str,
    benchmark_config: Dict[str, Any],
) -> str:
    if requested_profile != "auto":
        return requested_profile
    return str(benchmark_config.get("visual_null_profile", "disabled"))


def build_method_config(
    args: argparse.Namespace,
    benchmark_config: Dict[str, Any],
) -> CaLVCDConfig:
    profile = resolve_visual_null_profile(args.visual_null_profile, benchmark_config)
    constructors = {
        "binary": CaLVCDConfig.for_binary_tasks,
        "open_ended": CaLVCDConfig.for_open_ended_tasks,
        "visual_null_only": CaLVCDConfig.for_visual_null_only,
        "disabled": CaLVCDConfig.without_visual_null,
    }
    if profile not in constructors:
        raise ValueError(f"Unknown visual-null profile: {profile}")

    config = constructors[profile]()
    config.seed = int(args.seed)
    config.max_new_tokens = int(args.max_new_tokens)
    config.vocab_dir = Path(args.vocab_dir)
    config.top_p = float(args.top_p)
    config.temperature = float(args.temperature)
    config.top_p_min_tokens_to_keep = int(args.top_p_min_tokens_to_keep)
    config.candidate_top_k = int(args.candidate_top_k)
    config.candidate_instability_threshold = float(args.candidate_instability_threshold)
    config.candidate_alpha = float(args.candidate_alpha)
    config.use_plausibility_constraint = bool(args.use_plausibility_constraint)
    config.use_hesitation_gate = not bool(args.disable_hesitation_gate)
    config.use_localized_counterfactuals = not bool(
        args.disable_localized_counterfactuals
    )
    if args.visual_null_type is not None:
        config.visual_null_type = args.visual_null_type
    return config.normalized()


# ============================================================
# Model adapters
# ============================================================


def build_adapter(args: argparse.Namespace):
    try:
        if args.adapter == "llava_hf":
            from model_adapters.llava_hf import LLaVAHFAdapter

            return LLaVAHFAdapter(
                model_id=args.model_id,
                device_map=args.device_map,
                torch_dtype=args.torch_dtype,
                trust_remote_code=args.trust_remote_code,
            )

        if args.adapter == "instructblip_hf":
            from model_adapters.instructblip_hf import InstructBLIPHFAdapter

            return InstructBLIPHFAdapter(
                model_id=args.model_id,
                device_map=args.device_map,
                torch_dtype=args.torch_dtype,
                trust_remote_code=args.trust_remote_code,
            )

        if args.adapter == "minigpt4_official":
            from model_adapters.minigpt4_official import MiniGPT4Adapter

            return MiniGPT4Adapter(
                model_id=args.model_id,
                minigpt4_repo_path=args.minigpt4_repo_path,
                cfg_path=args.minigpt4_cfg_path,
                device=args.minigpt4_device,
                torch_dtype=args.torch_dtype,
                trust_remote_code=args.trust_remote_code,
            )

        if args.adapter == "qwen3_vl_hf":
            from model_adapters.qwen3_vl_hf import Qwen3VLHFAdapter

            return Qwen3VLHFAdapter(
                model_id=args.model_id,
                device_map=args.device_map,
                torch_dtype=args.torch_dtype,
                trust_remote_code=args.trust_remote_code,
                min_pixels=args.qwen_min_pixels,
                max_pixels=args.qwen_max_pixels,
            )
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"Adapter {args.adapter!r} is selected, but its module is not installed."
        ) from exc

    raise ValueError(f"Unknown adapter: {args.adapter}")


def validate_methods(methods: List[str]) -> None:
    unsupported = [method for method in methods if method not in SUPPORTED_METHODS]
    if unsupported:
        raise ValueError(
            f"Unsupported methods {unsupported}; choose from {sorted(SUPPORTED_METHODS)}"
        )


# ============================================================
# Command-line arguments
# ============================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    run = parser.add_argument_group("Run")
    run.add_argument("--benchmark", required=True)
    run.add_argument("--variant", default=None)
    run.add_argument("--config", type=Path, default=ROOT / "benchmark_config.yaml")
    run.add_argument("--output_dir", type=Path, default=ROOT / "outputs")
    run.add_argument("--max_items", type=int, default=None)
    run.add_argument("--max_new_tokens", type=int, default=None)
    run.add_argument("--run_eval", action="store_true")

    model = parser.add_argument_group("Model")
    model.add_argument(
        "--adapter",
        choices=["llava_hf", "instructblip_hf", "minigpt4_official", "qwen3_vl_hf"],
        default="llava_hf",
    )
    model.add_argument("--model_id", default="llava-hf/llava-1.5-7b-hf")
    model.add_argument("--device_map", default="auto")
    model.add_argument(
        "--torch_dtype",
        choices=["float16", "bfloat16", "float32", "auto"],
        default=None,
        help="Optional override; defaults are selected per adapter.", 
    )
    model.add_argument("--trust_remote_code", action="store_true")
    model.add_argument("--minigpt4_repo_path", default=None)
    model.add_argument("--minigpt4_cfg_path", default=None)
    model.add_argument("--minigpt4_device", default=None)
    model.add_argument("--qwen_min_pixels", type=int, default=None)
    model.add_argument("--qwen_max_pixels", type=int, default=None)

    method = parser.add_argument_group("CaL-VCD")
    method.add_argument(
        "--methods",
        default="cal_vcd",
        help="Comma-separated: greedy, top_p, cal_vcd, cal_vcd_top_p.",
    )
    method.add_argument("--run_name", default=None)
    method.add_argument("--seed", type=int, default=42)
    method.add_argument("--vocab_dir", type=Path, default=ROOT / "data" / "vocab")
    method.add_argument("--top_p", type=float, default=0.90)
    method.add_argument("--temperature", type=float, default=1.0)
    method.add_argument("--top_p_min_tokens_to_keep", type=int, default=1)
    method.add_argument("--candidate_top_k", type=int, default=10)
    method.add_argument("--candidate_instability_threshold", type=float, default=0.04)
    method.add_argument("--candidate_alpha", type=float, default=1.0)
    method.add_argument("--use_plausibility_constraint", action="store_true")
    method.add_argument("--disable_hesitation_gate", action="store_true")
    method.add_argument("--disable_localized_counterfactuals", action="store_true")
    method.add_argument(
        "--visual_null_profile",
        choices=["auto", "binary", "open_ended", "visual_null_only", "disabled"],
        default="auto",
    )
    method.add_argument(
        "--visual_null_type",
        choices=[
            "gray",
            "black",
            "noise",
            "zero_visual_embeddings",
            "shuffle_visual_tokens",
        ],
        default=None,
    )
    method.add_argument("--save_diagnostics", action="store_true")
    method.add_argument("--show_generate_output", action="store_true")
    return parser


# ============================================================
# Evaluation loop
# ============================================================


def main() -> None:
    args = build_arg_parser().parse_args()
    benchmark_config, prompts, _ = load_benchmark_config(
        args.config,
        args.benchmark,
        variant=args.variant,
    )
    benchmark = load_benchmark_module(
        str(benchmark_config.get("module", args.benchmark))
    )

    if args.max_new_tokens is None:
        args.max_new_tokens = int(benchmark_config["max_new_tokens"])

    methods = csv_list(args.methods)
    validate_methods(methods)
    run_name = args.run_name or "_".join(methods)

    base_out = Path(args.output_dir) / args.benchmark
    cache_dir = base_out / "_decoded_images"
    examples = benchmark.load_examples(
        benchmark_config,
        cache_dir,
        max_items=args.max_items,
    )
    if args.max_items is not None:
        examples = examples[:args.max_items]
        sample_folder = f"samples_{len(examples)}"
    else:
        sample_folder = "samples_all"

    out_dir = base_out / sample_folder / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    method_config = build_method_config(args, benchmark_config)
    adapter = build_adapter(args)
    if (
        method_config.use_visual_null_suppression
        and method_config.visual_null_type in PROJECTED_VISUAL_NULL_MODES
        and not callable(getattr(adapter, "forward_logits_visual_null", None))
    ):
        raise ValueError(
            f"Visual-null type {method_config.visual_null_type!r} requires "
            "an adapter with projected-visual-null support."
        )

    adapter.load(
        require_attentions=(
            any(method in {"cal_vcd", "cal_vcd_top_p"} for method in methods)
            and bool(method_config.use_localized_counterfactuals)
            and not bool(method_config.visual_null_only)
        )
    )

    predictions: Dict[str, List[Dict[str, Any]]] = {
        method: [] for method in methods
    }
    timing_rows: Dict[str, List[Dict[str, Any]]] = {
        method: [] for method in methods
    }
    skipped: List[Dict[str, Any]] = []

    for index, example in enumerate(examples, start=1):
        image_path = Path(example["image_path"])
        if not image_path.exists():
            print(f"Missing image, skipping: {image_path}")
            skipped.append({
                "id": example.get("id"),
                "image_path": str(image_path),
                "reason": "missing_image",
            })
            continue

        print(
            f"\n[{index}/{len(examples)}] benchmark={args.benchmark} "
            f"subset={example.get('subset')} id={example.get('id')} "
            f"image={example.get('image')}",
            flush=True,
        )
        image = Image.open(image_path).convert("RGB")
        prompt = benchmark.build_prompt(example, benchmark_config, prompts)

        for method in methods:
            print(f"  {method}", flush=True)
            if args.show_generate_output:
                response, logs = generate(
                    adapter=adapter,
                    image=image,
                    user_prompt=prompt,
                    mode=method,
                    cfg=method_config,
                    prompt_is_formatted=True,
                    max_new_tokens=args.max_new_tokens,
                )
            else:
                log_path = out_dir / f"{method}_generate_stdout_stderr.log"
                with log_path.open("a", encoding="utf-8") as log_file:
                    log_file.write(
                        f"\n--- example={index} "
                        f"id={compact_text(example.get('id'), 80)} "
                        f"image={compact_text(example.get('image'), 80)} ---\n"
                    )
                    with (
                        contextlib.redirect_stdout(log_file),
                        contextlib.redirect_stderr(log_file),
                    ):
                        response, logs = generate(
                            adapter=adapter,
                            image=image,
                            user_prompt=prompt,
                            mode=method,
                            cfg=method_config,
                            prompt_is_formatted=True,
                            max_new_tokens=args.max_new_tokens,
                        )

            response = response.strip()
            timing = extract_timing(logs)
            if timing:
                timing_rows[method].append({
                    "id": example.get("id"),
                    "benchmark": args.benchmark,
                    "subset": example.get("subset"),
                    "category": example.get("category"),
                    "image": example.get("image"),
                    "method": method,
                    **timing,
                })

            prediction = {
                "id": example.get("id"),
                "benchmark": args.benchmark,
                "subset": example.get("subset"),
                "category": example.get("category"),
                "image": example.get("image"),
                "question": example.get("question"),
                "label": example.get("label"),
                "response": response,
            }
            prediction.update(
                benchmark.prepare_prediction(
                    example,
                    response,
                    benchmark_config,
                )
            )
            predictions[method].append(prediction)

            if args.save_diagnostics:
                append_jsonl(
                    out_dir / f"{method}_diagnostics.jsonl",
                    {
                        "id": example.get("id"),
                        "benchmark": args.benchmark,
                        "subset": example.get("subset"),
                        "category": example.get("category"),
                        "image": example.get("image"),
                        "method": method,
                        **log_stats(logs),
                    },
                )

    save_json(out_dir / "run_config.json", {
        "runner_args": vars(args),
        "benchmark_config": jsonable(benchmark_config),
        "resolved_visual_null_profile": resolve_visual_null_profile(
            args.visual_null_profile,
            benchmark_config,
        ),
        "method_config": method_config.to_dict(),
        "methods": methods,
        "num_loaded_examples": len(examples),
        "num_skipped": len(skipped),
    })
    if skipped:
        save_json(out_dir / "skipped_examples.json", skipped)

    for method, rows in timing_rows.items():
        if rows:
            write_jsonl(out_dir / f"{method}_timing_per_sample.jsonl", rows)
            save_json(
                out_dir / f"{method}_timing_summary.json",
                summarize_timing(rows),
            )

    summary_rows: List[Dict[str, Any]] = []
    for method, rows in predictions.items():
        save_json(out_dir / f"{method}_predictions.json", rows)
        write_jsonl(out_dir / f"{method}_predictions.jsonl", rows)
        benchmark.save_outputs(rows, out_dir, method, benchmark_config)
        if args.run_eval:
            summary_rows.extend(
                benchmark.evaluate(
                    rows,
                    out_dir,
                    method,
                    benchmark_config,
                    max_items=args.max_items,
                )
            )

    if summary_rows:
        write_summary_csv(out_dir / "metrics_summary.csv", summary_rows)
        save_json(out_dir / "metrics_summary.json", summary_rows)


if __name__ == "__main__":
    main()
