#!/usr/bin/env python
from __future__ import annotations

"""Install and validate the external MiniGPT-4 assets used by CaL-VCD."""

#MINIGPT-4 is A LOT more manual than llava, instructlbip, or qwen, and has to be manually downloaded.
# LLaVA, InstructBLIP or Qwen3-VL do NOT need to be automatically downloaded, and will download when running evaluation for them

#This downloads the minigpt4 repo, and vicuna weights, and sets it up

# To validate installation, do --check

import argparse
import os
import shutil
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXTERNAL_ROOT = PROJECT_ROOT / "external"

MINIGPT4_REPO = "https://github.com/Vision-CAIR/MiniGPT-4.git"
VICUNA_REPO = "Vision-CAIR/vicuna-7b"
MINIGPT4_7B_CHECKPOINT_GDRIVE_ID = "1RY9jV0dyqLX-o38LrumkKRh6Jtaop58R"
MINIGPT4_7B_CHECKPOINT_NAME = "prerained_minigpt4_7b.pth"


def expand_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value)))).resolve()


def clone_repo(destination: Path, force: bool = False) -> None:
    if destination.exists():
        if not force:
            print(f"Using existing MiniGPT-4 repository: {destination}")
            return
        shutil.rmtree(destination)

    if shutil.which("git") is None:
        raise RuntimeError("git is required to install MiniGPT-4.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", MINIGPT4_REPO, str(destination)],
        check=True,
    )


def download_vicuna(local_files_only: bool = False) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required. Activate the calvcd environment first."
        ) from exc

    path = snapshot_download(
        repo_id=VICUNA_REPO,
        local_files_only=local_files_only,
    )
    return Path(path).resolve()


def download_checkpoint(destination: Path, force: bool = False) -> Path:
    if destination.is_file() and destination.stat().st_size > 0 and not force:
        print(f"Using existing MiniGPT-4 checkpoint: {destination}")
        return destination

    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError(
            "gdown is required. Activate the calvcd environment first."
        ) from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()

    result = gdown.download(
        id=MINIGPT4_7B_CHECKPOINT_GDRIVE_ID,
        output=str(destination),
        quiet=False,
    )
    if result is None or not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(
            "MiniGPT-4 checkpoint download failed. "
            "The upstream Google Drive link may have changed."
        )
    return destination


def write_calvcd_config(
    repo: Path,
    vicuna_path: Path,
    checkpoint_path: Path,
) -> Path:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required. Activate the calvcd environment first."
        ) from exc

    source = repo / "eval_configs" / "minigpt4_eval.yaml"
    destination = repo / "eval_configs" / "minigpt4_eval_calvcd.yaml"

    if not source.is_file():
        raise FileNotFoundError(f"Official MiniGPT-4 eval config not found: {source}")

    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise RuntimeError(f"Unexpected MiniGPT-4 config format: {source}")

    model = config.setdefault("model", {})
    if not isinstance(model, dict):
        raise RuntimeError(f"Unexpected MiniGPT-4 model config format: {source}")

    model["ckpt"] = str(checkpoint_path.resolve())
    model["llama_model"] = str(vicuna_path.resolve())

    destination.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )
    print(f"Wrote CaL-VCD MiniGPT-4 config: {destination}")
    return destination


def install(external_root: Path, force: bool = False) -> None:
    repo = external_root / "MiniGPT-4"
    checkpoint = repo / "checkpoints" / MINIGPT4_7B_CHECKPOINT_NAME

    clone_repo(repo, force=force)

    print(f"\nDownloading/checking Vicuna-7B: {VICUNA_REPO}")
    vicuna_path = download_vicuna()
    print(f"Vicuna-7B cache: {vicuna_path}")

    print("\nDownloading/checking MiniGPT-4 Vicuna-7B checkpoint")
    download_checkpoint(checkpoint, force=force)

    config = write_calvcd_config(
        repo=repo,
        vicuna_path=vicuna_path,
        checkpoint_path=checkpoint,
    )

    print("\nMiniGPT-4 setup complete.")
    print(f"Repository: {repo}")
    print(f"Config:     {config}")
    print(f"Checkpoint: {checkpoint}")


def check(external_root: Path) -> bool:
    repo = external_root / "MiniGPT-4"
    config = repo / "eval_configs" / "minigpt4_eval_calvcd.yaml"
    checkpoint = repo / "checkpoints" / MINIGPT4_7B_CHECKPOINT_NAME

    checks = [
        ("MiniGPT-4 repository", repo / "minigpt4"),
        ("CaL-VCD MiniGPT-4 config", config),
        ("MiniGPT-4 7B checkpoint", checkpoint),
    ]

    ok = True
    print("MINIGPT-4")
    for label, path in checks:
        present = path.exists() and (
            not path.is_file() or path.stat().st_size > 0
        )
        print(f"  {'OK' if present else 'MISSING':<8} {label}")
        print(f"           {path}")
        ok = ok and present

    try:
        vicuna_path = download_vicuna(local_files_only=True)
        print("  OK       Vicuna-7B Hugging Face cache")
        print(f"           {vicuna_path}")
    except Exception as exc:
        print("  MISSING  Vicuna-7B Hugging Face cache")
        print(f"           {type(exc).__name__}: {exc}")
        ok = False

    print(f"\nOverall status: {'READY' if ok else 'INCOMPLETE'}")
    return ok


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Set up the external MiniGPT-4 assets used by CaL-VCD."
    )
    parser.add_argument(
        "--external-root",
        type=Path,
        default=DEFAULT_EXTERNAL_ROOT,
        help="Directory in which the MiniGPT-4 repository is stored.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check the existing installation without downloading anything.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the existing MiniGPT-4 repository/checkpoint.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    external_root = expand_path(args.external_root)

    if args.check:
        return 0 if check(external_root) else 1

    install(external_root, force=args.force)
    return 0 if check(external_root) else 1


if __name__ == "__main__":
    raise SystemExit(main())
