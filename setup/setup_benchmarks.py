#!/usr/bin/env python
from __future__ import annotations

"""Create, download, materialize, and validate the CaL-VCD benchmark layout.

By default the benchmark root is repository-local:
    <CaL-VCD>/data/benchmarks

The downloader uses official project links where possible. Some benchmarks are
downloaded as archives/repositories; others are materialized into the exact
layout consumed by CaL-VCD.

No existing benchmark files are overwritten unless --force is supplied.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = PROJECT_ROOT / "data" / "benchmarks"

COCO_URLS = {
    "coco2014_images": "http://images.cocodataset.org/zips/val2014.zip",
    "coco2014_annotations": "http://images.cocodataset.org/annotations/annotations_trainval2014.zip",
    "coco2017_images": "http://images.cocodataset.org/zips/val2017.zip",
    "coco2017_annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}
AOKVQA_URL = (
    "https://prior-datasets.s3.us-east-2.amazonaws.com/"
    "aokvqa/aokvqa_v1p0.tar.gz"
)
AMBER_REPO = "https://github.com/junyangwang0410/AMBER.git"
POPE_REPO = "https://github.com/RUCAIBox/POPE.git"
CHAIR_SYNONYMS_URL = (
    "https://raw.githubusercontent.com/LisaAnne/Hallucination/"
    "master/data/synonyms.txt"
)

# Official/current benchmark download sources.
# AMBER README -> Google Drive AMBER.zip.
AMBER_IMAGES_GDRIVE_ID = "1MaCHgtupcZUjf007anNl4_MV0o4DjXvl"
# RLAIF-V MMHal-Bench evaluation data -> Google Drive JSONL.
MMHAL_GDRIVE_ID = "1mQyAbeGgRyiVV6qjVkUI1uY_g9E-bDTH"
# The official MME Evaluation branch currently links this Hugging Face dataset.
MME_HF_REPO = "darkyarding/MME"
MME_HF_FILENAME = "MME_Benchmark_release_version.zip"
# Official MMStar Hugging Face dataset.
MMSTAR_HF_DATASET = "Lin-Chen/MMStar"

MME_CATEGORIES = {
    "artwork",
    "celebrity",
    "code_reasoning",
    "color",
    "commonsense_reasoning",
    "count",
    "existence",
    "landmark",
    "numerical_calculation",
    "OCR",
    "position",
    "posters",
    "scene",
    "text_translation",
}


@dataclass
class Check:
    label: str
    path: Path
    kind: str = "exists"
    required: bool = True
    alternatives: tuple[Path, ...] = ()
    detail: str = ""


@dataclass
class Result:
    benchmark: str
    checks: list[tuple[Check, bool, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(ok or not check.required for check, ok, _ in self.checks)


def expand_path(path: Path | str, *, relative_to: Path | None = None) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(path))))
    if not expanded.is_absolute() and relative_to is not None:
        expanded = relative_to / expanded
    return expanded.resolve()


def layout_paths(root: Path) -> dict[str, Path]:
    root = expand_path(root)
    return {
        "root": root,
        "amber": root / "amber",
        "amber_repo": root / "amber" / "AMBER",
        "amber_images": root / "amber" / "images",
        "aokvqa_annotations": root / "aokvqa" / "annotations",
        "chair": root / "chair",
        "chair_splits": root / "chair" / "splits",
        "chair_synonyms": root / "chair" / "synonyms.txt",
        "coco2014": root / "coco" / "2014",
        "coco2014_images": root / "coco" / "2014" / "val2014",
        "coco2014_annotations": root / "coco" / "2014" / "annotations",
        "coco2017": root / "coco" / "2017",
        "coco2017_images": root / "coco" / "2017" / "val2017",
        "coco2017_annotations": root / "coco" / "2017" / "annotations",
        "mme": root / "mme" / "MME_Benchmark_release_version",
        "mmhal": root / "mmhal",
        "mmhal_file": root / "mmhal" / "mmhal-bench_with_image.jsonl",
        "mmstar_annotations": root / "mmstar" / "annotations",
        "mmstar_file": root / "mmstar" / "annotations" / "mmstar_val.jsonl",
        "mmstar_images": root / "mmstar" / "images",
        "pope": root / "pope",
        "pope_repo": root / "pope" / "POPE",
        "pope_annotations": root / "pope" / "annotations",
    }


def init_layout(root: Path) -> None:
    p = layout_paths(root)
    directories = [
        p["amber"],
        p["amber_images"],
        p["aokvqa_annotations"],
        p["chair_splits"],
        p["coco2014"],
        p["coco2017"],
        p["mme"].parent,
        p["mmhal"],
        p["mmstar_annotations"],
        p["mmstar_images"],
        p["pope"],
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    print(f"Initialized benchmark layout at: {p['root']}")


def count_files(path: Path, suffixes: Sequence[str] | None = None) -> int:
    if not path.exists() or not path.is_dir():
        return 0
    suffixes_lower = {s.lower() for s in suffixes or ()}
    count = 0
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        if suffixes_lower and item.suffix.lower() not in suffixes_lower:
            continue
        count += 1
    return count


def nonempty_dir(path: Path) -> bool:
    try:
        return path.is_dir() and next(path.iterdir(), None) is not None
    except OSError:
        return False


def valid_json_file(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    try:
        with path.open("r", encoding="utf-8") as handle:
            json.load(handle)
        return True, "valid JSON"
    except Exception as exc:
        return False, f"invalid JSON: {type(exc).__name__}: {exc}"


def valid_json_or_jsonl(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    try:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return False, "empty"
        if text.startswith("[") or text.startswith("{"):
            try:
                json.loads(text)
                return True, "valid JSON"
            except json.JSONDecodeError:
                pass
        rows = 0
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                json.loads(line)
                rows += 1
        return rows > 0, f"valid JSONL ({rows} rows)"
    except Exception as exc:
        return False, f"invalid JSON/JSONL: {type(exc).__name__}: {exc}"


def evaluate_check(check: Check) -> tuple[bool, str]:
    candidates = (check.path, *check.alternatives)
    for candidate in candidates:
        if check.kind == "file" and candidate.is_file():
            return True, str(candidate)
        if check.kind == "dir" and candidate.is_dir():
            return True, str(candidate)
        if check.kind == "nonempty_dir" and nonempty_dir(candidate):
            return True, f"{candidate} ({count_files(candidate)} files)"
        if check.kind == "json":
            ok, detail = valid_json_file(candidate)
            if ok:
                return True, f"{candidate} ({detail})"
        if check.kind == "json_or_jsonl":
            ok, detail = valid_json_or_jsonl(candidate)
            if ok:
                return True, f"{candidate} ({detail})"
        if check.kind == "exists" and candidate.exists():
            return True, str(candidate)
    return False, check.detail or str(check.path)


def check_amber(p: dict[str, Path]) -> Result:
    repo_data = p["amber_repo"] / "data"
    checks = [
        Check("official AMBER repository", p["amber_repo"], "dir"),
        Check("AMBER images", p["amber_images"], "nonempty_dir"),
        Check("generative queries", repo_data / "query" / "query_generative.json", "json"),
        Check("discriminative queries", repo_data / "query" / "query_discriminative.json", "json"),
        Check("relation map", repo_data / "relation.json", "json"),
        Check("safe words", repo_data / "safe_words.txt", "file"),
        Check("ground-truth annotations", repo_data / "annotations.json", "json"),
        Check("metric initializers", repo_data / "metrics.txt", "file"),
    ]
    return run_checks("amber", checks)


def check_aokvqa(p: dict[str, Path]) -> Result:
    checks = [
        Check(
            "A-OKVQA validation annotations",
            p["aokvqa_annotations"] / "aokvqa_v1p0_val.json",
            "json",
        ),
        Check(
            "A-OKVQA test annotations",
            p["aokvqa_annotations"] / "aokvqa_v1p0_test.json",
            "json",
            required=False,
        ),
        Check(
            "A-OKVQA train annotations",
            p["aokvqa_annotations"] / "aokvqa_v1p0_train.json",
            "json",
            required=False,
        ),
        Check("COCO 2017 validation images", p["coco2017_images"], "nonempty_dir"),
    ]
    return run_checks("aokvqa", checks)


def check_chair(p: dict[str, Path]) -> Result:
    checks = [
        Check("COCO 2014 validation images", p["coco2014_images"], "nonempty_dir"),
        Check(
            "COCO 2014 caption annotations",
            p["coco2014_annotations"] / "captions_val2014.json",
            "json",
        ),
        Check(
            "COCO 2014 instance annotations",
            p["coco2014_annotations"] / "instances_val2014.json",
            "json",
        ),
        Check("CHAIR synonyms", p["chair_synonyms"], "file"),
        Check("optional CHAIR split files", p["chair_splits"], "dir", required=False),
    ]
    return run_checks("chair", checks)


def check_coco(p: dict[str, Path]) -> Result:
    checks = [
        Check("COCO 2014 validation images", p["coco2014_images"], "nonempty_dir"),
        Check(
            "COCO 2014 captions",
            p["coco2014_annotations"] / "captions_val2014.json",
            "json",
        ),
        Check(
            "COCO 2014 instances",
            p["coco2014_annotations"] / "instances_val2014.json",
            "json",
        ),
        Check("COCO 2017 validation images", p["coco2017_images"], "nonempty_dir"),
        Check(
            "COCO 2017 instances",
            p["coco2017_annotations"] / "instances_val2017.json",
            "json",
            required=False,
        ),
    ]
    return run_checks("coco", checks)


def check_mme(p: dict[str, Path]) -> Result:
    result = run_checks(
        "mme",
        [Check("MME release root", p["mme"], "dir")],
    )
    if p["mme"].is_dir():
        present = {item.name for item in p["mme"].iterdir() if item.is_dir()}
        missing_categories = sorted(MME_CATEGORIES - present)
        txt_count = count_files(p["mme"], [".txt"])
        image_count = count_files(
            p["mme"], [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
        )
        if missing_categories:
            result.warnings.append(
                "missing expected MME categories: " + ", ".join(missing_categories)
            )
        if txt_count == 0:
            result.warnings.append("no MME .txt annotation files found")
        if image_count == 0:
            result.warnings.append("no MME image files found")
        result.checks.append(
            (
                Check("MME annotation files", p["mme"], required=True),
                txt_count > 0,
                f"{txt_count} .txt files",
            )
        )
        result.checks.append(
            (
                Check("MME image files", p["mme"], required=True),
                image_count > 0,
                f"{image_count} images",
            )
        )

        nested_layout = []
        for category in sorted(MME_CATEGORIES):
            category_dir = p["mme"] / category
            for nested_name in ("images", "questions_answers_YN"):
                nested = category_dir / nested_name
                if nested.is_dir():
                    nested_layout.append(str(nested.relative_to(p["mme"])))
        result.checks.append(
            (
                Check("MME normalized category layout", p["mme"], required=True),
                not nested_layout,
                (
                    "all category files are directly under their category folder"
                    if not nested_layout
                    else "nested folders remain: " + ", ".join(nested_layout)
                ),
            )
        )
    return result


def check_mmhal(p: dict[str, Path]) -> Result:
    result = run_checks(
        "mmhal",
        [Check("MMHal-Bench data", p["mmhal_file"], "json_or_jsonl")],
    )
    if p["mmhal_file"].is_file():
        try:
            text = p["mmhal_file"].read_text(encoding="utf-8").strip()
            if text.startswith("["):
                rows = len(json.loads(text))
            else:
                rows = sum(
                    1
                    for line in text.splitlines()
                    if line.strip()
                )
            if rows != 96:
                result.warnings.append(
                    f"found {rows} MMHal rows; the standard benchmark contains 96"
                )
        except Exception:
            pass
    return result


def check_mmstar(p: dict[str, Path]) -> Result:
    result = run_checks(
        "mmstar",
        [
            Check("MMStar annotations", p["mmstar_file"], "json_or_jsonl"),
            Check("MMStar images", p["mmstar_images"], "nonempty_dir"),
        ],
    )
    if p["mmstar_file"].is_file():
        try:
            text = p["mmstar_file"].read_text(encoding="utf-8").strip()
            if text.startswith("["):
                rows = len(json.loads(text))
            else:
                rows = sum(1 for line in text.splitlines() if line.strip())
            if rows != 1500:
                result.warnings.append(
                    f"found {rows} MMStar rows; the standard validation set contains 1500"
                )
        except Exception:
            pass
    return result


def check_pope(p: dict[str, Path]) -> Result:
    checks = [
        Check(
            "POPE random split",
            p["pope_annotations"] / "coco_pope_random.json",
            "json_or_jsonl",
            alternatives=(
                p["pope_annotations"] / "coco_pope_random.jsonl",
            ),
        ),
        Check(
            "POPE popular split",
            p["pope_annotations"] / "coco_pope_popular.json",
            "json_or_jsonl",
            alternatives=(
                p["pope_annotations"] / "coco_pope_popular.jsonl",
            ),
        ),
        Check(
            "POPE adversarial split",
            p["pope_annotations"] / "coco_pope_adversarial.json",
            "json_or_jsonl",
            alternatives=(
                p["pope_annotations"] / "coco_pope_adversarial.jsonl",
            ),
        ),
        Check("COCO 2014 validation images", p["coco2014_images"], "nonempty_dir"),
        Check("optional official POPE repository", p["pope_repo"], "dir", required=False),
    ]
    return run_checks("pope", checks)


CHECKERS: dict[str, Callable[[dict[str, Path]], Result]] = {
    "amber": check_amber,
    "aokvqa": check_aokvqa,
    "chair": check_chair,
    "coco": check_coco,
    "mme": check_mme,
    "mmhal": check_mmhal,
    "mmstar": check_mmstar,
    "pope": check_pope,
}


def run_checks(benchmark: str, checks: Iterable[Check]) -> Result:
    result = Result(benchmark=benchmark)
    for check in checks:
        ok, detail = evaluate_check(check)
        result.checks.append((check, ok, detail))
    return result


def print_result(result: Result) -> None:
    print(f"\n{result.benchmark.upper()}")
    for check, ok, detail in result.checks:
        status = "OK" if ok else ("OPTIONAL" if not check.required else "MISSING")
        print(f"  {status:<8} {check.label}")
        print(f"           {detail}")
    for warning in result.warnings:
        print(f"  WARNING  {warning}")


def download_file(url: str, destination: Path, force: bool = False) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        print(f"Using existing archive: {destination}")
        return destination

    temp = destination.with_suffix(destination.suffix + ".part")
    if temp.exists():
        temp.unlink()

    def report(blocks: int, block_size: int, total: int) -> None:
        if total <= 0:
            return
        downloaded = min(blocks * block_size, total)
        percent = downloaded * 100.0 / total
        print(
            f"\rDownloading {destination.name}: "
            f"{downloaded / 1024**2:.1f}/{total / 1024**2:.1f} MiB "
            f"({percent:.1f}%)",
            end="",
            flush=True,
        )

    print(f"Source: {url}")
    try:
        urllib.request.urlretrieve(url, temp, reporthook=report)
        print()
        temp.replace(destination)
    except Exception:
        if temp.exists():
            temp.unlink()
        raise
    return destination


def extract_zip(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination_resolved = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if destination_resolved not in target.parents and target != destination_resolved:
                raise RuntimeError(
                    f"Unsafe path in zip archive {archive}: {member.filename}"
                )
        handle.extractall(destination)


def extract_tar(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination_resolved = destination.resolve()
    with tarfile.open(archive, "r:*") as handle:
        for member in handle.getmembers():
            target = (destination / member.name).resolve()
            if destination_resolved not in target.parents and target != destination_resolved:
                raise RuntimeError(
                    f"Unsafe path in tar archive {archive}: {member.name}"
                )
        handle.extractall(destination)


def clone_repo(url: str, destination: Path, force: bool = False) -> None:
    if destination.exists():
        if not force:
            print(f"Using existing repository: {destination}")
            return
        shutil.rmtree(destination)

    if shutil.which("git") is None:
        raise RuntimeError("git is required for repository downloads")
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", url, str(destination)],
        check=True,
    )


def replace_with_symlink(link: Path, target: Path, force: bool = False) -> None:
    if link.exists() or link.is_symlink():
        if link.resolve() == target.resolve():
            return
        if not force:
            print(
                f"Not replacing existing path: {link}\n"
                f"Expected link target: {target}"
            )
            return
        if link.is_dir() and not link.is_symlink():
            shutil.rmtree(link)
        else:
            link.unlink()

    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=True)
        print(f"Linked: {link} -> {target}")
    except OSError as exc:
        print(
            f"Could not create symlink ({exc}). "
            f"Copying directory instead: {target} -> {link}"
        )
        shutil.copytree(target, link)


def install_coco(root: Path, year: str, cache: Path, force: bool) -> None:
    p = layout_paths(root)
    if year == "2014":
        image_key = "coco2014_images"
        annotation_key = "coco2014_annotations"
        base = p["coco2014"]
    elif year == "2017":
        image_key = "coco2017_images"
        annotation_key = "coco2017_annotations"
        base = p["coco2017"]
    else:
        raise ValueError(year)

    image_archive = download_file(
        COCO_URLS[image_key],
        cache / f"val{year}.zip",
        force=force,
    )
    if not p[image_key].is_dir() or force:
        extract_zip(image_archive, base)

    annotation_archive = download_file(
        COCO_URLS[annotation_key],
        cache / f"annotations_trainval{year}.zip",
        force=force,
    )
    if not p[annotation_key].is_dir() or force:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            extract_zip(annotation_archive, tmp_path)
            source = tmp_path / "annotations"
            if not source.is_dir():
                raise RuntimeError(
                    f"Unexpected COCO annotation archive layout: {annotation_archive}"
                )
            if p[annotation_key].exists() and force:
                shutil.rmtree(p[annotation_key])
            if not p[annotation_key].exists():
                shutil.move(str(source), str(p[annotation_key]))


def install_aokvqa(root: Path, cache: Path, force: bool) -> None:
    p = layout_paths(root)
    archive = download_file(
        AOKVQA_URL,
        cache / "aokvqa_v1p0.tar.gz",
        force=force,
    )
    destination = p["aokvqa_annotations"]
    if nonempty_dir(destination) and not force:
        print(f"Using existing A-OKVQA annotations: {destination}")
        return
    if destination.exists() and force:
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    extract_tar(archive, destination)

    # Some archive versions wrap the files in one top-level directory.
    expected = destination / "aokvqa_v1p0_val.json"
    if not expected.exists():
        nested_matches = list(destination.rglob("aokvqa_v1p0_val.json"))
        if len(nested_matches) == 1:
            nested_root = nested_matches[0].parent
            for item in list(nested_root.iterdir()):
                target = destination / item.name
                if not target.exists():
                    shutil.move(str(item), str(target))


def install_amber_repo(root: Path, force: bool) -> None:
    p = layout_paths(root)
    clone_repo(AMBER_REPO, p["amber_repo"], force=force)
    print(
        "\nAMBER images are distributed separately by the benchmark authors.\n"
        f"Place them under: {p['amber_images']}"
    )


def install_pope_repo(root: Path, force: bool) -> None:
    p = layout_paths(root)
    clone_repo(POPE_REPO, p["pope_repo"], force=force)
    official_annotations = p["pope_repo"] / "output" / "coco"
    if official_annotations.is_dir():
        replace_with_symlink(
            p["pope_annotations"],
            official_annotations,
            force=force,
        )
    else:
        print(
            "The cloned POPE repository does not contain output/coco.\n"
            f"Place the three COCO POPE split files under: {p['pope_annotations']}"
        )


def install_chair_resources(root: Path, cache: Path, force: bool) -> None:
    p = layout_paths(root)
    archive = download_file(
        CHAIR_SYNONYMS_URL,
        cache / "chair_synonyms.txt",
        force=force,
    )
    p["chair_synonyms"].parent.mkdir(parents=True, exist_ok=True)
    if not p["chair_synonyms"].exists() or force:
        shutil.copy2(archive, p["chair_synonyms"])
    print(f"Installed CHAIR synonyms: {p['chair_synonyms']}")



def _download_gdrive(file_id: str, destination: Path, force: bool = False) -> Path:
    """Download one public Google Drive file with gdown."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        print(f"Using existing download: {destination}")
        return destination
    if destination.exists():
        destination.unlink()

    try:
        import gdown
    except ImportError as exc:
        raise ImportError(
            "gdown is required for Google Drive benchmark downloads. "
            "Install it with `pip install gdown`."
        ) from exc

    print(f"Downloading Google Drive file {file_id} -> {destination}")
    result = gdown.download(
        id=file_id,
        output=str(destination),
        quiet=False,
    )
    if result is None or not destination.exists():
        raise RuntimeError(
            f"Google Drive download failed for file id {file_id}. "
            "The upstream link may have changed or hit a Drive quota."
        )
    return destination


def _hf_download(
    repo_id: str,
    filename: str,
    cache: Path,
    *,
    repo_type: str = "dataset",
) -> Path:
    """Download a file through huggingface_hub and return its local path."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required for benchmark downloads."
        ) from exc

    print(f"Downloading Hugging Face file: {repo_id}/{filename}")
    local = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type=repo_type,
        cache_dir=str(cache / "huggingface"),
    )
    return Path(local)


def _copy_image_files(source_root: Path, destination: Path) -> int:
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [
        path
        for path in source_root.rglob("*")
        if path.is_file() and path.suffix.lower() in image_suffixes
    ]
    if not images:
        raise RuntimeError(f"No image files found under extracted archive: {source_root}")

    destination.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    for source in images:
        if source.name in seen:
            raise RuntimeError(
                f"Duplicate image basename while materializing benchmark: {source.name}"
            )
        seen.add(source.name)
        shutil.copy2(source, destination / source.name)
    return len(images)


def install_amber_images(root: Path, cache: Path, force: bool) -> None:
    p = layout_paths(root)
    destination = p["amber_images"]
    if nonempty_dir(destination) and not force:
        print(f"Using existing AMBER images: {destination}")
        return

    archive = _download_gdrive(
        AMBER_IMAGES_GDRIVE_ID,
        cache / "AMBER.zip",
        force=force,
    )
    if destination.exists() and force:
        shutil.rmtree(destination)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        extract_zip(archive, tmp_path)
        count = _copy_image_files(tmp_path, destination)
    print(f"Installed AMBER images: {destination} ({count} images)")


def _find_mme_content_root(extracted_root: Path) -> Path:
    """Find the directory that directly contains the 14 MME category folders."""
    best_dir: Path | None = None
    best_score = -1
    candidates = [extracted_root] + [
        path for path in extracted_root.rglob("*") if path.is_dir()
    ]
    for candidate in candidates:
        try:
            child_dirs = {item.name for item in candidate.iterdir() if item.is_dir()}
        except OSError:
            continue
        score = len(child_dirs & MME_CATEGORIES)
        if score > best_score:
            best_dir = candidate
            best_score = score
    if best_dir is None or best_score == 0:
        raise RuntimeError(
            "Could not find MME category directories in downloaded archive."
        )
    return best_dir


def _same_file(a: Path, b: Path) -> bool:
    if not a.is_file() or not b.is_file():
        return False
    if a.stat().st_size != b.stat().st_size:
        return False
    chunk_size = 1024 * 1024
    with a.open("rb") as left, b.open("rb") as right:
        while True:
            left_chunk = left.read(chunk_size)
            right_chunk = right.read(chunk_size)
            if left_chunk != right_chunk:
                return False
            if not left_chunk:
                return True


def _flatten_mme_subdir(source: Path, category_dir: Path) -> int:
    """Move files from one official MME nested folder into its category root."""
    if not source.is_dir():
        return 0

    files = sorted(path for path in source.rglob("*") if path.is_file())
    moved = 0
    for item in files:
        target = category_dir / item.name
        if target.exists():
            if _same_file(item, target):
                item.unlink()
                continue
            raise RuntimeError(
                "Cannot flatten MME because two different files would share the "
                f"same destination: {item} -> {target}"
            )
        shutil.move(str(item), str(target))
        moved += 1

    # The official nested folders should now contain no files. Remove them,
    # including any empty intermediate directories.
    remaining_files = [path for path in source.rglob("*") if path.is_file()]
    if remaining_files:
        raise RuntimeError(
            f"MME normalization left files under {source}: {remaining_files[:3]}"
        )
    shutil.rmtree(source)
    return moved


def normalise_mme_layout(mme_root: Path) -> None:
    """Convert MME to one consistent category/{image,txt} layout.

    Some official MME categories are distributed as:

        category/images/*
        category/questions_answers_YN/*

    while others already store images and question/answer text files directly
    in the category directory. CaL-VCD standardizes both forms to:

        category/<image files>
        category/<question-answer .txt files>

    This keeps all 14 categories visually and programmatically consistent.
    """
    if not mme_root.is_dir():
        raise FileNotFoundError(f"MME root not found: {mme_root}")

    before_txt = count_files(mme_root, [".txt"])
    before_images = count_files(
        mme_root, [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    )

    changed_categories: list[str] = []
    moved_files = 0
    for category in sorted(MME_CATEGORIES):
        category_dir = mme_root / category
        if not category_dir.is_dir():
            continue

        changed = False
        for nested_name in ("images", "questions_answers_YN"):
            nested = category_dir / nested_name
            if nested.is_dir():
                moved_files += _flatten_mme_subdir(nested, category_dir)
                changed = True
        if changed:
            changed_categories.append(category)

    after_txt = count_files(mme_root, [".txt"])
    after_images = count_files(
        mme_root, [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    )
    if (before_txt, before_images) != (after_txt, after_images):
        raise RuntimeError(
            "MME normalization changed the number of benchmark files: "
            f"before={before_txt} txt/{before_images} images, "
            f"after={after_txt} txt/{after_images} images"
        )

    if changed_categories:
        print(
            "Normalized MME category layout: "
            + ", ".join(changed_categories)
            + f" ({moved_files} files moved)"
        )
    else:
        print("MME category layout already normalized.")


def install_mme(root: Path, cache: Path, force: bool) -> None:
    p = layout_paths(root)
    destination = p["mme"]
    if nonempty_dir(destination) and not force:
        normalise_mme_layout(destination)
        print(f"Using existing MME installation: {destination}")
        return

    archive = _hf_download(
        MME_HF_REPO,
        MME_HF_FILENAME,
        cache,
        repo_type="dataset",
    )

    if destination.exists() and force:
        shutil.rmtree(destination)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        extract_zip(archive, tmp_path)
        source = _find_mme_content_root(tmp_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination)

    normalise_mme_layout(destination)
    print(f"Installed MME: {destination}")


def install_mmhal(root: Path, cache: Path, force: bool) -> None:
    p = layout_paths(root)
    destination = p["mmhal_file"]
    if destination.is_file() and not force:
        print(f"Using existing MMHal-Bench file: {destination}")
        return

    cached = _download_gdrive(
        MMHAL_GDRIVE_ID,
        cache / "mmhal-bench_with_image.jsonl",
        force=force,
    )
    ok, detail = valid_json_or_jsonl(cached)
    if not ok:
        raise RuntimeError(f"Downloaded MMHal-Bench file is invalid: {detail}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached, destination)
    print(f"Installed MMHal-Bench: {destination}")


def _normalise_json_value(value):
    """Convert common dataset scalar/container values to JSON-safe Python values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _normalise_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalise_json_value(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def install_mmstar(root: Path, cache: Path, force: bool) -> None:
    p = layout_paths(root)
    annotation_file = p["mmstar_file"]
    image_dir = p["mmstar_images"]

    if annotation_file.is_file() and nonempty_dir(image_dir) and not force:
        print(
            f"Using existing MMStar installation: "
            f"{annotation_file} and {image_dir}"
        )
        return

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "The `datasets` package is required to materialize MMStar."
        ) from exc

    print(f"Loading Hugging Face dataset: {MMSTAR_HF_DATASET} (val)")
    dataset = load_dataset(
        MMSTAR_HF_DATASET,
        split="val",
        cache_dir=str(cache / "hf_datasets"),
    )

    if annotation_file.exists() and force:
        annotation_file.unlink()
    if image_dir.exists() and force:
        shutil.rmtree(image_dir)

    annotation_file.parent.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    with annotation_file.open("w", encoding="utf-8") as handle:
        for position, row in enumerate(dataset):
            image = row.get("image")
            if image is None or not hasattr(image, "convert"):
                raise RuntimeError(
                    f"MMStar row {position} did not contain a decoded PIL image."
                )

            image_name = f"mmstar_{position:04d}.jpg"
            image.convert("RGB").save(image_dir / image_name, quality=95)

            output = {
                "index": int(row.get("index", position)),
                "question": row.get("question"),
                "image": image_name,
                "answer": row.get("answer"),
                "category": row.get("category"),
                "l2_category": row.get("l2_category"),
                "meta_info": _normalise_json_value(row.get("meta_info")),
            }
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")

    print(
        f"Installed MMStar: {len(dataset)} rows, "
        f"annotations={annotation_file}, images={image_dir}"
    )


def print_manual_guidance(root: Path, targets: Iterable[str]) -> None:
    p = layout_paths(root)
    for target in targets:
        if target == "amber_images":
            print(
                "\nAMBER images\n"
                "  Download using the image link in the official AMBER README.\n"
                f"  Destination: {p['amber_images']}"
            )
        elif target == "mme":
            print(
                "\nMME\n"
                "  Obtain MME_Benchmark_release_version using the official "
                "benchmark instructions.\n"
                f"  Destination: {p['mme']}"
            )
        elif target == "mmhal":
            print(
                "\nMMHal-Bench\n"
                "  Obtain or materialize the 96-example benchmark JSON/JSONL.\n"
                f"  Expected file: {p['mmhal_file']}"
            )
        elif target == "mmstar":
            print(
                "\nMMStar\n"
                "  Download the official Hugging Face dataset and materialize "
                "its images and rows.\n"
                f"  Annotation file: {p['mmstar_file']}\n"
                f"  Images: {p['mmstar_images']}"
            )


DOWNLOAD_TARGETS = {
    "coco2014",
    "coco2017",
    "aokvqa",
    "amber_repo",
    "amber_images",
    "pope_repo",
    "chair_resources",
    "mme",
    "mmhal",
    "mmstar",
    "all_safe",
    "all",
}


def download_targets(
    root: Path,
    cache: Path,
    targets: Sequence[str],
    force: bool,
) -> None:
    requested = set(targets)

    safe_targets = {
        "coco2014",
        "coco2017",
        "aokvqa",
        "amber_repo",
        "pope_repo",
        "chair_resources",
    }
    full_targets = safe_targets | {
        "amber_images",
        "mme",
        "mmhal",
        "mmstar",
    }

    if "all" in requested:
        selected = full_targets
    elif "all_safe" in requested:
        selected = (requested - {"all_safe"}) | safe_targets
    else:
        selected = requested

    unknown = sorted(selected - (DOWNLOAD_TARGETS - {"all", "all_safe"}))
    if unknown:
        raise ValueError(f"Unknown download targets: {unknown}")

    init_layout(root)
    cache.mkdir(parents=True, exist_ok=True)

    if "coco2014" in selected:
        install_coco(root, "2014", cache, force)
    if "coco2017" in selected:
        install_coco(root, "2017", cache, force)
    if "aokvqa" in selected:
        install_aokvqa(root, cache, force)
    if "amber_repo" in selected:
        install_amber_repo(root, force)
    if "amber_images" in selected:
        install_amber_images(root, cache, force)
    if "pope_repo" in selected:
        install_pope_repo(root, force)
    if "chair_resources" in selected:
        install_chair_resources(root, cache, force)
    if "mme" in selected:
        install_mme(root, cache, force)
    if "mmhal" in selected:
        install_mmhal(root, cache, force)
    if "mmstar" in selected:
        install_mmstar(root, cache, force)

    if "all_safe" in requested and "all" not in requested:
        print_manual_guidance(root, ["amber_images", "mme", "mmhal", "mmstar"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and validate the CaL-VCD benchmark installation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=(
            "Benchmark root. If omitted, uses <CaL-VCD>/data/benchmarks. "
            "Relative paths are resolved from the directory containing this script."
        ),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache" / "cal_vcd" / "downloads",
        help="Archive download cache.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init", help="Create the standard directory layout.")

    check = subparsers.add_parser("check", help="Validate benchmark resources.")
    check.add_argument(
        "benchmarks",
        nargs="*",
        default=["all"],
        help="Benchmark names, or all.",
    )
    check.add_argument(
        "--strict",
        action="store_true",
        help="Return a nonzero status when required resources are missing.",
    )

    download = subparsers.add_parser(
        "download",
        help=(
            "Download benchmark resources. Use `all` for the complete supported "
            "installation or `all_safe` for the original conservative subset."
        ),
    )
    download.add_argument(
        "targets",
        nargs="+",
        choices=sorted(DOWNLOAD_TARGETS),
    )
    download.add_argument(
        "--force",
        action="store_true",
        help="Replace existing downloaded resources.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = expand_path(args.root, relative_to=PROJECT_ROOT)

    if args.command == "init":
        init_layout(root)
        return 0

    if args.command == "download":
        download_targets(
            root=root,
            cache=expand_path(args.cache),
            targets=args.targets,
            force=args.force,
        )
        return 0

    requested = set(args.benchmarks)
    if "all" in requested:
        requested = set(CHECKERS)
    unknown = sorted(requested - set(CHECKERS))
    if unknown:
        raise ValueError(
            f"Unknown benchmarks {unknown}; choose from {sorted(CHECKERS)}"
        )

    paths = layout_paths(root)
    results = [CHECKERS[name](paths) for name in sorted(requested)]
    for result in results:
        print_result(result)

    ok = all(result.ok for result in results)
    print(
        f"\nOverall status: {'READY' if ok else 'INCOMPLETE'}\n"
        f"Benchmark root: {root}"
    )
    return 0 if ok or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
