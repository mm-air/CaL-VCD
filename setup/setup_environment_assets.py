#!/usr/bin/env python
from __future__ import annotations

"""Install runtime NLP data and verify the CaL-VCD environment."""

import importlib
import sys
from typing import Iterable


NLTK_RESOURCES = (
    "punkt",
    "punkt_tab",
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
    "wordnet",
    "omw-1.4",
)

IMPORTS = (
    ("torch", "PyTorch"),
    ("torchvision", "torchvision"),
    ("transformers", "Transformers"),
    ("accelerate", "Accelerate"),
    ("datasets", "Datasets"),
    ("PIL", "Pillow"),
    ("cv2", "OpenCV"),
    ("numpy", "NumPy"),
    ("yaml", "PyYAML"),
    ("openpyxl", "openpyxl"),
    ("nltk", "NLTK"),
    ("spacy", "spaCy"),
    ("timm", "timm"),
    ("omegaconf", "OmegaConf"),
    ("iopath", "iopath"),
)


def install_nltk_resources(resources: Iterable[str]) -> bool:
    import nltk

    ok = True
    print("Installing/checking NLTK resources:")
    for resource in resources:
        try:
            installed = bool(nltk.download(resource, quiet=True))
        except Exception as exc:
            installed = False
            print(f"  ERROR   {resource}: {type(exc).__name__}: {exc}")
        else:
            print(f"  {'OK' if installed else 'FAILED':<7} {resource}")
        ok = ok and installed
    return ok


def check_imports() -> bool:
    ok = True
    print("\nChecking Python imports:")
    for module_name, display_name in IMPORTS:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "version unavailable")
            print(f"  OK      {display_name}: {version}")
        except Exception as exc:
            ok = False
            print(
                f"  FAILED  {display_name}: "
                f"{type(exc).__name__}: {exc}"
            )
    return ok


def check_spacy_model() -> bool:
    print("\nChecking spaCy model:")
    try:
        import spacy

        nlp = spacy.load("en_core_web_lg")
        print(
            "  OK      en_core_web_lg "
            f"(pipeline: {', '.join(nlp.pipe_names)})"
        )
        return True
    except Exception as exc:
        print(
            "  FAILED  en_core_web_lg: "
            f"{type(exc).__name__}: {exc}"
        )
        return False


def check_cuda() -> bool:
    print("\nChecking CUDA:")
    try:
        import torch

        print(f"  torch version: {torch.__version__}")
        print(f"  CUDA runtime reported by torch: {torch.version.cuda}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU count: {torch.cuda.device_count()}")
            for index in range(torch.cuda.device_count()):
                print(f"  GPU {index}: {torch.cuda.get_device_name(index)}")
            return True
        print(
            "  WARNING: Packages are installed, but no CUDA GPU is currently "
            "visible. This can be normal on a login node."
        )
        return True
    except Exception as exc:
        print(f"  FAILED: {type(exc).__name__}: {exc}")
        return False


def main() -> int:
    nltk_ok = install_nltk_resources(NLTK_RESOURCES)
    imports_ok = check_imports()
    spacy_ok = check_spacy_model()
    cuda_ok = check_cuda()

    ready = nltk_ok and imports_ok and spacy_ok and cuda_ok
    print(f"\nEnvironment status: {'READY' if ready else 'INCOMPLETE'}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
