#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

ENV_NAME="calvcd"
WITH_MINIGPT4=0

usage() {
    cat <<'EOF'
Usage:
  ./setup.sh [--with-minigpt4]

Sets up CaL-VCD by:
  1. Creating the calvcd Conda environment if needed.
  2. Activating it inside this setup script.
  3. Installing/checking runtime NLP assets.
  4. Downloading all supported benchmark data.
  5. Validating the benchmark installation.

Hugging Face models used by LLaVA-HF, InstructBLIP, and Qwen3-VL are not
pre-downloaded; Transformers downloads them automatically on first use.

Options:
  --with-minigpt4   Also install the external MiniGPT-4 repository, Vicuna-7B,
                    MiniGPT-4 checkpoint, and CaL-VCD MiniGPT-4 config.
  -h, --help        Show this help.

EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-minigpt4)
            WITH_MINIGPT4=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

for required in environment.yml setup/setup_environment_assets.py setup/setup_benchmarks.py; do
    if [[ ! -f "$PROJECT_ROOT/$required" ]]; then
        echo "ERROR: Missing required file: $PROJECT_ROOT/$required" >&2
        exit 1
    fi
done

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: Conda was not found in PATH." >&2
    echo "Install Miniforge/Conda first, then rerun ./setup.sh." >&2
    exit 1
fi

# Enable `conda activate` in this non-interactive Bash process.
eval "$(conda shell.bash hook)"

if conda env list | awk 'NF && $1 !~ /^#/ {print $1}' | grep -Fxq "$ENV_NAME"; then
    echo "Using existing Conda environment: $ENV_NAME"
else
    echo "Creating Conda environment: $ENV_NAME"
    conda env create -f "$PROJECT_ROOT/environment.yml"
fi

conda activate "$ENV_NAME"

echo
echo "=== Runtime assets ==="
python "$PROJECT_ROOT/setup/setup_environment_assets.py"

echo
echo "=== Benchmarks ==="
python "$PROJECT_ROOT/setup/setup_benchmarks.py" download all
python "$PROJECT_ROOT/setup/setup_benchmarks.py" check all --strict

if [[ "$WITH_MINIGPT4" -eq 1 ]]; then
    if [[ ! -f "$PROJECT_ROOT/setup_minigpt4.py" ]]; then
        echo "ERROR: --with-minigpt4 requested but setup_minigpt4.py is missing." >&2
        exit 1
    fi

    echo
    echo "=== MiniGPT-4 ==="
    python "$PROJECT_ROOT/setup/setup_minigpt4.py"
fi

echo
echo "============================================================"
echo "CaL-VCD setup complete."
echo
echo "LLaVA-HF, InstructBLIP, and Qwen3-VL will download their"
echo "Hugging Face model files automatically on first evaluation."
if [[ "$WITH_MINIGPT4" -eq 0 ]]; then
    echo
    echo "MiniGPT-4 was not installed. To include it, run:"
    echo "  ./setup.sh --with-minigpt4"
fi
echo
echo "This script activated '$ENV_NAME' only inside the setup process."
echo "For interactive use now run:"
echo "  conda activate $ENV_NAME"
echo "============================================================"
