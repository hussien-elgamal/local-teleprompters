#!/usr/bin/env bash
set -euo pipefail

echo "=== NeMo STT Server - Mac Installation ==="

# Check Python version
python3 -c "import sys; assert sys.version_info >= (3, 10), 'Python 3.10+ required'" 2>/dev/null || {
    echo "ERROR: Python 3.10+ is required"
    exit 1
}

# Create venv if not already in one
if [ -z "${VIRTUAL_ENV:-}" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
    source .venv/bin/activate
    echo "Activated .venv"
else
    echo "Using existing virtualenv: $VIRTUAL_ENV"
fi

# Upgrade pip
pip install --upgrade pip

# Install PyTorch (CPU/MPS)
echo "Installing PyTorch..."
pip install torch torchaudio

# Install server dependencies
echo "Installing server dependencies..."
pip install -r requirements.txt

# Install NeMo toolkit with ASR support.
#
# The model is a prompted RNNT (EncDecRNNTBPEModelWithPrompt). That class is on
# NeMo's main branch but not in a tagged nemo-toolkit release yet, so we install
# from main. Override NEMO_REPO / NEMO_BRANCH to pin a release once it ships.
echo "Installing NeMo toolkit..."

NEMO_REPO="${NEMO_REPO:-https://github.com/NVIDIA/NeMo.git}"
NEMO_BRANCH="${NEMO_BRANCH:-main}"

NEMO_TMP=$(mktemp -d)
git clone --depth 1 --branch "$NEMO_BRANCH" "$NEMO_REPO" "$NEMO_TMP/NeMo"
cd "$NEMO_TMP/NeMo"

# triton doesn't build on Mac; strip it from the requirements first.
find . -name "*.txt" -path "*/requirements/*" -exec sed -i '' '/triton/d' {} + 2>/dev/null || true
sed -i '' '/triton/d' requirements.txt 2>/dev/null || true
find . -maxdepth 1 \( -name "setup.cfg" -o -name "pyproject.toml" \) -exec sed -i '' '/triton/d' {} + 2>/dev/null || true

pip install ".[asr]"
cd - > /dev/null
rm -rf "$NEMO_TMP"
echo "NeMo installed"

# Install Hugging Face hub for model download
pip install huggingface_hub

echo ""
echo "=== Installation complete ==="
echo ""
echo "Set this env var before running:"
echo "  export PYTORCH_ENABLE_MPS_FALLBACK=1"
echo ""
echo "Start the server:"
echo "  python server.py"
