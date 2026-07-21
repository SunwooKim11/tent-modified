#!/bin/bash
set -e

# Install uv if not present
if ! command -v uv &> /dev/null; then
    echo "[1/4] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Create venv and install dependencies
echo "[2/4] Creating venv and installing dependencies..."
uv venv --python python3.9
uv pip install torch torchvision
uv pip install -r requirements.txt

# Patch robustbench's download_gdrive to use gdown
# (all robustbench releases use a broken Google Drive download method)
echo "[3/4] Patching robustbench download_gdrive..."
UTILS_PATH=$(uv run python -c "import robustbench.utils; print(robustbench.utils.__file__)")

python3 - "$UTILS_PATH" <<'EOF'
import sys
import re

path = sys.argv[1]
with open(path, 'r') as f:
    content = f.read()

old = r"""def download_gdrive\(gdrive_id, fname_save\):.*?session\.close\(\)
    print\('Download finished.*?\)\)"""

new_func = '''def download_gdrive(gdrive_id, fname_save):
    import gdown
    print('Download started: path={} (gdrive_id={})'.format(fname_save, gdrive_id))
    gdown.download(id=gdrive_id, output=str(fname_save), quiet=False)
    print('Download finished: path={} (gdrive_id={})'.format(fname_save, gdrive_id))'''

patched = re.sub(old, new_func, content, flags=re.DOTALL)

if patched == content:
    print("  Already patched or pattern not found, skipping.")
else:
    with open(path, 'w') as f:
        f.write(patched)
    print("  Patched successfully.")
EOF

echo "[4/4] Setup complete. Run with:"
echo "  source .venv/bin/activate"
echo "  python cifar10c.py --cfg cfgs/source.yaml"
