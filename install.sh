#!/usr/bin/env bash
# Set up FusionKey: Python env, the RVM model, and the OBS source plugin.
#
#   ./install.sh               set up everything
#   ./install.sh --uninstall   remove the OBS plugin and the `fusionkey` launcher
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_DIR="$HOME/.config/obs-studio/plugins/fusionkey"
LAUNCHER="$HOME/.local/bin/fusionkey"
MODEL_URL="https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx"
MODEL_SHA256="88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828"

say() { printf '\033[1;32m==>\033[0m %s\n' "$*"; }

if [[ "${1:-}" == "--uninstall" ]]; then
    rm -rf "$PLUGIN_DIR"
    [[ -L "$LAUNCHER" ]] && rm -f "$LAUNCHER"
    say "Removed the OBS plugin and launcher. The repo and its .venv are untouched."
    exit 0
fi

for tool in uv ffmpeg gcc git obs; do
    command -v "$tool" >/dev/null || { echo "$tool is required" >&2; exit 1; }
done

say "Python environment (PyTorch CUDA + ONNX Runtime GPU; a few GB the first time)"
(cd "$ROOT" && uv sync -q)

MODEL="$ROOT/models/rvm_mobilenetv3_fp32.onnx"
if [[ ! -f "$MODEL" ]] || ! echo "$MODEL_SHA256  $MODEL" | sha256sum -c --status; then
    say "Downloading the RVM model (15 MB)"
    mkdir -p "$ROOT/models"
    curl -fsSL -o "$MODEL.part" "$MODEL_URL"
    echo "$MODEL_SHA256  $MODEL.part" | sha256sum -c --status || { echo "model checksum mismatch" >&2; exit 1; }
    mv "$MODEL.part" "$MODEL"
fi

say "Building the OBS source plugin"
"$ROOT/obs-plugin/build.sh"

mkdir -p "$(dirname "$LAUNCHER")"
ln -sfn "$ROOT/.venv/bin/fusionkey" "$LAUNCHER"
say "Launcher: $LAUNCHER"

cat <<EOF

Done. To use it:
  1. Restart OBS so it loads the plugin.
  2. In your scene, hide or remove the plain camera source (the keyer needs the camera).
  3. Add a source: "FusionKey (AI green screen)".
  4. Run:  fusionkey            (or: fusionkey --device /dev/video2)
EOF
