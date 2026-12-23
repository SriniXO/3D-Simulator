#!/usr/bin/env bash
# run a script from this folder in the SAM 3D environment: wsl.sh <script.py> [args]
cd "$(dirname "$0")"; export LIDRA_SKIP_INIT=true TORCH_HOME="$HOME/sam3d/cache/torch" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$TORCH_HOME/hub/facebookresearch_dinov2_main"
exec "$HOME/sam3d/env/bin/python" "$@"
