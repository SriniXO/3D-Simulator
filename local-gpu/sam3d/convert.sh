P=~/sam3d/ckpt; cd "$(dirname "$0")"
[ -d ~/sam3d/env/lib/python3.11/site-packages/dill ] || ~/sam3d/bin/uv pip install --python ~/sam3d/env/bin/python dill
# DINOv2's code must be there before Python starts, or the first run can't find it
D=~/sam3d/cache/torch/hub/facebookresearch_dinov2_main
[ -d $D ] || git clone -q --depth 1 https://github.com/facebookresearch/dinov2 $D
bash wsl.sh convert.py $P/raw $P/parts "$@" 2>&1 | grep -v "INFO\|WARNING"; ls -la $P/parts; free -m | sed -n 2,3p
