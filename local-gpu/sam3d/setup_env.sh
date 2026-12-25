#!/usr/bin/env bash
# SAM 3D Objects environment inside WSL2 Ubuntu (no sudo).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
R="$HOME/sam3d"; mkdir -p "$R"/{repos,cache,ckpt}; cd "$R"
export UV_CACHE_DIR="$R/cache/uv" UV_PYTHON_INSTALL_DIR="$R/python" UV_LINK_MODE=hardlink
export PATH="$R/bin:$PATH"
export UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=4
uv() { local i; for i in 1 2 3 4 5; do command uv "$@" && return 0; echo "uv failed, try $i"; sleep 5; done; return 1; }
[ -x "$R/bin/uv" ] || { python3 -m venv --without-pip "$R/boot" 2>/dev/null || true
  mkdir -p "$R/bin" "$R/uvdl"
  curl -fsSL -o "$R/uvdl/uv.tar.gz" https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz
  tar -xzf "$R/uvdl/uv.tar.gz" -C "$R/uvdl"; cp "$R"/uvdl/uv-*/uv "$R/bin/uv"; }
uv --version
[ -d repos/sam-3d-objects ] || git clone --depth 1 https://github.com/facebookresearch/sam-3d-objects repos/sam-3d-objects
REPO="$R/repos/sam-3d-objects"; git -C "$REPO" rev-parse --short HEAD
PY="$R/env/bin/python"
[ -x "$PY" ] || uv venv --python 3.11 "$R/env"
# Which versions depends on the graphics card, see ../gpu_config.py
cfg() { "$PY" -B "$HERE/../gpu_config.py" --get "$1"; }
TORCH=$(cfg torch_wsl); VISION=$(cfg vision_wsl); CU=$(cfg cuda_wsl); KAOLIN=$(cfg kaolin); SPCONV=$(cfg spconv)
export TORCH VISION SPCONV
echo "For this graphics card: torch $TORCH $CU, kaolin $KAOLIN, $SPCONV"
uv pip install --python "$PY" torch==$TORCH torchvision==$VISION --index-url https://download.pytorch.org/whl/$CU
"$PY" - "$REPO/requirements.txt" "$R/req.txt" <<'P'
import os,re,sys
SKIP=set("""bpy sagemaker auto_gptq bitsandbytes jupyter wandb librosa mosaicml-streaming pymongo flask werkzeug polyscope
pdoc3 black flake8 usort autoflake conda-pack hdfs nvidia-pyindex nvidia-cuda-nvcc-cu12 pip-system-certs cuda-python torchaudio
sentence-transformers optimum peft xformers decord av panda3d-gltf tensorboard fastavro crcmod httplib2 pydot openexr imath gdown
pytest fqdn isoduration jsonpointer uri-template webcolors objsize pysocks dataclasses tomli exceptiongroup async-timeout
python-pycg pyrender jsonpickle deprecation colorama ftfy randomname fasteners pycocotools hydra-submitit-launcher""".split())
r=[l.strip() for l in open(sys.argv[1])]
r=[l for l in r if l and l[0]!='#' and re.split(r'[=<>@ \[]',l)[0].strip().lower() not in SKIP]
r=[l.replace("spconv-cu121",os.environ["SPCONV"]) for l in r]
r+=["trimesh","plyfile","imageio","plotly","seaborn","safetensors","huggingface_hub<1.0","omegaconf","scipy","matplotlib","pyvista",
    "numpy<2","setuptools<70","wheel","torch=="+os.environ["TORCH"],"torchvision=="+os.environ["VISION"],"fast-simplification","dill"]
open(sys.argv[2],'w').write("\n".join(r)+"\n")
P
uv pip install --python "$PY" -r "$R/req.txt"
uv pip install --python "$PY" https://github.com/MiroPsota/torch_packages_builder/releases/download/pytorch3d-0.7.8/pytorch3d-0.7.8+pt${TORCH}${CU}-cp311-cp311-linux_x86_64.whl
uv pip install --python "$PY" kaolin==$KAOLIN --find-links https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-${TORCH}_$CU.html
BUILD_NO_CUDA=1 uv pip install --python "$PY" --no-build-isolation "gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7"
uv pip install --python "$PY" --no-deps -e "$REPO"
(cd "$REPO" && "$PY" patching/hydra)
cd /tmp && LIDRA_SKIP_INIT=true "$PY" -c "
import torch, sam3d_objects
from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap
import pytorch3d.transforms, kaolin, spconv.pytorch, open3d, moge, utils3d
print('imports ok, torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'bf16', torch.cuda.is_bf16_supported())"
echo SETUP_DONE
