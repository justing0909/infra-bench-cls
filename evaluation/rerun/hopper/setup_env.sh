#!/bin/bash
# One-time setup on a Hopper LOGIN node (needs internet): conda env in /home,
# every pretrained model's weights cached, CROMA code and weights downloaded.
#
#   cd /path/to/infra-bench-cls && bash evaluation/rerun/hopper/setup_env.sh
#
# Follows the NAIP project's Hopper notes: the default `module load python`
# segfaults on the AMD nodes, so conda from miniconda3/22.11.1-gy (needs
# gnu10/10.3.0-ya first); env and caches in /home (backed up, not purged);
# torch built for cu121, the last CUDA build line before torch 2.6.
set -euo pipefail
ENV_DIR=${RERUN_ENV:-/home/$USER/envs/infrabench_rerun}
CACHE=${RERUN_CACHE:-/home/$USER/.cache/infrabench_rerun}
mkdir -p "$CACHE"

module load gnu10/10.3.0-ya miniconda3/22.11.1-gy
eval "$(conda shell.bash hook)"
export CONDA_PKGS_DIRS="$CACHE/conda_pkgs"     # own cache: shared scratch caches get purged
if [ ! -x "$ENV_DIR/bin/python" ]; then
    rm -rf "$ENV_DIR"
    conda create -y -q -p "$ENV_DIR" python=3.11 pip
fi
conda activate "$ENV_DIR"
pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -q "transformers==4.57.6" timm einops pandas pyarrow scikit-learn \
    satlaspretrain_models terratorch olmoearth_pretrain_minimal

# CROMA ships as a single file plus weights
mkdir -p "$CACHE/croma"
curl -sfL -o "$CACHE/croma/use_croma.py" https://raw.githubusercontent.com/antofuller/CROMA/main/use_croma.py
[ -f "$CACHE/croma/CROMA_base.pt" ] || curl -sfL -o "$CACHE/croma/CROMA_base.pt" \
    https://huggingface.co/antofuller/CROMA/resolve/main/CROMA_base.pt

# cache every model's weights now, so compute nodes never need to download
export HF_HOME="$CACHE/hf" TORCH_HOME="$CACHE/torch" PYTHONPATH="$CACHE/croma:$PWD" CROMA_WEIGHTS="$CACHE/croma/CROMA_base.pt"
python - <<'EOF'
import os
from evaluation.rerun.models import build_model
for name in ["satlas_s2", "satlas_s1", "prithvi", "olmoearth", "dinov3", "vitl_imagenet", "rn50_imagenet"]:
    build_model(name, "native" if name != "vitl_imagenet" else "rgb", 11)
    print("cached", name, flush=True)
build_model("croma", "native", 11, croma_weights=os.environ["CROMA_WEIGHTS"])
print("cached croma")
EOF
echo "env ready: $ENV_DIR   caches: $CACHE"
