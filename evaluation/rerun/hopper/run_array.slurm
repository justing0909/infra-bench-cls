#!/bin/bash
# One row of evaluation/rerun/matrix.csv per array task.
#
#   python -m evaluation.rerun.matrix --out evaluation/rerun/matrix.csv
#   sbatch --array=0-N%8 evaluation/rerun/hopper/run_array.slurm            # N = rows - 1
#   SMOKE=1 sbatch --array=0-3 evaluation/rerun/hopper/run_array.slurm      # 2 epochs, 64 tiles
#
# Every run is resumable (checkpoint each epoch); resubmitting the same array
# skips finished runs. Results: $RESULTS/<run name>/{metrics.json,predictions_*.csv}.
# Jobs charge the default account (eoughton) unless --account is given.
#SBATCH --job-name=ib-rerun
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
ENV_DIR=${RERUN_ENV:-/home/$USER/envs/infrabench_rerun}
CACHE=${RERUN_CACHE:-/home/$USER/.cache/infrabench_rerun}
RESULTS=${RERUN_RESULTS:-/scratch/$USER/infrabench_rerun/runs}
KEEP=${RERUN_KEEP:-/home/$USER/infrabench_rerun_results}     # scratch purges after 90 days
mkdir -p logs "$RESULTS" "$KEEP"
# DataLoader workers' temp files on node-local disk: on the NFS home they can't
# be deleted while open, which prints a harmless but noisy OSError at exit
export TMPDIR="/tmp/${USER}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT

module load gnu10/10.3.0-ya miniconda3/22.11.1-gy
eval "$(conda shell.bash hook)"
conda activate "$ENV_DIR"
export HF_HOME="$CACHE/hf" TORCH_HOME="$CACHE/torch" PYTHONPATH="$CACHE/croma:$PWD" HF_HUB_OFFLINE=1

ROW=$(python - <<EOF
import pandas as pd
r = pd.read_csv("evaluation/rerun/matrix.csv").iloc[$SLURM_ARRAY_TASK_ID]
print(f"--model {r.model} --track {r.track} --mode {r['mode']} --design {r.design} "
      f"--fraction {r.fraction} --subsample-seed {r.subsample_seed} --seed {r.seed}")
EOF
)
EXTRA=""
[ "${SMOKE:-0}" = "1" ] && EXTRA="--epochs 2 --limit 64" && RESULTS="$RESULTS/smoke" && KEEP="$KEEP/smoke"
echo "task $SLURM_ARRAY_TASK_ID on $(hostname): $ROW $EXTRA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python -m evaluation.rerun.train $ROW $EXTRA --out "$RESULTS" --workers 6 \
    --croma-weights "$CACHE/croma/CROMA_base.pt"

# keep the small outputs off scratch
for d in "$RESULTS"/*/; do
    [ -f "$d/metrics.json" ] || continue
    mkdir -p "$KEEP/$(basename "$d")"
    cp "$d"/metrics.json "$d"/predictions_*.csv "$KEEP/$(basename "$d")/" 2>/dev/null || true
done
