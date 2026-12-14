#!/bin/bash
# SatlasPretrain co-location audit (R2#3) on Hopper. CPU only.
#
#   cd /path/to/infra-bench-cls && sbatch evaluation/analysis/satlas_colocation/run_hopper.sbatch
#
# Streams the 119 GB static-labels tar from S3 and keeps only the vector.json
# labels for four categories, so scratch only holds a few hundred MB of
# parquet. Safe to resubmit: extraction resumes from the byte offset in
# $LABELS/state.json and the split fetch skips files it already has.
#
# EDIT the two lines marked EDIT before submitting (partition/account and the
# Python environment); everything else is generic Slurm.

#SBATCH --job-name=satlas-coloc
#SBATCH --partition=normal          # EDIT: your CPU partition (and add --account if Hopper needs one)
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=satlas-coloc-%j.out

set -euo pipefail
module load python 2>/dev/null || true   # EDIT: or activate the venv/conda env with pandas, pyarrow, shapely>=2, numpy

LABELS=${LABELS:-${SCRATCH:-$PWD}/satlas_colocation}
RESULTS=evaluation/analysis/satlas_colocation/results
mkdir -p "$LABELS"

python evaluation/analysis/satlas_colocation/fetch_splits.py --out "$LABELS"
python evaluation/analysis/satlas_colocation/extract_labels.py --out "$LABELS" --chunk 20000
python evaluation/analysis/satlas_colocation/colocate.py --labels "$LABELS" --out "$RESULTS" \
    --note "Full SatlasPretrain static labels (S3 satlas-dataset-v1-labels-static.tar), run $(date -u +%F)."
