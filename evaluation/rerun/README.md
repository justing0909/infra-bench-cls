# Revision rerun

Replaces the per-model Colab notebooks for the revision. Spec and reasoning:
`evaluation/analysis/protocol_matrix.md` and `model_inputs.md`.

| File | What it does |
|---|---|
| `inputs.py` | tile → each model's input, native and RGB tracks, with the three preprocessing fixes |
| `data.py` | 11-class scheme, `main` and `hemisphere` split designs, label-fraction subsamples, Dataset |
| `models.py` | the six foundation models and Isaac's four baselines behind one interface |
| `train.py` | one run (LP or FT), resumable; writes `metrics.json` and per-tile `predictions_*.csv` |
| `matrix.py` | writes the run matrix (`matrix.csv`) the Slurm array reads |
| `hopper/` | env setup, data packing, the Slurm array script |

## On Hopper, in order

1. **Local, once the overnight scene/band job has finished:** pack the data.
   `python -m evaluation.rerun.hopper.pack_data --out infrabench_rerun_data.tar`
2. **Hopper login node:** clone the repo, unpack the tar into it, set up the env
   (downloads and caches every model's weights; needs internet).
   ```
   git clone https://github.com/justing0909/infra-bench-cls.git && cd infra-bench-cls
   tar xf ~/infrabench_rerun_data.tar
   export HF_TOKEN=hf_...   # DINOv3 is gated: accept its licence on Hugging Face first
   bash evaluation/rerun/hopper/setup_env.sh
   ```
3. **Smoke test** one run per model family (2 epochs, 64 tiles): catches import,
   memory and data errors in minutes, and the logs give per-epoch times.
   ```
   module load gnu10/10.3.0-ya miniconda3/22.11.1-gy
   eval "$(conda shell.bash hook)"
   conda activate /home/$USER/envs/infrabench_rerun
   python -m evaluation.rerun.matrix --out evaluation/rerun/matrix.csv
   mkdir -p logs   # Slurm opens the log file before the job's own mkdir runs
   SMOKE=1 sbatch --array=$(python -m evaluation.rerun.matrix --smoke-indices) evaluation/rerun/hopper/run_array.slurm
   ```
4. **Size the matrix** from the smoke-test epoch times, trim with `matrix.py` flags
   (e.g. `--fraction-modes ft`), then submit:
   `sbatch --array=0-N%8 evaluation/rerun/hopper/run_array.slurm` — but Hopper's gpu QOS
   allows only 40 queued jobs per user, so for more than 40 runs feed them in chunks
   from tmux: `MAIL=you@gmu.edu bash evaluation/rerun/hopper/submit_chunks.sh`

**Pulling updates on Hopper:** with the conda env active, `git pull` fails with an
OpenSSL "symbol lookup error" (the env's libraries clash with system git). Use
`env -u LD_LIBRARY_PATH git pull`.

Results land in `/scratch/$USER/infrabench_rerun/runs/<run>/` and the small files
are copied to `/home/$USER/infrabench_rerun_results/` (scratch purges after 90 days).
Resubmitting an array skips finished runs and resumes unfinished ones.

## Tested locally (CPU, 2026-12-13)

Inputs and data: 20 unit tests. Training: ResNet-50 (scratch and ImageNet) and
ViT-L (scratch), LP and FT, native and RGB, on a 40-tile sample covering all 11
classes. The foundation-model wrappers need their packages and weights, so they
are first exercised by the Hopper smoke test.
