#!/bin/bash
# Feed the run matrix to Slurm in chunks. Hopper's gpu QOS allows 40 queued
# jobs per user (MaxSubmitPU) and every array task counts, so the full array
# can't go in at once. Run on a login node inside tmux:
#
#   MAIL=you@gmu.edu bash evaluation/rerun/hopper/submit_chunks.sh
#
# The next chunk goes in once CONC or fewer of your runs remain, which stays
# under the limit (CONC + CHUNK <= 40) without an idle gap between chunks.
# Each chunk mails only on failure; one END mail comes when everything is done.
cd "$(dirname "$0")/../../.."
LAST=${LAST:-$(( $(wc -l < evaluation/rerun/matrix.csv) - 2 ))}
CHUNK=${CHUNK:-32}; CONC=${CONC:-8}; MAIL=${MAIL:?set MAIL=your address}
mine() { squeue -h -r -u "$USER" -n ib-rerun | wc -l; }
for start in $(seq 0 "$CHUNK" "$LAST"); do
  end=$(( start + CHUNK - 1 )); [ "$end" -gt "$LAST" ] && end=$LAST
  while [ "$(mine)" -gt "$CONC" ]; do sleep 300; done
  until sbatch --array="$start-$end%$CONC" --mail-type=FAIL --mail-user="$MAIL" \
        evaluation/rerun/hopper/run_array.slurm; do sleep 300; done
  echo "$(date)  submitted $start-$end"
  sleep 60
done
while [ "$(mine)" -gt 0 ]; do sleep 300; done
sbatch --partition=normal --time=00:01:00 --job-name=rerun-done \
       --mail-type=END --mail-user="$MAIL" --wrap="true"
echo "$(date)  all runs finished"
