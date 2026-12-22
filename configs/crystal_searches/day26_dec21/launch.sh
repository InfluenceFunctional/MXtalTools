#!/bin/bash
# day26_dec21: submit the whole battery as one dependency chain (README, Launch). Molecule build -> an 8-task test
# (job 0 of block 0) -> blocks 0..4. A failed step cancels the jobs that wait on it. Safe to run again once no job of
# the battery is queued or running: a finished build is left alone and finished tasks are skipped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
QUEUED=$(squeue -h -u "${USER}" -o %j)   # a failed squeue stops the script
if grep -q '^d26' <<< "${QUEUED}"; then
    echo "a day26 job is already queued or running; nothing submitted"; exit 1
fi
after() { sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:"$1" "${@:2}"; }
MOLS=$(sbatch --parsable mols.sbatch)
SMOKE=$(after "${MOLS}" --array=0 submit_b0.sbatch)
echo "molecule build ${MOLS}, 8-task test ${SMOKE}"
for B in 0 1 2 3 4; do
    ID=$(after "${SMOKE}" "submit_b${B}.sbatch")
    echo "block ${B}: ${ID}"
done
