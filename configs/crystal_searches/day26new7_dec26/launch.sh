#!/bin/bash
# day26new7_dec26: submit everything once, safe to leave alone. Molecule build, a second copy of it that starts after
# the first ends in any way (a finished build is left alone, a broken one resumes), then five search arrays, each with
# one second copy after it (finished tasks are skipped, so it only picks up what failed). Nothing resubmits itself.
# If both builds fail, the searches are cancelled.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
QUEUED=$(squeue -h -u "${USER}" -o %j)   # a failed squeue stops the script
if grep -q '^d26n7' <<< "${QUEUED}"; then
    echo "a day26new7 job is already queued or running; nothing submitted"; exit 1
fi
M1=$(sbatch --parsable mols.sbatch)
M2=$(sbatch --parsable --dependency=afterany:"${M1}" mols.sbatch)
echo "molecule build ${M1}, second try ${M2}"
for B in 0 1 2 3 4; do
    S1=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:"${M2}" "submit_b${B}.sbatch")
    S2=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:"${M2}",afterany:"${S1}" "submit_b${B}.sbatch")
    echo "searches ${B}: ${S1}, second try ${S2}"
done
