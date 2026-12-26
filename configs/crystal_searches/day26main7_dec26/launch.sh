#!/bin/bash
# day26main7_dec26: submit one or more passes (README). One independent CPU job array per pass; nothing waits on anything
# and nothing resubmits itself. Refuses if a job of this battery is queued or running, or if a molecule file is missing.
# Safe to run again afterwards: finished tasks are skipped.
#   bash launch.sh 1        # pass 1
#   bash launch.sh 1 2      # passes 1 and 2
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[ $# -gt 0 ] || { echo "name the passes to submit, e.g. bash launch.sh 1"; exit 1; }
for P in "$@"; do [[ "${P}" =~ ^[12]$ ]] || { echo "no pass ${P}: choose from 1 2"; exit 1; }; done
QUEUED=$(squeue -h -u "${USER}" -o %j)   # a failed squeue stops the script
if grep -q '^d26m7' <<< "${QUEUED}"; then echo "a day26main7 job is already queued or running; nothing submitted"; exit 1; fi
MISSING=$(awk -F'\t' 'NR > 1 && $1 == 0 {print $9}' INDEX.tsv | while read -r F; do [ -s "${F}" ] || echo x; done | wc -l)
[ "${MISSING}" -eq 0 ] || { echo "${MISSING} of the waves' molecule files are missing; nothing submitted"; exit 1; }
for P in "$@"; do
    ID=$(sbatch --parsable "submit_b$((P - 1)).sbatch")
    echo "pass ${P}: ${ID}"
done
