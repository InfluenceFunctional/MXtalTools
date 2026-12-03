#!/bin/bash
#SBATCH --time=@TIME@
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=p8x6@SG@
#SBATCH --output=/scratch/mk8347/logs/%x-%A_%a.out
#SBATCH --array=@ARRAY@

# pool8x6_dec03, space group @SG@ (@SYMBOL@), CPU only. Rendered by make_battery.py from submit_template.sbatch: edit
# the template and rerun make_battery.py, not this file. One array job runs TASKS_PER_JOB tasks side by side, one core
# each; job j runs tasks j * TASKS_PER_JOB .. + TASKS_PER_JOB - 1 (tasks/sg@SG@/<task>.yaml). A task runs run_search
# (resuming from its progress file if it was stopped), then pool8_nov09's slim_outputs.py (<run>_slim.pt, the bulky
# outputs deleted), then, with BAND_AFTER=1 (default), pool8_nov09's band_from_slim.py into BANDOUT (the band sets;
# BANDOUT/done/<run>.json marks the task done), and with DELETE_SLIM=1 (default 0) deletes <run>_slim.pt once that
# record exists, keeping <run>_minima.pt (the slim without its trajectories: the minima library, ~3% of the slim).
# Both are read from the environment: sbatch --export=ALL,DELETE_SLIM=1 submit_sg@SG@.sbatch.
# A task is skipped when its band record exists (BAND_AFTER=1) or its _slim.pt exists (BAND_AFTER=0); a task with a
# _slim.pt and no band record runs only the band step. Resubmitting the same array finishes only what is left. Each
# task logs to <out_dir>/<run>.log; this job's log prints one line per task with its exit status.
module purge

SG=@SG@
TASKS_PER_JOB=@TASKS_PER_JOB@
N_TASKS=@N_TASKS@
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PYLIBS=/scratch/mk8347/pylibs  # packages the container lacks (spglib), as pool8_nov09
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
MXT_ROOT=${PROJECT_ROOT}/MXtalTools
HERE=${MXT_ROOT}/configs/crystal_searches/pool8x6_dec03
TASKS=${HERE}/tasks/sg${SG}
SLIM=${MXT_ROOT}/configs/crystal_searches/pool8_nov09/slim_outputs.py
BAND=${MXT_ROOT}/configs/crystal_searches/pool8_nov09/band_from_slim.py
BAND_AFTER=${BAND_AFTER:-1}
DELETE_SLIM=${DELETE_SLIM:-0}
JOB=${SLURM_ARRAY_TASK_ID:?array task id}
COMMIT=$(git -C "${MXT_ROOT}" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
OUT=/scratch/mk8347/data/crystal_datasets/conditional/pool8x6_dec03/search/sg${SG}
BANDOUT=/scratch/mk8347/data/crystal_datasets/conditional/pool8x6_dec03/band32/sg${SG}
SPLIT=/scratch/mk8347/data/crystal_datasets/conditional/pool8_nov09/mols/pool8_mols.tsv
mkdir -p "${OUT}"
[ "${BAND_AFTER}" = 1 ] || [ "${DELETE_SLIM}" = 0 ] || { echo "FATAL: DELETE_SLIM=1 needs BAND_AFTER=1"; exit 1; }
[ "${BAND_AFTER}" = 0 ] || [ -f "${SPLIT}" ] || { echo "FATAL: split file missing ${SPLIT}"; exit 1; }
# The search orients every start with MXtalTools' standard-frame rule, and GFN's trainer re-applies that rule at load:
# every task must use the rule the pool8 molecules and P-1 rows were built with (geometry_utils.py blob below,
# MXtalTools b6155c4a), and no local edit to the library. A tie-stable rule exists on a side branch; it must not reach
# this checkout until the battery and its training runs are done.
FRAME_BLOB=ff4e836e446452b74dadf3c83ce01a7b8a000513
[ "$(git -C "${MXT_ROOT}" hash-object mxtaltools/common/geometry_utils.py)" = "${FRAME_BLOB}" ] \
    || { echo "FATAL: mxtaltools/common/geometry_utils.py is not the battery's frame rule (blob ${FRAME_BLOB})"; exit 1; }
git -C "${MXT_ROOT}" diff --quiet HEAD -- mxtaltools \
    || { echo "FATAL: local changes under ${MXT_ROOT}/mxtaltools; the search must run committed code"; exit 1; }
echo "JOB ${SLURM_ARRAY_JOB_ID}_${JOB} sg ${SG} tasks $(( JOB * TASKS_PER_JOB ))..$(( JOB * TASKS_PER_JOB + TASKS_PER_JOB - 1 )) code=${COMMIT} band_after=${BAND_AFTER} delete_slim=${DELETE_SLIM} start=$(date -Is)"

# A lease left by a job that no longer exists (OOM kill, node failure) would block its run for up to 30 min. Remove it
# only on positive evidence that the job is gone: squeue answers and lists nothing, or says the id is invalid. (As
# pool8_nov09; run here, outside the container, where squeue exists.)
clear_dead_lease() {
    local f=$1 old q rc
    [ -f "${f}" ] || return 0
    old=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1])).get('job') or '')" "${f}" 2>/dev/null || true)
    if [ -z "${old}" ] || [ "${old}" = "${SLURM_JOB_ID}" ]; then return 0; fi
    q=$(squeue -h -j "${old}" -o %T 2>&1); rc=$?
    if { [ ${rc} -eq 0 ] && [ -z "${q}" ]; } || [[ "${q}" == *"Invalid job id"* ]]; then
        echo "removing ${f}: its job ${old} is gone"
        rm -f "${f}"
    fi
}
for J in $(seq 0 $(( TASKS_PER_JOB - 1 ))); do
    T=$(( JOB * TASKS_PER_JOB + J ))
    [ ${T} -lt ${N_TASKS} ] || break
    R=$(awk '/^run_name:/{print $2}' "${TASKS}/${T}.yaml" 2>/dev/null)
    [ -n "${R}" ] && clear_dead_lease "${OUT}/${R}_owner.json"
done

srun singularity exec \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --pwd ${OUT} \
    ${IMAGE} \
    /bin/bash -c "
        source /ext3/env.sh
        export PYTHONPATH=${MXT_ROOT}:${PYLIBS}:\$PYTHONPATH
        export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
        python -c 'import torch, spglib, yaml, rdkit, mxtaltools.crystal_search.stream_search' \
            || { echo 'FATAL: import check failed in the container'; exit 1; }
        echo \"DEVICE cpu: \$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)\"
        keep_minima() {   # <run>_minima.pt: the slim without its trajectories (minima library, hits, effort), ~3%
            [ -f \"\$1\" ] || return 0
            [ -f \"\${1%_slim.pt}_minima.pt\" ] && return 0
            python - \"\$1\" <<'PY'
import os, sys, torch
s = torch.load(sys.argv[1], weights_only=False)
s.pop('traj')
p = sys.argv[1][:-len('_slim.pt')] + '_minima.pt'
torch.save(s, p + '.tmp')
os.replace(p + '.tmp', p)
PY
        }
        run_task() {
            local T=\$1 CFG=${TASKS}/\$1.yaml RUN MOL S D RC=0
            [ -f \"\$CFG\" ] || { echo \"task \$T: no config\"; return 1; }
            RUN=\$(awk '/^run_name:/{print \$2}' \"\$CFG\"); MOL=\$(awk '/^mol_path:/{print \$2}' \"\$CFG\")
            S=${OUT}/\$RUN'_slim.pt'; D=${BANDOUT}/done/\$RUN.json
            if [ ${BAND_AFTER} = 1 ] && [ -f \"\$D\" ]; then
                [ ${DELETE_SLIM} = 1 ] && keep_minima \"\$S\" && rm -f \"\$S\"
                echo \"task \$T \$RUN: done before\"; return 0
            fi
            if [ ! -f \"\$S\" ]; then
                [ -f \"\$MOL\" ] || { echo \"task \$T: molecule file missing \$MOL\"; return 1; }
                python - \"\$CFG\" ${OUT}/\$RUN.yaml <<'PY' || return 1
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
assert cfg['sgs_to_search'] == [${SG}], cfg['sgs_to_search']
cfg['mxt_commit'] = '${COMMIT}'
yaml.safe_dump(cfg, open(sys.argv[2], 'w'))
PY
                python -u ${MXT_ROOT}/mxtaltools/crystal_search/run_search.py --config ${OUT}/\$RUN.yaml \
                    > ${OUT}/\$RUN.log 2>&1 \
                  && python -u ${SLIM} ${OUT}/\$RUN.yaml >> ${OUT}/\$RUN.log 2>&1
                RC=\$?
            elif [ ${BAND_AFTER} = 0 ]; then
                echo \"task \$T \$RUN: done before\"; return 0
            fi
            if [ \$RC -eq 0 ] && [ ${BAND_AFTER} = 1 ]; then
                python -u ${BAND} \"\$S\" ${BANDOUT} --split ${SPLIT} >> ${OUT}/\$RUN.log 2>&1
                RC=\$?
                if [ \$RC -eq 0 ] && [ ${DELETE_SLIM} = 1 ] && [ -f \"\$D\" ]; then keep_minima \"\$S\" && rm -f \"\$S\"; fi
            fi
            echo \"task \$T \$RUN: status \$RC \$(date -Is)\"
            return \$RC
        }
        PIDS=()
        for J in \$(seq 0 \$(( ${TASKS_PER_JOB} - 1 ))); do
            T=\$(( ${JOB} * ${TASKS_PER_JOB} + J ))
            [ \$T -lt ${N_TASKS} ] || break
            run_task \$T & PIDS+=(\$!)
        done
        FAIL=0
        for P in \"\${PIDS[@]}\"; do wait \$P || FAIL=1; done
        exit \$FAIL"
RC=$?
echo "JOB ${SLURM_ARRAY_JOB_ID}_${JOB} status=${RC} end=$(date -Is)"
exit ${RC}
