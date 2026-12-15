#!/bin/bash
#SBATCH --time=@TIME@
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=trainmol
#SBATCH --output=/scratch/mk8347/logs/%x-%A_%a.out
#SBATCH --array=@ARRAY@

# trainmol_dec15, CPU only. Rendered by make_battery.py from submit_template.sbatch: edit the template and rerun
# make_battery.py, not this file. Job j runs tasks j * TASKS_PER_JOB .. + TASKS_PER_JOB - 1 (tasks/<task>.yaml) side by
# side, one core each. A task runs run_search (resuming from its progress file if it was stopped) and, on success,
# writes <out_dir>/<run>.done; a task with that file is skipped, so resubmitting the same array finishes only what is
# left. Outputs per task: <run>.pt (endpoints), <run>_minima.pt (minima library), <run>.log.
module purge

TASKS_PER_JOB=@TASKS_PER_JOB@
N_TASKS=@N_TASKS@
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PYLIBS=/scratch/mk8347/pylibs
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
MXT_ROOT=${PROJECT_ROOT}/MXtalTools
HERE=${MXT_ROOT}/configs/crystal_searches/trainmol_dec15
DATA=/scratch/mk8347/data/crystal_datasets/conditional/trainmol_dec15
JOB=${SLURM_ARRAY_TASK_ID:?array task id}
COMMIT=$(git -C "${MXT_ROOT}" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
# the molecules carry the frame the pool8x6_dec03 store was searched in: the same frame rule and committed code
FRAME_BLOB=ff4e836e446452b74dadf3c83ce01a7b8a000513
[ "$(git -C "${MXT_ROOT}" hash-object mxtaltools/common/geometry_utils.py)" = "${FRAME_BLOB}" ] \
    || { echo "FATAL: mxtaltools/common/geometry_utils.py is not the store's frame rule (blob ${FRAME_BLOB})"; exit 1; }
git -C "${MXT_ROOT}" diff --quiet HEAD -- mxtaltools \
    || { echo "FATAL: local changes under ${MXT_ROOT}/mxtaltools; the search must run committed code"; exit 1; }
echo "JOB ${SLURM_ARRAY_JOB_ID}_${JOB} tasks $(( JOB * TASKS_PER_JOB ))..$(( JOB * TASKS_PER_JOB + TASKS_PER_JOB - 1 )) code=${COMMIT} start=$(date -Is)"

srun singularity exec \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    ${IMAGE} \
    /bin/bash -c "
        source /ext3/env.sh
        export PYTHONPATH=${MXT_ROOT}:${PYLIBS}:\$PYTHONPATH
        export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
        run_task() {
            local T=\$1 CFG=${HERE}/tasks/\$1.yaml RUN OUT MOL RC
            [ -f \"\$CFG\" ] || { echo \"task \$T: no config\"; return 1; }
            RUN=\$(awk '/^run_name:/{print \$2}' \"\$CFG\"); OUT=\$(awk '/^out_dir:/{print \$2}' \"\$CFG\")
            MOL=\$(awk '/^mol_path:/{print \$2}' \"\$CFG\")
            [ -f \"\$OUT/\$RUN.done\" ] && { echo \"task \$T \$RUN: done before\"; return 0; }
            [ -f \"\$MOL\" ] || { echo \"task \$T: molecule file missing \$MOL (run mols.sbatch first)\"; return 1; }
            mkdir -p \"\$OUT\"
            python - \"\$CFG\" \"\$OUT/\$RUN.yaml\" <<'PY' || return 1
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
cfg['mxt_commit'] = '${COMMIT}'
yaml.safe_dump(cfg, open(sys.argv[2], 'w'))
PY
            ( cd \"\$OUT\" && python -u ${MXT_ROOT}/mxtaltools/crystal_search/run_search.py --config \"\$OUT/\$RUN.yaml\" \
                > \"\$OUT/\$RUN.log\" 2>&1 )
            RC=\$?
            [ \$RC -eq 0 ] && date -Is > \"\$OUT/\$RUN.done\"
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
