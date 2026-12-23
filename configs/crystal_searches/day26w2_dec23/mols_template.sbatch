#!/bin/bash
#SBATCH --time=01:15:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=8
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=d26w2mols
#SBATCH --output=/scratch/mk8347/logs/%x-%j.out
# day26w2_dec23: build the battery's molecule files once, before any search job (day26_dec21/build_mols.py: @BLOCKS@ blocks of
# @MOLS_PER_BLOCK@ molecules from candidates.tsv.gz, pool8 molecules taken from pool8_nov09's chunk files). Rendered
# by make_battery.py from mols_template.sbatch. A finished build is checked and left alone. Dev box: ~0.3 s per
# candidate on one core, 87.5% of candidates kept (200-candidate probe, 2026-12-21).
module purge
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PYLIBS=/scratch/mk8347/pylibs
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
MXT_ROOT=${PROJECT_ROOT}/MXtalTools
HERE=${MXT_ROOT}/configs/crystal_searches/day26w2_dec23
POOL8=/scratch/mk8347/data/crystal_datasets/conditional/pool8_nov09/mols
OUT=/scratch/mk8347/data/crystal_datasets/conditional/day26w2_dec23/mols
FRAME_BLOB=ff4e836e446452b74dadf3c83ce01a7b8a000513
[ "$(git -C "${MXT_ROOT}" hash-object mxtaltools/common/geometry_utils.py)" = "${FRAME_BLOB}" ] \
    || { echo "FATAL: mxtaltools/common/geometry_utils.py is not the battery's frame rule (blob ${FRAME_BLOB})"; exit 1; }
# every 4 minutes, the CPU use Slurm itself has on record for this job (root cancelled two builds on 2026-12-22 while
# sacct's TotalCPU read zero); ends with the job
( while sleep 240; do
      echo "SLURM_CPU $(date +%T) $(sstat -a -n -P -j "${SLURM_JOB_ID}" --format=JobID,AveCPU,MaxRSS,TRESUsageInTot 2>&1 | tr '\n' ' ')"
  done ) &
WATCH=$!
srun singularity exec --overlay ${OVERLAY}:ro --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data ${IMAGE} /bin/bash -c "
        source /ext3/env.sh
        export PYTHONPATH=${MXT_ROOT}:${PYLIBS}:\$PYTHONPATH CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
        python -u ${MXT_ROOT}/configs/crystal_searches/day26_dec21/build_mols.py ${OUT} --candidates ${HERE}/candidates.tsv.gz --blocks @BLOCKS@ --mols_per_block @MOLS_PER_BLOCK@ --workers 8 \
            --pool8_dir ${POOL8}"
RC=$?
kill ${WATCH} 2>/dev/null
exit ${RC}
