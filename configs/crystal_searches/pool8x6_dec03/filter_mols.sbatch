#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mjakilgour@gmail.com
#SBATCH --mail-type=FAIL
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=p8x6mols
#SBATCH --output=/scratch/mk8347/logs/%x-%j.out

# pool8x6_dec03: write the battery's molecule files once, before any search job (filter_mols.py: pool8_nov09's chunk k
# less the molecules of excluded_charges.tsv). Rerunning checks the existing files and leaves them alone.
module purge
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PYLIBS=/scratch/mk8347/pylibs
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
MXT_ROOT=${PROJECT_ROOT}/MXtalTools
HERE=${MXT_ROOT}/configs/crystal_searches/pool8x6_dec03
SRC=/scratch/mk8347/data/crystal_datasets/conditional/pool8_nov09/mols
OUT=/scratch/mk8347/data/crystal_datasets/conditional/pool8x6_dec03/mols
srun singularity exec --overlay ${OVERLAY}:ro --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data ${IMAGE} /bin/bash -c "
        source /ext3/env.sh
        export PYTHONPATH=${MXT_ROOT}:${PYLIBS}:\$PYTHONPATH CUDA_VISIBLE_DEVICES=-1
        python -u ${HERE}/filter_mols.py ${SRC} ${OUT}"
echo "files: $(ls ${OUT}/pool8x6_mols_chunk*.pt | wc -l) (expect 2899)"
