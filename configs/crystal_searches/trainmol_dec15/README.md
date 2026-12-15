# trainmol_dec15

Intensive exp-6 crystal searches on 6 pool8 molecules that the exp6_dec11 runs trained on, as references for the Day
benchmark's train-versus-held-out comparison (owner, 2026-12-15). Recipe, settings and seeds: `make_battery.py`
docstring. Molecules: `molecules.tsv`, drawn by `select_mols.py` (seed 0) from the 7,876 eligible training molecules
(train split and in the store's condition file, not charge-excluded, 7-8 heavy atoms, 11-14 atoms, n_rot 0, neutral,
C/H/N/O/F), matched to the Day panel (dihixl, dunven, fowbau, lijfug, mexcup, xdhurc).

## Starts per molecule per space group: owner's choice

`python make_battery.py --starts N` (N a multiple of 2,500) renders the tasks and `submit.sbatch`; nothing is rendered
until N is chosen.

*Cost by starts per molecule per group, 6 molecules x 4 groups. Rate range: 0.37 s per start (dev box, one core, local
smoke below) to ~1 s per start (the pool8x6_dec03 store's cluster rate with trajectory recording, which this battery
skips). Disk from the smoke's ~14 KB per start (endpoints + minima library; the library saturates, so an upper bound).*

| starts per molecule per group | starts in all | tasks (2,500 each) | core-hours | disk (GB) |
|---|---|---|---|---|
| 5,000 | 120,000 | 48 | 12-33 | <= 1.7 |
| 10,000 | 240,000 | 96 | 25-67 | <= 3.4 |
| 20,000 | 480,000 | 192 | 49-133 | <= 6.7 |
| 50,000 | 1,200,000 | 480 | 123-333 | <= 17 |

For scale: the store searched 100 starts per molecule per group, and 500 random starts reached 23-44% of each Day panel
molecule's window minima (`gfn-diffusion` benchmark pilot, 2026-12-15).

## Local smoke (2026-12-15)

`task_cfg(0, 14, 0)` with local paths, 50 starts, one core: search 18.6 s, 151 energy calls per start, exit 0;
`trainmol0_sg14_b0.pt` 250 KB, `_minima.pt` 454 KB.

## Launch (cluster)

After `make_battery.py --starts N` is committed and pushed:

    cd /scratch/mk8347/projects/gfn_cond/MXtalTools && git pull && cd configs/crystal_searches/trainmol_dec15 && sbatch mols.sbatch
    sbatch --array=0 submit.sbatch          # smoke: tasks 0-7
    sbatch submit.sbatch                    # the rest (done tasks are skipped)

Outputs: `/scratch/mk8347/data/crystal_datasets/conditional/trainmol_dec15/search/sg<g>/trainmol<i>_sg<g>_b<b>{.pt,_minima.pt,.log,.done}`.
A task is done when its `.done` file exists. The benchmark reference is built from the minima libraries (GFN side,
not yet written).
