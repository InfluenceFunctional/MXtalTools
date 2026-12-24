# day26w3_dec24

Third wave of `day26_dec21` (owner, 2026-12-24): uniform over the 26 space groups again, on 52,000 new training
molecules, one group each, 2,000 per group, with **10 starts each instead of 100**. It doubles the two-wave set's 49,163
training molecules. Method, settings and output layout are in `../day26_dec21/README.md`; this file lists what differs.

- **Molecules:** training split only; wave 1's held-out molecules stay the one test set. `candidates.tsv.gz` is all that
  is left of wave 1's fixed random order: skeletons 76,702 to 149,410, 64,560 rows, of which about 60,500 are needed at
  86% survival (516 of 600 tried). Written by `python ../day26_dec21/select_mols.py --skip 76702 --train_only --n_write
  200000 --out candidates.tsv.gz`. The first 1,500 rows are the end of wave 2's list, past what its build should have
  reached; `mols.sbatch` stops if any candidate was searched in wave 1 or 2. A further wave needs a wider filter or a
  second stereoisomer per skeleton.
- **Chunks of 100 molecules, not 25:** a task is 1,000 starts, 520 tasks in all.
- **Names, seeds, folder:** runs `day26w3sg<g>_c<k>`; search seeds 7e12 + g x 1e10 + k x 5e6; group assignment seed
  20261224; data under `/scratch/mk8347/data/crystal_datasets/conditional/day26w3_dec24/`.
- **Cost:** about 180 core-hours (estimate, +-50%) and about 10 GB of slims. Measured on the dev box: 6 molecules x 10
  starts in group 14 took 60 s including start-up.
- **Fewer crystals per molecule:** those 6 molecules kept 33 stored crystals each, against a two-wave mean of 188 in
  group 14. A trainer that draws crystals uniformly (`buffers.store.mle_draw: anchor`) would therefore draw wave 3's
  molecules far less often than the others; `condition` draws every molecule equally.

Launch (cluster login node):

    cd /scratch/mk8347/projects/gfn_cond/MXtalTools && git pull && bash configs/crystal_searches/day26w3_dec24/launch.sh

If a step fails, run the same line again once no `d26w3` job is queued: finished tasks are skipped. The store build is
gfn-diffusion `configs/day26_three_waves_dec24/launch.sh`.
