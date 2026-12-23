# day26w2_dec23

Second wave of `day26_dec21` (owner, 2026-12-23): the same exp-6 searches on 26,000 new molecules, one of the 26 space
groups each, 1,000 molecules per group, 100 starts each. Method, settings, cost basis and output layout are in
`../day26_dec21/README.md`; this file lists only what differs.

- **Molecules:** training molecules only, so wave 1's held-out molecules stay the one test set. `candidates.tsv.gz` is
  the next stretch of wave 1's fixed random order: skeletons 40,000 to 78,396, split `train` only, 34,000 rows (about
  29,700 are needed at wave 1's 87.5% survival). Wave 1 used only skeletons below 40,000, so no skeleton is shared.
  Written by `python ../day26_dec21/select_mols.py --skip 40000 --train_only --n_write 34000 --out candidates.tsv.gz`.
- **Names, seeds, folder:** runs `day26w2sg<g>_c<k>`; search seeds 5e12 + g x 1e10 + k x 5e6; group assignment seed
  20261223; data under `/scratch/mk8347/data/crystal_datasets/conditional/day26w2_dec23/`.
- **Code:** `make_battery.py` is wave 1's with those names; the job templates are wave 1's with the names replaced; the
  molecule build is wave 1's `build_mols.py --candidates`; the parameter file is wave 1's `tuned_v2.json`.
- **Cost:** about 900 core-hours (estimate, +-50%), about 180 per block, and about 50 GB of slims.
- **Stopping early:** each block is a complete random sample over all 26 groups, so any set of finished blocks is usable.

Launch (cluster login node):

    cd /scratch/mk8347/projects/gfn_cond/MXtalTools && git pull && bash configs/crystal_searches/day26w2_dec23/launch.sh

If a step fails, run the same line again once no `d26w2` job is queued: finished tasks are skipped.

**Not built yet:** the store build (gfn-diffusion `configs/day26_store_dec22`) reads wave 1's folder only.
