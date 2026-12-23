# day26_dec21

Exp-6 crystal searches on Day-size rigid molecules in all 26 space groups of the Day-1000 landscapes, as training
data for the Day benchmark (owner direction, 2026-12-21). Z' = 1, CPU only. **Rendered from `design_dec22.json`, the
owner's choice of 2026-12-22.** `design_minimal.json` and `design_proposal.json` are earlier proposals, not used.

## Molecules

`select_mols.py` (run once on the dev box) wrote `candidates.tsv.gz`: 40,000 candidates in one fixed random order.

- **Eligible.** Rows of GFN training pool v1 whose skeleton (InChIKey first block) is in the Day-like pool v0
  (C/H/N/O/F, MW < 230, no rotatable bond, no CH3/OH/NH2/SH rotor group). Each row must also be rigid in v1's own
  columns, and must have a split in split v2 (2026-11-20).
- **Count.** 322,057 stereo-defined keys on 149,411 skeletons. Excluded: 1,492 v1 tautomers that carry a rotor, and
  6,508 keys that have no v2 split.
- **Order.** Skeletons are shuffled (seed 20261221), then one stereoisomer is drawn per skeleton. Any prefix of the
  order is a uniform sample of skeletons.
- **What was written.** Splits: 35,485 train, 2,624 heldout_scaffold, 1,891 heldout_random. 2,925 candidates are
  pool8 molecules. Heavy atoms over the first 7,500 candidates: 8 / 13 / 16 (5th percentile / median / 95th
  percentile). Day: 7 / 12 / 16.
- **Held-out split differs from pool8x6's.** The pool8x6 store was built with the older split v1
  (`pool8_nov09/mols/pool8_mols.tsv`); this battery uses split v2. Of the 2,925 shared candidates, 276 are train in
  pool8x6 and held out here, and 31 the reverse. Of the 4,515 held-out candidates, 289 share a skeleton with a pool8x6
  training molecule. So a model trained on pool8x6 gives no clean held-out read here, nor does training on both stores,
  unless those molecules are dropped.
- **No Day molecule.** The script asserts that no candidate shares a skeleton with any Day-1000 molecule (perceived
  or CSD form), nor a stereo-free SMILES.

`build_mols.py` (cluster, `mols.sbatch`) builds candidates in order until the blocks are full. A pool8 molecule is
taken as the pool8x6 store searched it, so it has one geometry across both stores. Any other molecule is built with
pool8's recipe:

- 8 ETKDGv3 embeddings seeded by the key, with the lowest converged MMFF94 one kept;
- the stereo must survive;
- the standard frame must be a fixed point.

Every molecule must also pass the two exp-6 calls the search makes:

- tuned_v2 atom typing;
- MMFF94 charges from the SMILES, which must sum to the net charge.

A failure there would stop a whole search task (pool8x6: 1,039 of 72,464 molecules).

*Build probe: the first 200 candidates on the dev box, one core, 2026-12-21. 64 s in all; median 0.04 s per built
molecule, longest 8.3 s.*

| outcome | candidates (of 200) |
|---|---|
| kept (6 of them pool8 molecules) | 175 (87.5%) |
| no embedding | 12 |
| frame not a fixed point | 7 |
| stereo changed under MMFF | 6 |
| exp-6 typing or charge failure | 0 |

## Design (make_battery.py)

There is one task per (chunk of 25 molecules, space group). A design file sets:

- `blocks`;
- `groups_per_mol`;
- `mols_per_group` (one number, or one per group);
- `starts` (one number, or one per group).

Within each block, every group gets exactly its share of chunks, and no chunk gets a group twice. A block's assignment
depends only on the seed, the block index and the design, so each block alone is a complete random sample of the
design. Running can stop after any block. Within a block, tasks are sorted longest first, so a job's 8 tasks take
similar times.

Search settings are pool8x6_dec03's (`task_cfg`, asserted equal to the eLJ batteries' in every other key), except for
these:

- **Exp-6 cutoff switch:** `exp6_kwargs.envelope` is 1.0 Å (owner rule 2026-12-14). pool8x6 ran with a sharp cutoff.
- **Starts:** set per group.
- **Names, seeds, molecule files, params path:** run names `day26sg<g>_c<k>`; seeds 3e12 + g x 1e10 + k x 5e6; this
  folder's molecule files; this folder's `tuned_v2.json` (sha256 checked).

Each task then runs `slim_outputs.py` and `net_from_slim.py` (the store's row source). The slim, which holds every
descent state with its energy and gradient, is kept unless `DELETE_SLIM=1`.

**`design_dec22.json` (chosen by the owner, 2026-12-22: more molecules with less group overlap):**

- 5 blocks of 5,200 molecules, 26,000 in all, each searched in one group drawn at random;
- 1,000 molecules per group, 100 starts each, so 100,000 starts per group;
- 1,040 tasks and 2,600,000 starts in all.

No molecule is searched in two groups, so this set holds no direct comparison of one molecule across groups.

The two earlier proposals had 6,500 molecules in 4 groups each: `design_minimal.json` at a flat 100 starts, and
`design_proposal.json` at the starts where the exp-6 recall searches found half the known basins (4,837,000 starts).

A design with other blocks, groups or counts deals the chunks to other groups under the same run names, and one with
only other starts finds its tasks already done. Render a second wave under its own names, seeds and output folder.

## Cost

*Search wall time per start, by group, on the dev box (one core, 4 candidates of 12-16 heavy atoms x 25 starts, 50
slots, envelope on, every state recorded, 2026-12-21). One run each; dev-box rates vary by up to 2x with load, and the
group 43 rerun read 1.06 against 1.43. The cluster column is dev box x 1.5, the ratio pool8x6 showed (0.97 s per start
on the cluster against ~0.65 on the dev box).*

| space group | s / start (dev box) | energy calls / start | s / start (cluster estimate) |
|---|---|---|---|
| 2 P-1 | 0.78 | 159 | 1.16 |
| 14 P2_1/c | 0.84 | 157 | 1.25 |
| 61 Pbca | 0.76 | 152 | 1.14 |
| 43 Fdd2 | 1.06-1.43 | 190 | 1.87 |
| 148 R-3 | 0.75 | 155 | 1.12 |
| 169 P6_1 | 0.56 | 121 | 0.84 |
| the other 20 groups | not timed | 110-208 (8-start runs) | 1.25 assumed |

For comparison, the 8-heavy-atom pool8 molecules ran at 0.6-0.7 s per start on the same box.

**`design_dec22.json` comes to about 900 core-hours, about 180 per block** (`make_battery.py design_dec22.json
--dry_run`). Treat it as ±50%, since the dev-box noise compounds the cluster factor. The longest task is about 1.3 h
(group 43), and its jobs ask for 4 h. Slims are about 20 KB per start, about 50 GB; nets are about a tenth of that.
Memory: a full task holds about 5 GB (group 43, job 27663900, 2026-12-22), about 40 GB for a job of 8 tasks against
the 64G asked. That job ran at 24G and lost 4 of its 8 tasks to the memory limit; the other 4 finished in 48 min each.

## Route to training (checked 2026-12-21)

On the dev box, 2 candidates x 4 starts were run in each of the 26 groups. Every group went through `run_search` ->
`slim_outputs.py` -> `net_from_slim.py` -> GFN `net_to_store shard` -> `merge` with exit 0.

- **Store files.** The store files hold rows in all 26 groups (train and held-out), records envelope 1.0, and wrote
  `conditions.pt` and `test.pt`.
- **Trainer layout.** Every row packs into the trainer's 26-group layout (`store_file.pack` with `FDSlotLayout`):
  dimension 12, chart points finite and in [-1, 1].
- **Not checked:** a training run on a 26-group store. The check above had both molecules in all 26 groups. In the real
  design a molecule is in one group, and GFN's `net_to_store.py::test_file` and `eval_panels.py::panel_rows` keep only
  molecules with rows in every group, so as they stand they select nothing (read from the code, 2026-12-22).

The merge needs the gfn-diffusion root on `PYTHONPATH`; the cluster's store scripts already set it.

## Launch (cluster)

`python make_battery.py design_dec22.json` (dev box) rendered `tasks/`, `submit_b0..b4.sbatch` and `mols.sbatch`.
`launch.sh` submits them as one chain, on the cluster's login node:

    cd /scratch/mk8347/projects/gfn_cond/MXtalTools && git pull && bash configs/crystal_searches/day26_dec21/launch.sh

1. `mols.sbatch`: the molecule build;
2. blocks 0 to 4, once the build has succeeded. A task already done is skipped and an interrupted one resumes.

The 8-task test that used to come between them ran on 2026-12-22 (job 27663900): 4 tasks went through search, slim and
net, and 4 ran out of memory at 24G (see Memory).

If a step fails, Slurm cancels what waits on it. Running `launch.sh` again finishes only what is left.

Outputs go under `/scratch/mk8347/data/crystal_datasets/conditional/day26_dec21/`:

- `mols/` (the chunk files, `molecules.tsv` (the store build's split table), `failed.tsv`);
- `search/sg<g>/<run>{_slim.pt,_minima.pt,.log}`;
- `net02/sg<g>/<run>_net.pt`, which marks a task done.

A resubmitted block skips the tasks that are done.
