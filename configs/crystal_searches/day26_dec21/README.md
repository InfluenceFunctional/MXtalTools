# day26_dec21

Exp-6 crystal searches on Day-size rigid molecules in all 26 space groups of the Day-1000 landscapes, as training
data for the Day benchmark (owner direction, 2026-12-21). Z' = 1, CPU only. **Prepared, not rendered or submitted:**
the owner sets the numbers. There are two proposals: `design_minimal.json` and `design_proposal.json`.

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
- **Names, seeds, molecule files, params path:** run names `day26sg<g>_c<k>`; seeds 3e12 + g x 1e10 + k x 1e7; this
  folder's molecule files; this folder's `tuned_v2.json` (sha256 checked).

Each task then runs `slim_outputs.py` and `net_from_slim.py` (the store's row source). The slim, which holds every
descent state with its energy and gradient, is kept unless `DELETE_SLIM=1`.

`design_minimal.json` (2026-12-22) is the minimal version, enough for an unconditional prior in every group:

- the same blocks and molecule counts as below (5 blocks, 6,500 molecules, 4 groups each, 1,000 per group);
- a flat 100 starts per molecule and group, as pool8x6, so 100,000 starts per group;
- 1,040 tasks and 2,600,000 starts in all.

`design_proposal.json` uses the same molecule counts, with starts set per group:

- 5 blocks of 1,300 molecules (6,500 in all), 4 groups each, 1,000 molecules per group;
- starts per group = the starts at which the exp-6 recall searches found half the known basins (floor 50; group 169
  has no estimate and gets the floor);
- 1,040 tasks and 4,837,000 starts in all.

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

**The minimal version comes to about 900 core-hours, about 180 per block**; its longest task is about 1.3 h (group 43),
its jobs ask for 4 h, and its slims take about 50 GB.

**`design_proposal.json` comes to about 1,700 core-hours, about 340 per block** (`make_battery.py design_proposal.json
--dry_run`). Treat both totals as ±50%, since the dev-box noise compounds the cluster factor.

Its longest task is group 14 at 574 starts: 25 x 574 x 1.25 s, about 5 h, so each job asks for 11 h. Memory: one task
peaked at 1.67 GB (group 43, the most energy calls per start), about 13 GB for a job of 8 tasks against the 64G asked.
Disk: slims are about 20 KB per start, about 95 GB for the proposal; nets are about a tenth of that.

## Route to training (checked 2026-12-21)

On the dev box, 2 candidates x 4 starts were run in each of the 26 groups. Every group went through `run_search` ->
`slim_outputs.py` -> `net_from_slim.py` -> GFN `net_to_store shard` -> `merge` with exit 0.

- **Store files.** The store files hold rows in all 26 groups (train and held-out), records envelope 1.0, and wrote
  `conditions.pt` and `test.pt`.
- **Trainer layout.** Every row packs into the trainer's 26-group layout (`store_file.pack` with `FDSlotLayout`):
  dimension 12, chart points finite and in [-1, 1].
- **Not checked:** a training run on a 26-group store.

The merge needs the gfn-diffusion root on `PYTHONPATH`; the cluster's store scripts already set it.

## Launch (cluster), once the numbers are chosen and committed

    python make_battery.py DESIGN.json        # dev box: renders tasks/, submit_b<b>.sbatch, mols.sbatch; commit, push
    cd /scratch/mk8347/projects/gfn_cond/MXtalTools && git pull && cd configs/crystal_searches/day26_dec21 && sbatch mols.sbatch
    sbatch --array=0 submit_b0.sbatch         # smoke: the first 8 tasks of block 0 (the longest)
    sbatch submit_b0.sbatch                   # then each block in turn: submit_b1.sbatch, ...

Outputs go under `/scratch/mk8347/data/crystal_datasets/conditional/day26_dec21/`:

- `mols/` (the chunk files, `molecules.tsv` (the store build's split table), `failed.tsv`);
- `search/sg<g>/<run>{_slim.pt,_minima.pt,.log}`;
- `net02/sg<g>/<run>_net.pt`, which marks a task done.

A resubmitted block skips the tasks that are done.
