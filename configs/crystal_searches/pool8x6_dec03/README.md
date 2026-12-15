# pool8x6_dec03

The eLJ pool8 search batteries repeated under the fitted exp-6 force field, as a one-to-one drop-in for the eLJ prior
(owner, 2026-12-03): the pool8 molecules (pool8_nov09's 2,899 chunk files, less the 1,039 below), the same four space groups the
eLJ prior used (P-1 2, P2_1/c 14, P2_12_12_1 19, Pbca 61), Z' = 1, 100 random starts per molecule, streaming searches in
the endpoint (ball) mode with every descent state recorded, CPU only. 28,570,000 starts in all.

## Molecules excluded

1,039 of the 72,464 pool8 molecules are left out (`excluded_charges.tsv`: key, SMILES, chunk, reason, split): their MMFF
partial charges cannot be computed from their SMILES on their stored conformer (`mxtaltools.analysis.exp6_ff.rdkit_charges`,
census of every pool8 molecule, 2026-12-03). 645 have MMFF charges that do not sum to the molecule's net charge
(zwitterions and carbanions such as `FC1(F)[C-]=[O+]1`, which MMFF does not type), and 394 have a SMILES that does not
match the bond graph perceived from the geometry (strained small rings such as `C1=C2NCN12`). By split: 970 train,
51 heldout_random, 18 heldout_scaffold. Any of them raises inside the exp-6 search and stops its whole task, and 892 of
the 2,899 chunks hold at least one (at most 4). `filter_mols.py` writes chunk k less those molecules as
`mols/pool8x6_mols_chunk<k>.pt` under the battery's data folder: **71,425 molecules, 28,570,000 starts**. On chunk 0 the
unfiltered file stopped the search at `FC1(F)[C-]=[O+]1`; the filtered file (24 molecules, 4 starts each) ran through
search, slim and band.

Charges from the SMILES are what the fit used. Charges perceived from the geometry instead differ by more than 0.1 e
on 446 molecules and fail on 1,807, so any consumer that re-scores these crystals under exp-6 must take charges from
each molecule's SMILES.

## What differs from the eLJ batteries

`make_battery.py` builds every task from `minima_stream/mipcas_elj_balls.yaml` as pool8_nov09 and pool8sg_nov15 did,
and asserts that task 0 of every group equals pool8_nov09's task 0 in every key but these:

| setting | eLJ batteries | this battery | why |
|---|---|---|---|
| energy (`optim_target`, every stage) | elj | exp6, `exp6_kwargs: {params: <this folder>/tuned_v2.json, charges: mmff}` (the battery ran with the key absent; `make_battery.py` now writes `envelope: null`, the same sharp cutoff, which `exp6_ff.search_exp6_envelope` requires named) | the accepted exp-6 parameter set (2026-12-03); kJ/mol per molecule, sharp cutoff |
| `minima.kT`, bfgs `early_stop_kT` | 6.8595 (raw eLJ) | 2.4943 kJ/mol (RT at 300 K) | the same physical kT: 6.8595 x the trainer's eLJ scale 0.36358 = 2.494 kJ/mol |
| bfgs `energy_noise` | 1e-4 kT | 3e-3 kT | exp-6's float32 energy is noisy at ~1e-3 kT; below the allowance the slope test rejected two thirds of the steps near each minimum |
| `minima.check` | (true) | false | no Hessian or saddle descent on a new endpoint (MXtalTools 8c9415a1) |
| `opt_seed` | 2e11 / 3e11 + g x 1e10 + k x 1e6 | 1e12 + g x 1e10 + k x 1e6 | distinct from both eLJ batteries |
| run name | pool8_c<k> / pool8sg<g>_c<k> | pool8x6sg<g>_c<k> | |

`tuned_v2.json` is byte-identical to gfn-diffusion `energy_sampling/energies/exp6_params/tuned_v2.json` (GFN 0563e3b1;
sha256 `8ce41208...df8ea1`, checked by `make_battery.py`). It is copied here so the search depends on MXtalTools alone.

The band step re-scores its picks with the search's own `exp6_kwargs` (`band_from_slim.py`, this commit), and a band
set's header names the parameter set (`energy.model_id` `exp6:<params>:<charges>`, `energy.exp6_kwargs`, units kJ/mol
per molecule, no LJ envelope).

Molecule frames, handedness and the frame-rule guard are pool8sg_nov15's (README there).

## Cost (estimates)

Dev box, one core, first 5 molecules of chunk 0 x 20 starts, 20 slots, 2026-12-02/03. Each cell is one run; wall time on
the dev box varied up to 2x with load from other sessions.

*Wall time per start (s) and energy calls per start, eLJ as the batteries ran (Hessian check on) and exp-6 with this
folder's settings.*

| space group | eLJ as run (s/start) | exp-6, this battery (s/start) | exp-6 calls per start |
|---|---|---|---|
| 2 P-1 | 0.81 | 0.60-0.70 | 156 |
| 14 P2_1/c | 0.96 | 0.62 | 165-167 |

19 and 61 were not timed under exp-6 (under eLJ every group ran at 0.8-1.1x P-1). Taking the eLJ batteries' cluster
time (about 1,000-1,200 core-hours per group) times 0.65-1.0: **about 700-1,200 core-hours per group, about
3,000-4,500 for the four**, plus the band step (under 5 min per task). `_slim.pt` files: about 125 GB per group if
kept (similar calls per start to eLJ).

## Local smoke (2026-12-03)

`task_cfg(14, 0)` with local paths on the first 5 molecules of chunk 0, 20 starts each, then `slim_outputs.py` and
`band_from_slim.py` as the job runs them: search 54 s (0.54 s/start), 97 minima, 160 band rows (32 per molecule). Every
band row's stored E equals a fresh exp-6 score with `tuned_v2.json` and the molecule's SMILES to within 1.3e-4 kJ/mol
(the published FIT set differs by 6-17 kJ/mol, median), and each molecule's lowest band E is its search's lowest
minimum where that minimum is in the packing window. Without the SMILES, the azide `[N-]=[N+]=Nc1ccon1` scored up to
28 kJ/mol off: its formal charges come from the SMILES, so a consumer that re-scores band rows must attach each
molecule's SMILES.

## Job scripts and launch (cluster)

As pool8sg_nov15 (README there, "Job scripts"): `submit_sg<g>.sbatch` runs 8 tasks side by side per array job, each
search -> `slim_outputs.py` -> `band_from_slim.py` into `band32/sg<g>/`; `DELETE_SLIM` defaults to 0, so every
`_slim.pt` (all recorded descent states with their energies and gradients) is kept for later re-banding. 3 h per job
(eLJ: 25 min per task; exp-6 is not yet timed on the cluster). Pull MXtalTools at the commit that carries this folder,
then one smoke job per group before the rest:

    cd /scratch/mk8347/projects/gfn_cond/MXtalTools/configs/crystal_searches/pool8x6_dec03
    sbatch filter_mols.sbatch                                                  # once: the molecule files (minutes)
    for g in 2 14 19 61; do sbatch --array=0 submit_sg${g}.sbatch; done        # smoke: tasks 0-7 of each group
    for g in 2 14 19 61; do sbatch --array=1-362%100 submit_sg${g}.sbatch; done  # the rest

Outputs under `/scratch/mk8347/data/crystal_datasets/conditional/pool8x6_dec03/`: `search/sg<g>/pool8x6sg<g>_c<k>_slim.pt`
and `.log`, `band32/sg<g>/<split>/pool8x6sg<g>_c<k>_band/`. A group is done when `ls band32/sg<g>/done | wc -l` is 2899.
The band step routes by pool8_nov09's split file (`pool8_mols.tsv`, the v1 split, as the eLJ prior); the v2 split can be
applied afterwards by re-routing band sets by identifier (band picks are per condition).

## Prior rows: greedy bottom-up net (2026-12-04)

`net_from_slim.py` turns one task's `_slim.pt` into `net02/sg<g>/<run>_net.pt` (format `net_rows/1`, docstring): every
recorded descent state in the packing window and within 10 kT of its condition's lowest minimum, thinned along each
descent at 0.2 A, then kept in ascending energy unless within 0.2 A (FD identity metric) of a kept state of the same
descent group (`stream_search.write_band(..., count_only=True, net_out=...)`, no crystal built, the search's own
energies). Coarser nets (larger radius, narrower window) can be cut from these files later without the slims.

*Dev box, one core, task 0 of each group (25 molecules x 100 starts, 24 after exclusions), 2026-12-04. One run each.*

| space group | states | in band | rows kept | rows per molecule | wall (s) | file (MB) |
|---|---|---|---|---|---|---|
| 2 P-1 | 351,099 | 276,897 | 60,520 | 2,522 | 393 | 4.8 |
| 14 P2_1/c | 350,185 | 216,202 | 41,474 | 1,728 | 92 | 3.3 |
| 61 Pbca | 336,050 | 208,300 | 38,990 | 1,625 | 86 | 3.1 |

60 rows of a local smoke file, rebuilt from their identity description on their molecule and re-scored under exp-6
(this folder's parameters, the molecule's SMILES), matched their stored E to 2e-4 kJ/mol. Estimated for all four groups:
about 120-180M rows per group, 9-14 GB of files per group, a few hundred core-hours.

    cd /scratch/mk8347/projects/gfn_cond/MXtalTools && git pull && cd configs/crystal_searches/pool8x6_dec03 && for g in 2 14 19 61; do sbatch --export=ALL,SG=$g net.sbatch; done

A group is done when `ls net02/sg<g>/*_net.pt | wc -l` is 2899.
