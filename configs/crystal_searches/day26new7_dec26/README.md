# day26new7_dec26

**Proposal (2026-12-26); submitting it is the owner's go.** 140,000 new training molecules, one of the benchmark's 7 main
space groups each (2, 4, 14, 15, 19, 33, 61: 78% of its low-energy structures), 20,000 per group, 10 random starts,
Exp-6, Z' = 1, CPU only. Written after the owner asked why any molecule should be searched twice; it replaces
`day26main7_dec26` as the proposal.

- **Molecules (`select_mols.py`):** rigid molecules of pool v1 with one or two CH3, OH, NH2 or SH groups, the kind waves
  1-3 left out. Split `train` only; no skeleton of Day-1000, of waves 1-3's candidates or of a held-out row. One
  stereoisomer per skeleton. The groups are held in the orientation of the lowest MMFF conformer found, as the rest of the molecule is.
- **Not like the benchmark:** Day's molecules carry no CH3 or OH group. Not known: how well what is learned here carries over.
- **Energies:** exp-6 with a 10 A cutoff and its 1 A switch, as waves 1-3; not checked against 13 A.
- **Cost:** about 475 core-hours of search (+-50%) and about 25 of molecule building; about 35 GB on scratch.
- **Names, seeds, folder:** runs `day26n7sg<g>_c<k>`, seeds from 1.1e13, data under
  `/scratch/mk8347/data/crystal_datasets/conditional/day26new7_dec26/`.
- **Unattended (`launch.sh`):** molecule build (10 h limit), a second try that finishes a broken build, then 5 search
  arrays (175 jobs, 2 h limit each), each with one second try that skips finished tasks. Nothing resubmits itself.
  The searches start once both builds have ended; without a finished build they stop at once. Safe to launch again once no `d26n7` job is queued.
- **Kept:** `<run>_slim.pt` holds every recorded relaxation step with its energy and gradient.

Launch (cluster login node):

    cd /scratch/mk8347/projects/gfn_cond/MXtalTools && git pull && bash configs/crystal_searches/day26new7_dec26/launch.sh

**Not built:** the store.
