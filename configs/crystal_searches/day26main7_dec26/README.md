# day26main7_dec26

**Not submitted; replaced as the proposal by `day26new7_dec26` (new molecules) on 2026-12-26.** The molecules of day26 waves 1-3, searched again
in the 7 space groups that hold 78% of the Day benchmark's low-energy structures: 2, 4, 14, 15, 19, 33, 61. Exp-6,
Z' = 1, CPU only, 10 random starts per molecule and group.

- **Design (`make_battery.py`):** a pass gives every molecule chunk one of the 7 groups, dealt evenly within each wave,
  never one it was searched in before. Pass 1: 104,000 molecules (101,165 training, 2,835 held out), 14,800 to 14,950 per
  group. Pass 2 gives each a second group.
- **No molecule build:** tasks read the three waves' own molecule files, so a molecule keeps its geometry. `launch.sh`
  refuses if any of the 2,600 files is missing.
- **Held-out molecules** (wave 1's) are searched too. The split table keeps them out of training; whether they join the
  test set is a choice for the store build.
- **Names, seeds, folder:** runs `day26m7sg<g>_c<k>`; seeds 9e12 + g x 1e10 + (pass x 2,600 + k) x 1.25e6; data under
  `/scratch/mk8347/data/crystal_datasets/conditional/day26main7_dec26/`. INDEX.tsv names each task's wave and chunk.
- **Cost per pass:** about 350 core-hours (estimate, +-50%, before start-up time), 325 jobs of 8 cores (at most 100 at
  once, 2 h limit each), about 23 GB (21 of search files, 2 of nets).
- **If something fails:** jobs are independent and never resubmit themselves, so a failed one only leaves its up to 8
  tasks undone. Run the same line again once no `d26m7` job is queued: finished tasks are skipped.
- **What is kept:** `<run>_slim.pt` holds every recorded relaxation step with its energy and the gradient over cell and
  pose, plus the molecules, so the full unit cell can be rebuilt without the trainer's coordinates.

Launch (cluster login node), pass 1 or both:

    cd /scratch/mk8347/projects/gfn_cond/MXtalTools && git pull && bash configs/crystal_searches/day26main7_dec26/launch.sh 1
    cd /scratch/mk8347/projects/gfn_cond/MXtalTools && git pull && bash configs/crystal_searches/day26main7_dec26/launch.sh 1 2

**Open, the owner's:** energies use exp-6 with a 10 A cutoff and its 1 A switch, as waves 1-3. Whether 13 A changes the
ranking on Day molecules has not been measured (on hold since 2026-12-22).

**Saddles:** the search takes no Hessian (`minima.check: false`), so none is searched for or labelled. Relaxation steps
that pass near one are kept by the net like any other step, inside its 10 kT band.

**Not built:** the store. `day26_two_waves_dec23/combine.py` (gfn-diffusion) refuses parts that share molecules, which
these do.
