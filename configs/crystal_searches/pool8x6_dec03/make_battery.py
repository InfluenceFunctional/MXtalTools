"""
pool8x6_dec03: the eLJ pool8 search batteries (pool8_nov09 P-1; pool8sg_nov15 P2_1/c, P2_12_12_1, Pbca) repeated under
the fitted exp-6 force field (owner, 2026-12-03: a one-to-one drop-in for the eLJ prior, same molecules, groups and
starts). Same 72,464 pool8 molecules and 2,899 chunks of 25, Z' = 1, 100 random starts per molecule, streaming searches
in the endpoint (ball) mode with every descent state recorded, CPU only. Task k of group g searches chunk k in g alone,
run name pool8x6sg<g>_c<k>, opt_seed SEED_BASE + g x 1e10 + k x 1e6.

What differs from the eLJ batteries (task_cfg asserts every other key equal to pool8_nov09's task 0):
  * energy: every stage optim_target 'exp6' with exp6_kwargs {params: this folder's tuned_v2.json on the cluster,
    charges: mmff, envelope: null} (exp-6 + shifted-force Coulomb, kJ/mol per molecule; sharp cutoff; the parameter set the owner accepted
    2026-12-03, byte-identical to gfn-diffusion energy_sampling/energies/exp6_params/tuned_v2.json, sha256 below);
  * minima.kT = RT at 300 K in kJ/mol (2.4943 kJ/mol), and the bfgs stage's early_stop_kT the same; eLJ's search kT
    (6.8595 raw units) times the trainer's eLJ scale 0.36358 is the same physical kT, so fmax (kT/A) and every
    kT-valued setting keep their physical meaning;
  * the bfgs stage's energy_noise 3e-3 kT (eLJ: 1e-4): exp-6's float32 energy is noisy at ~1e-3 kT, and below it the
    slope test rejected two thirds of the steps near each minimum (dev box, 2026-12-02: BFGS trials per start 175 ->
    95, wall per start 2.5x -> 1.15x eLJ);
  * minima.check false: a new endpoint is added to the library without the Hessian check or saddle descent (on 4,987
    pool8 eLJ P-1 starts the check took 6% of evaluations and its saddle descents reached 24 low minima no other start
    reached, where the same evaluations as random starts would reach about 64).
Molecules: pool8_nov09's chunk files less the 1,039 molecules of excluded_charges.tsv (filter_mols.py), so 71,425.
Molecule frames and handedness are as in pool8sg_nov15 (README there): the chunk files are read unchanged, every
start has handedness +1, and the job refuses to run unless the frame rule is the one the pool8 molecules were built
with.

    python make_battery.py     # writes tasks/sg<g>/<k>.yaml, INDEX.tsv, submit_sg<g>.sbatch, band_sg<g>.sbatch
"""
import hashlib
import math
import sys
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
POOL8 = HERE.parent / 'pool8_nov09'
BASE = HERE.parent / 'minima_stream' / 'mipcas_elj_balls.yaml'
NAME = 'pool8x6_dec03'
#: space group -> (Hermann-Mauguin symbol, wall time per search job of 8 tasks side by side). eLJ took 25 min per task
#: on the cluster (Xeon 8592+); exp-6 with this folder's settings ran 1.15-1.5x eLJ's wall per start on the dev box,
#: plus the band step (< 5 min per task).
GROUPS = {2: ('P-1', '03:00:00'), 14: ('P2_1/c', '03:00:00'), 19: ('P2_12_12_1', '03:00:00'),
          61: ('Pbca', '03:00:00')}
N_CHUNKS, LAST_CHUNK_SIZE, CHUNK_SIZE = 2899, 14, 25
CLUSTER_MXT = '/scratch/mk8347/projects/gfn_cond/MXtalTools'
DATA = f'/scratch/mk8347/data/crystal_datasets/conditional/{NAME}'
#: pool8_nov09's chunk k less the molecules of excluded_charges.tsv (filter_mols.py, run once on the cluster before the
#: searches): molecules whose MMFF charges cannot be computed from their SMILES would raise inside the search
MOL_PATH = DATA + '/mols/pool8x6_mols_chunk{k}.pt'
PARAMS = 'tuned_v2.json'
PARAMS_SHA256 = '8ce4120859f23c39c887d4d3aa22dfb838fa1e831e583aa0c28f762b29df8ea1'
CLUSTER_PARAMS = f'{CLUSTER_MXT}/configs/crystal_searches/{NAME}/{PARAMS}'
KT = 8.314462618e-3 * 300.0    # RT at 300 K, kJ/mol
ENERGY_NOISE = 3e-3            # kT; exp-6's float32 noise floor (module docstring)
NUM_SAMPLES = 100              # random starts per molecule (as the eLJ batteries)
SLOTS = 50                     # starts in flight on one core (= batch_size)
TASKS_PER_JOB = 8              # tasks run side by side in one job, one core each
CONCURRENT = 100               # array throttle per group: jobs at once
SEED_BASE = 1_000_000_000_000  # above pool8_nov09 (2e11 + ...) and pool8sg_nov15 (3e11 + 61 x 1e10 + ... < 9.2e11)
SEED_GROUP = 10_000_000_000    # group g's tasks use SEED_BASE + g x 1e10 + k x 1e6
TEMPLATE_KEYS = ('@SG@', '@SYMBOL@', '@TIME@', '@ARRAY@', '@TASKS_PER_JOB@', '@N_TASKS@')
EXP6_STAGE_KEYS = {'optim_target', 'exp6_kwargs', 'energy_noise', 'early_stop_kT'}   # the keys task_cfg changes


def out_dir(sg):
    return f'{DATA}/search/sg{sg}'


def chunk_sizes():
    """Molecules per chunk after the exclusions (filter_mols.excluded)."""
    import filter_mols
    sizes = [CHUNK_SIZE] * (N_CHUNKS - 1) + [LAST_CHUNK_SIZE]
    for c in filter_mols.excluded().values():
        sizes[c] -= 1
    assert min(sizes) > 0
    return sizes


def task_cfg(sg, k, *, mol_path=None, out=None, num_samples=NUM_SAMPLES, slots=SLOTS, params=CLUSTER_PARAMS):
    """Task k of group sg: pool8_nov09's task config in group sg under exp-6 (module docstring). mol_path / out /
    num_samples / slots / params override for a local smoke run."""
    cfg = yaml.safe_load(BASE.read_text())
    cfg.update(device='cpu', mol_path=mol_path or MOL_PATH.format(k=k), out_dir=out or out_dir(sg),
               run_name=f'pool8x6sg{sg}_c{k}', sampling_mode='all', mols_to_sample=0, num_samples=num_samples,
               batch_size=slots, sgs_to_search=[int(sg)], opt_seed=SEED_BASE + int(sg) * SEED_GROUP + k * 1_000_000,
               force_restart_run=False)
    cfg['stream'].update(slots=slots, stop_p=None, basin_set=False, seeds=None, quota=None)
    cfg['minima'].update(kT=KT, check=False)
    for st in cfg['opt']:
        assert st['optim_target'] == 'elj' and st['centroid_boundary'] == 'wrap'
        st['optim_target'] = 'exp6'
        # sharp cutoff, named (exp6_ff.search_exp6_envelope): the battery ran sharp, and its re-runs (carry_dec14) compare
        # with its store, so they score the same energy
        st['exp6_kwargs'] = {'params': params, 'charges': 'mmff', 'envelope': None}
        if st['optimizer_func'] == 'bfgs':
            st['energy_noise'] = ENERGY_NOISE
            st['early_stop_kT'] = KT
    assert cfg['minima']['polish'] == 'none' and cfg['stream']['trajectories'] is not None
    assert cfg['zp_to_search'] == [1], "Z' > 1 draws a random handedness per unit"
    assert cfg['init_sample_method'] == 'random' and cfg['init_reduced'] is True
    assert cfg['opt'][-1]['optimizer_func'] == 'bfgs' and 'fmax' in cfg['opt'][-1]
    return cfg


def same_as_pool8(cfg):
    """Every setting but the ones this battery changes equals pool8_nov09's task 0 (asserted, not assumed)."""
    ref = yaml.safe_load((POOL8 / 'tasks' / '0.yaml').read_text())
    changed = {'mol_path', 'out_dir', 'run_name', 'sgs_to_search', 'opt_seed', 'minima', 'opt'}
    for key in set(ref) | set(cfg):
        if key not in changed:
            assert ref.get(key) == cfg.get(key), f'{key}: {cfg.get(key)!r} differs from pool8_nov09 {ref.get(key)!r}'
    m_ref, m = dict(ref['minima']), dict(cfg['minima'])
    assert {k: v for k, v in m.items() if k not in ('kT', 'check')} == {k: v for k, v in m_ref.items() if k != 'kT'}
    assert len(ref['opt']) == len(cfg['opt'])
    for a, b in zip(ref['opt'], cfg['opt']):
        assert {k: v for k, v in a.items() if k not in EXP6_STAGE_KEYS} == \
               {k: v for k, v in b.items() if k not in EXP6_STAGE_KEYS}, (a, b)


def _strings(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)
    elif isinstance(node, str):
        yield node


def render(template, sg, jobs):
    sym, wall = GROUPS[sg]
    text = (HERE / template).read_text(encoding='utf-8')
    for k, v in zip(TEMPLATE_KEYS, (str(sg), sym, wall, f'0-{jobs - 1}%{CONCURRENT}', str(TASKS_PER_JOB),
                                     str(N_CHUNKS))):
        text = text.replace(k, v)
    assert not re.search(r'@[A-Z_]+@', text), f'{template}: unfilled placeholder'
    return text


def main():
    assert hashlib.sha256((HERE / PARAMS).read_bytes()).hexdigest() == PARAMS_SHA256, f'{PARAMS} is not the accepted set'
    sizes = chunk_sizes()
    jobs = math.ceil(N_CHUNKS / TASKS_PER_JOB)
    rows = ['sg\ttask\tchunk\tmolecules\tstarts\trun_name\topt_seed\tmol_path']
    seeds, names = set(), set()
    for sg in GROUPS:
        cfgs = [task_cfg(sg, k) for k in range(N_CHUNKS)]
        same_as_pool8(cfgs[0])
        d = HERE / 'tasks' / f'sg{sg}'
        d.mkdir(parents=True, exist_ok=True)
        for stale in d.glob('*.yaml'):
            stale.unlink()
        for k, (cfg, n) in enumerate(zip(cfgs, sizes)):
            (d / f'{k}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8', newline='\n')
            rows.append(f"{sg}\t{k}\t{k}\t{n}\t{n * NUM_SAMPLES}\t{cfg['run_name']}\t{cfg['opt_seed']}\t"
                        f"{cfg['mol_path']}")
            seeds.add(cfg['opt_seed'])
            names.add(cfg['run_name'])
            for v in _strings(cfg):
                assert ':' not in v[:3] and '\\' not in v, f"local path in {cfg['run_name']}: {v!r}"
            assert cfg['mol_path'].startswith('/scratch/') and cfg['out_dir'].startswith('/scratch/')
        for tmpl, name in (('submit_template.sbatch', f'submit_sg{sg}.sbatch'),
                           ('band_template.sbatch', f'band_sg{sg}.sbatch')):
            (HERE / name).write_text(render(tmpl, sg, jobs if tmpl.startswith('submit') else
                                            math.ceil(N_CHUNKS / 64)), encoding='utf-8', newline='\n')
    (HERE / 'INDEX.tsv').write_text('\n'.join(rows) + '\n', encoding='utf-8', newline='\n')

    n_tasks = N_CHUNKS * len(GROUPS)
    assert len(names) == n_tasks and len(seeds) == n_tasks, 'run names or seeds collide'
    blocks = math.ceil(NUM_SAMPLES / min(SLOTS, NUM_SAMPLES))
    assert CHUNK_SIZE * blocks * 10_000 < 1_000_000, "a task could reach the next task's seeds"
    assert N_CHUNKS * 1_000_000 < SEED_GROUP, "a group's tasks could reach the next group's seeds"
    assert SEED_BASE > 300_000_000_000 + 61 * SEED_GROUP + N_CHUNKS * 1_000_000, 'seeds overlap pool8sg_nov15'
    print(f'wrote {n_tasks} task configs ({len(GROUPS)} groups x {N_CHUNKS}), INDEX.tsv, '
          f'{len(GROUPS)} search and band job scripts; per group {jobs} jobs of {TASKS_PER_JOB} tasks, '
          f'--array=0-{jobs - 1}%{CONCURRENT}; {sum(sizes):,} molecules x {NUM_SAMPLES} starts x {len(GROUPS)} '
          f'groups = {sum(sizes) * NUM_SAMPLES * len(GROUPS):,} starts')


if __name__ == '__main__':
    main()
