"""
trainmol_dec15: intensive exp-6 crystal searches on 6 pool8 molecules the exp6_dec11 runs trained on (molecules.tsv,
select_mols.py), as references for the Day benchmark's train-versus-held-out comparison (owner, 2026-12-15: the Day
molecules are held out, so a few training molecules show the gap a model that converges without overfitting would
close). Same four space groups as the store (P-1 2, P2_1/c 14, P2_12_12_1 19, Pbca 61), Z' = 1, CPU only.

Each task is one molecule in one group, BLOCK random starts; molecule i in group g runs STARTS / BLOCK tasks (blocks),
run name trainmol<i>_sg<g>_b<b>. Every setting is pool8x6_dec03's task config (its task_cfg, asserted there equal to
the eLJ batteries' in every other key), except:
  * exp6_kwargs.envelope 1.0 A (owner, 2026-12-14: envelope on for future search; the store and the exp6_dec11 runs
    used the sharp cutoff, which moved 30 lijfug reference minima by at most 0.05 kJ/mol, 2026-12-15);
  * stream.trajectories null: no descent states recorded; a task writes its endpoints (<run>.pt) and its minima library
    (<run>_minima.pt), which is what the benchmark reference is built from, so no slim or band step;
  * num_samples BLOCK on a one-molecule file; opt_seed SEED_BASE + g x 1e10 + i x 1e8 + b x 1e6.

    python make_battery.py --starts N     # writes tasks/<task>.yaml, INDEX.tsv, submit.sbatch; N a multiple of BLOCK
"""
import argparse
import csv
import hashlib
import math
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
STORE = HERE.parent / 'pool8x6_dec03'
sys.path.insert(0, str(STORE))   # the store builder imports its folder's filter_mols


def _load_store():
    """pool8x6_dec03's make_battery.py (task_cfg, parameter checks), loaded by path: it shares this file's name."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('pool8x6_dec03_make_battery', STORE / 'make_battery.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


store = _load_store()

NAME = 'trainmol_dec15'
GROUPS = (2, 14, 19, 61)
BLOCK = 2500                   # starts per task: ~0.7 core-hour at the store's cluster rate (2,500 starts per 31-45 min task)
TASKS_PER_JOB = 8              # tasks side by side in one job, one core each
WALL = '03:00:00'
ENVELOPE = 1.0                 # A
DATA = f'/scratch/mk8347/data/crystal_datasets/conditional/{NAME}'
MOL_PATH = DATA + '/mols/trainmol_{i}.pt'
CLUSTER_PARAMS = store.CLUSTER_PARAMS   # pool8x6_dec03's copy of tuned_v2.json (sha256 checked there)
SEED_BASE = 2_000_000_000_000  # above pool8x6_dec03 (1e12 + 61 x 1e10 + 2,899 x 1e6 < 1.62e12)


def molecules():
    with open(HERE / 'molecules.tsv', newline='') as fh:
        return list(csv.DictReader(fh, delimiter='\t'))


def task_cfg(i, sg, b, *, mol_path=None, out=None, num_samples=BLOCK, slots=store.SLOTS, params=CLUSTER_PARAMS):
    """Block b of molecule i in group sg (module docstring); the keyword arguments override for a local smoke run."""
    cfg = store.task_cfg(sg, 0, mol_path=mol_path or MOL_PATH.format(i=i), out=out or f'{DATA}/search/sg{sg}',
                         num_samples=num_samples, slots=slots, params=params)
    cfg.update(run_name=f'trainmol{i}_sg{sg}_b{b}', opt_seed=SEED_BASE + sg * 10_000_000_000 + i * 100_000_000
               + b * 1_000_000)
    cfg['stream']['trajectories'] = None
    for st in cfg['opt']:
        st['exp6_kwargs'] = dict(st['exp6_kwargs'], envelope=ENVELOPE)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--starts', type=int, required=True, help='random starts per molecule per space group')
    a = ap.parse_args()
    assert a.starts % BLOCK == 0, f'--starts must be a multiple of {BLOCK}'
    assert hashlib.sha256((STORE / store.PARAMS).read_bytes()).hexdigest() == store.PARAMS_SHA256
    mols, blocks = molecules(), a.starts // BLOCK
    assert blocks * 1_000_000 <= 100_000_000 and len(mols) * 100_000_000 <= 10_000_000_000, 'seed ranges overlap'
    assert math.ceil(BLOCK / store.SLOTS) * 10_000 < 1_000_000, "a task could reach the next task's seeds"
    d = HERE / 'tasks'
    d.mkdir(exist_ok=True)
    for stale in d.glob('*.yaml'):
        stale.unlink()
    rows, t = ['task\tmolecule\tkey\tsg\tblock\tstarts\trun_name\topt_seed'], 0
    for i, m in enumerate(mols):
        for sg in GROUPS:
            for b in range(blocks):
                cfg = task_cfg(i, sg, b)
                (d / f'{t}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8', newline='\n')
                rows.append(f"{t}\t{i}\t{m['key']}\t{sg}\t{b}\t{BLOCK}\t{cfg['run_name']}\t{cfg['opt_seed']}")
                t += 1
    (HERE / 'INDEX.tsv').write_text('\n'.join(rows) + '\n', encoding='utf-8', newline='\n')
    jobs = math.ceil(t / TASKS_PER_JOB)
    text = (HERE / 'submit_template.sbatch').read_text(encoding='utf-8')
    for k, v in (('@TIME@', WALL), ('@ARRAY@', f'0-{jobs - 1}'), ('@TASKS_PER_JOB@', str(TASKS_PER_JOB)),
                 ('@N_TASKS@', str(t))):
        text = text.replace(k, v)
    assert not re.search(r'@[A-Z_]+@', text)
    (HERE / 'submit.sbatch').write_text(text, encoding='utf-8', newline='\n')
    print(f'{len(mols)} molecules x {len(GROUPS)} groups x {a.starts:,} starts = {len(mols) * len(GROUPS) * a.starts:,} '
          f'starts in {t} tasks of {BLOCK}; {jobs} jobs of {TASKS_PER_JOB}, --array=0-{jobs - 1}')


if __name__ == '__main__':
    main()
