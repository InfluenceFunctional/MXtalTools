"""
day26_dec21: exp-6 crystal searches on larger rigid molecules in the 26 space groups of the Day-1000 landscapes, as
training data for the Day benchmark (owner direction 2026-12-21: larger, still rigid molecules and all of Day's
space groups). Z' = 1, CPU only.

Numbers: a design file (JSON; design_dec22.json is the owner's choice, 2026-12-22):
  blocks           B, the number of blocks;
  groups_per_mol   k, the space groups each molecule is searched in;
  mols_per_group   molecules searched in each group over all blocks: one number for every group, or {group: n};
  starts           random starts per molecule in each group: one number, or {group: n}.
Every group's molecule count must split into B blocks of whole chunks (CHUNK_SIZE molecules), and a block holds
sum_g mols_per_group[g] / (B k) molecules.

Molecules: candidates.tsv.gz (select_mols.py: the Day-like rigid skeletons of training pool v1, Day's own removed,
split v2), built on the cluster by build_mols.py into chunks of CHUNK_SIZE in candidate order; block b is the next
C chunks (C = chunks per block).

Design: one task per (chunk, group); a chunk's CHUNK_SIZE molecules are searched together in each of its k groups,
with that group's starts. Within block b, group g is dealt to exactly mols_per_group[g] / (B CHUNK_SIZE) chunks and no
chunk gets a group twice (assign_groups: the multiset of group slots in seeded random order, then any chunk holding a
group twice swaps a slot with another chunk). The assignment of block b depends only on (SEED, b, the design), so
every block alone is a complete random sample of the design with the design's per-group shares, and running can
stop after any block. Molecules of one chunk share their groups.

Every search setting is pool8x6_dec03's task config (its task_cfg, asserted there equal to the eLJ batteries' in every
other key: exp-6 tuned_v2 with MMFF charges from the SMILES, rprop then bfgs, endpoint mode, every descent state
recorded), except:
  * exp6_kwargs.envelope ENVELOPE (1.0 A; owner rule 2026-12-14: the exp-6 cutoff switch on for every future search;
    pool8x6_dec03 ran sharp);
  * num_samples = the group's starts;
  * the molecule files, run names (day26sg<g>_c<k>) and seeds (SEED_BASE + g x SEED_GROUP + k x CHUNK_STRIDE);
  * the params path: this folder's copy of tuned_v2.json (sha256 checked, the same bytes as pool8x6_dec03's).
After the search a task runs pool8_nov09's slim_outputs.py and pool8x6_dec03's net_from_slim.py (the store's row
source, 0.2 A net within 10 kT), so no separate net pass is needed; the slim (descent states with energies and
gradients) is kept unless DELETE_SLIM=1. Within a block, tasks are ordered by estimated cost (S_PER_START x starts),
longest first, so the TASKS_PER_JOB tasks of one job take similar times.

    python make_battery.py design_dec22.json --dry_run       # counts and estimated cost, nothing written
    python make_battery.py DESIGN.json                       # writes tasks/b<b>/<i>.yaml, INDEX.tsv,
                                                             # submit_b<b>.sbatch, mols.sbatch, settings.json
"""
import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
STORE = HERE.parent / 'pool8x6_dec03'
sys.path.insert(0, str(STORE))   # the pool8x6 battery maker imports its folder's filter_mols


def _load_store():
    """pool8x6_dec03's make_battery.py (task_cfg, parameter checks), loaded by path: it shares this file's name."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('pool8x6_dec03_make_battery', STORE / 'make_battery.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


store = _load_store()

NAME = 'day26_dec21'
#: Day-1000's 26 space groups (gfn-diffusion eval/exp6_calibration/common.py SGS)
GROUPS = (1, 2, 4, 5, 7, 9, 13, 14, 15, 18, 19, 20, 29, 33, 43, 56, 60, 61, 76, 86, 88, 96, 145, 148, 154, 169)
CHUNK_SIZE = 25
ENVELOPE = 1.0                 # A
SEED = 20261221                # group assignment
SEED_BASE = 3_000_000_000_000  # above trainmol_dec15 (2e12 + 61 x 1e10 + 6 x 1e8 + ... < 2.62e12)
SEED_GROUP = 10_000_000_000
CHUNK_STRIDE = 5_000_000       # a task's start batches use opt_seed + 1e4 x batch (CHUNK_SIZE x ceil(starts / slots) batches)
TASKS_PER_JOB = 8              # tasks side by side in one job, one core each
CONCURRENT = 100               # array throttle per block: jobs at once
#: memory per job of TASKS_PER_JOB tasks: a full task (2,500 starts, group 43) holds about 5 GB, growing over its run
#: (job 27663900, 2026-12-22: 20-24 GB in Slurm's record with 4-5 tasks left), so 8 need about 40 GB. At 24G that job
#: lost 4 of its 8 tasks to the memory limit; pool8_nov09 lost one at 32G. A 100-start run's 1.67 GB is no guide.
JOB_MEM = '64G'
#: estimated cluster seconds per start by group (README, Cost): the dev box's one-core rate on 4 Day-size candidates
#: x 25 starts (2026-12-21) times 1.5, pool8x6_dec03's cluster-to-dev-box ratio (0.97 vs ~0.65 s per start); an
#: untimed group takes DEFAULT_S_PER_START, the timed non-43 groups' top rate. Sets the task order and the wall time:
#: the longest task of a block at this rate, plus NET_S, times WALL_MARGIN
S_PER_START = {2: 1.16, 14: 1.25, 43: 1.87, 61: 1.14, 148: 1.12, 169: 0.84}
DEFAULT_S_PER_START = 1.25
NET_S = 900
WALL_MARGIN = 2.0
CLUSTER_MXT = store.CLUSTER_MXT
DATA = f'/scratch/mk8347/data/crystal_datasets/conditional/{NAME}'
MOL_PATH = DATA + '/mols/day26_mols_chunk{k}.pt'
PARAMS = 'tuned_v2.json'
CLUSTER_PARAMS = f'{CLUSTER_MXT}/configs/crystal_searches/{NAME}/{PARAMS}'
TEMPLATE_KEYS = ('@BLOCK@', '@TIME@', '@MEM@', '@ARRAY@', '@TASKS_PER_JOB@', '@N_TASKS@')


def per_group(v, what):
    """{group: int} from one number or a {group: n} mapping covering exactly the 26 groups."""
    if isinstance(v, (int, float)):
        return {g: int(v) for g in GROUPS}
    d = {int(g): int(n) for g, n in v.items()}
    if set(d) != set(GROUPS):
        raise SystemExit(f'{what}: groups {sorted(set(GROUPS) - set(d))} missing, {sorted(set(d) - set(GROUPS))} extra')
    return d


def read_design(path):
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    des = dict(blocks=int(d['blocks']), groups_per_mol=int(d['groups_per_mol']),
               mols_per_group=per_group(d['mols_per_group'], 'mols_per_group'), starts=per_group(d['starts'], 'starts'))
    B, k = des['blocks'], des['groups_per_mol']
    bad = [g for g, n in des['mols_per_group'].items() if n % (B * CHUNK_SIZE)]
    if bad:
        raise SystemExit(f'mols_per_group must be a multiple of blocks x {CHUNK_SIZE} = {B * CHUNK_SIZE}: groups {bad}')
    slots = sum(des['mols_per_group'].values()) // (B * CHUNK_SIZE)   # chunk-group slots per block
    if slots % k:
        raise SystemExit(f'a block has {slots} chunk-group slots, not a multiple of groups_per_mol {k}')
    des['chunks_per_block'] = slots // k
    if max(des['mols_per_group'].values()) // (B * CHUNK_SIZE) > des['chunks_per_block']:
        raise SystemExit('a group would need more chunks than a block holds: raise groups_per_mol or balance the groups')
    des['mols_per_block'] = des['chunks_per_block'] * CHUNK_SIZE
    return des


def assign_groups(block, n_chunks, counts, k):
    """[n_chunks] tuples of k distinct groups for block ``block``, group g in exactly counts[g] of them."""
    rng = random.Random(f'{SEED}:{block}:{n_chunks}:{k}:{sorted(counts.items())}')
    seq = [g for g in sorted(counts) for _ in range(counts[g])]
    assert len(seq) == n_chunks * k
    rng.shuffle(seq)
    for _ in range(100):
        clean = True
        for c in range(n_chunks):
            lo, hi = c * k, (c + 1) * k
            for i in range(lo, hi):
                if seq[i] not in seq[lo:i]:
                    continue
                clean = False
                js = list(range(len(seq)))
                rng.shuffle(js)
                for j in js:
                    cj = j // k
                    if cj == c:
                        continue
                    other = seq[cj * k:(cj + 1) * k]
                    if seq[j] not in seq[lo:hi] and seq[i] not in other:
                        seq[i], seq[j] = seq[j], seq[i]
                        break
        if clean:
            break
    out = [tuple(sorted(seq[c * k:(c + 1) * k])) for c in range(n_chunks)]
    assert all(len(set(t)) == k for t in out), f'block {block}: a chunk holds a group twice'
    assert Counter(seq) == Counter(counts), 'counts changed'
    return out


def design_tasks(des):
    """[(block, chunk, group)] for every task, in block, chunk, group order."""
    B, C, k = des['blocks'], des['chunks_per_block'], des['groups_per_mol']
    counts = {g: n // (B * CHUNK_SIZE) for g, n in des['mols_per_group'].items()}
    tasks = []
    for b in range(B):
        for j, gs in enumerate(assign_groups(b, C, counts, k)):
            tasks += [(b, b * C + j, g) for g in gs]
    return tasks


def task_cfg(sg, k, *, starts, mol_path=None, out=None, slots=store.SLOTS, params=CLUSTER_PARAMS):
    """Chunk k in group sg (module docstring); the keyword arguments override for a local smoke run."""
    cfg = store.task_cfg(sg, 0, mol_path=mol_path or MOL_PATH.format(k=k), out=out or f'{DATA}/search/sg{sg}',
                         num_samples=starts, slots=slots, params=params)
    cfg.update(run_name=f'day26sg{sg}_c{k}', opt_seed=SEED_BASE + sg * SEED_GROUP + k * CHUNK_STRIDE)
    for st in cfg['opt']:
        st['exp6_kwargs'] = dict(st['exp6_kwargs'], envelope=ENVELOPE)
    assert cfg['stream']['trajectories'] is not None
    return cfg


def rate(g):
    return S_PER_START.get(g, DEFAULT_S_PER_START)


def task_seconds(g, starts):
    return CHUNK_SIZE * starts * rate(g)


def wall_time(seconds):
    h = min(int(math.ceil((seconds + NET_S) * WALL_MARGIN / 3600)), 48)
    return f'{h:02d}:00:00'


def render(template, block, n_tasks, longest_s):
    jobs = math.ceil(n_tasks / TASKS_PER_JOB)
    text = (HERE / template).read_text(encoding='utf-8')
    for key, v in zip(TEMPLATE_KEYS, (str(block), wall_time(longest_s), JOB_MEM, f'0-{jobs - 1}%{CONCURRENT}',
                                      str(TASKS_PER_JOB), str(n_tasks))):
        text = text.replace(key, v)
    assert not re.search(r'@[A-Z_]+@', text), f'{template}: unfilled placeholder'
    return text


def summary(des, tasks):
    st = des['starts']
    n_tasks = Counter(g for _, _, g in tasks)
    starts = {g: n_tasks[g] * CHUNK_SIZE * st[g] for g in GROUPS}
    core_h = {g: starts[g] * rate(g) / 3600 for g in GROUPS}
    tot_s, tot_h = sum(starts.values()), sum(core_h.values())
    lines = [f"{des['blocks']} blocks x {des['mols_per_block']:,} molecules = {des['blocks'] * des['mols_per_block']:,} "
             f"molecules, each in {des['groups_per_mol']} groups; {len(tasks):,} tasks; {tot_s:,} starts "
             f"({tot_s // des['blocks']:,} per block); ~{tot_h:,.0f} core-hours at S_PER_START "
             f"({tot_h / des['blocks']:,.0f} per block)",
             'group: molecules, starts per molecule, starts, core-hours']
    lines += [f'  {g:3d}: {des["mols_per_group"][g]:6,} {st[g]:5d} {starts[g]:10,} {core_h[g]:8,.0f}' for g in GROUPS]
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('design')
    ap.add_argument('--dry_run', action='store_true')
    a = ap.parse_args()
    assert hashlib.sha256((HERE / PARAMS).read_bytes()).hexdigest() == store.PARAMS_SHA256, f'{PARAMS} is not tuned_v2'
    des = read_design(a.design)
    tasks = design_tasks(des)
    n_chunks = des['blocks'] * des['chunks_per_block']
    for g, s in des['starts'].items():
        batches = math.ceil(s / min(store.SLOTS, s))
        assert CHUNK_SIZE * batches * 10_000 < CHUNK_STRIDE, f"group {g}: a task could reach the next chunk's seeds"
    assert n_chunks * CHUNK_STRIDE < SEED_GROUP, "a group's tasks could reach the next group's seeds"
    print(summary(des, tasks))
    if a.dry_run:
        return
    rows = ['block\ttask\tsg\tchunk\tmolecules\tstarts\trun_name\topt_seed\tmol_path\tconfig']
    seeds, names = set(), set()
    for b in range(des['blocks']):
        d = HERE / 'tasks' / f'b{b}'
        d.mkdir(parents=True, exist_ok=True)
        for stale in d.glob('*.yaml'):
            stale.unlink()
        mine = sorted((t for t in tasks if t[0] == b), key=lambda t: (-task_seconds(t[2], des['starts'][t[2]]), t[1], t[2]))
        for i, (_, k, g) in enumerate(mine):
            cfg = task_cfg(g, k, starts=des['starts'][g])
            # every key but the changed ones (and the group's starts) equals the eLJ batteries'
            store.same_as_pool8(dict(cfg, num_samples=store.NUM_SAMPLES))
            (d / f'{i}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8', newline='\n')
            rows.append(f"{b}\t{i}\t{g}\t{k}\t{CHUNK_SIZE}\t{CHUNK_SIZE * des['starts'][g]}\t{cfg['run_name']}\t"
                        f"{cfg['opt_seed']}\t{cfg['mol_path']}\ttasks/b{b}/{i}.yaml")
            seeds.add(cfg['opt_seed'])
            names.add(cfg['run_name'])
        longest = max(task_seconds(g, des['starts'][g]) for _, _, g in mine)
        (HERE / f'submit_b{b}.sbatch').write_text(render('submit_template.sbatch', b, len(mine), longest),
                                                 encoding='utf-8', newline='\n')
    for stale in HERE.glob('submit_b*.sbatch'):
        if int(stale.stem[len('submit_b'):]) >= des['blocks']:
            stale.unlink()
    assert len(names) == len(tasks) and len(seeds) == len(tasks), 'run names or seeds collide'
    text = (HERE / 'mols_template.sbatch').read_text(encoding='utf-8')
    text = text.replace('@BLOCKS@', str(des['blocks'])).replace('@MOLS_PER_BLOCK@', str(des['mols_per_block']))
    assert not re.search(r'@[A-Z_]+@', text)
    (HERE / 'mols.sbatch').write_text(text, encoding='utf-8', newline='\n')
    (HERE / 'INDEX.tsv').write_text('\n'.join(rows) + '\n', encoding='utf-8', newline='\n')
    (HERE / 'settings.json').write_text(json.dumps(dict(design=a.design, **des, chunk_size=CHUNK_SIZE,
                                                        envelope=ENVELOPE, seed=SEED, job_mem=JOB_MEM,
                                                        s_per_start=S_PER_START), indent=1, default=str) + '\n',
                                        encoding='utf-8')
    print(f"wrote tasks/b0..b{des['blocks'] - 1}, submit_b*.sbatch, mols.sbatch, INDEX.tsv, settings.json")


if __name__ == '__main__':
    main()
