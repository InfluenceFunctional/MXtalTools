"""The battery's candidate molecules, in one fixed random order: candidates.tsv.gz (run once, on the dev box, where the
pool files are).

Eligible: rows of GFN training pool v1 (pool_v1.csv.gz: one row per InChIKey -SRel -FixedH, stereoisomers enumerated,
Day-1000 skeletons already removed) that
  * have a skeleton (InChIKey first block, ik14) of the Day-like pool v0 (daylike_pool_v0.csv.gz: C/H/N/O/F, MW < 230,
    no rotatable bond, no CH3/OH/NH2/SH rotor group; gfn-diffusion docs/results/day-landscape-condition-sets-2026-11-02.md),
  * are themselves rigid in the v1 columns (n_rot 0 and rotor 0: a few v1 tautomers of a v0 skeleton carry a rotor),
  * share neither skeleton nor stereo-free SMILES with any Day-1000 molecule (day_keys.csv: perceived and CSD forms;
    checked again here, on top of v1's own exclusion),
  * have a split in the fixed split v2 (pool_v1_split.csv.gz: train / heldout_random / heldout_scaffold, 2026-11-20,
    the split the pool8x6 store uses).
Order: skeletons in a seeded random order (seed below), and for each skeleton one of its eligible stereoisomers drawn
with the same generator, so every skeleton counts once whatever its number of stereoisomers. Any prefix of the order
is a uniform random sample of the eligible skeletons. The first N_WRITE rows are written (enough for every block
count make_battery.py allows); the rest of the order is reproducible from this file and the pool files.

    python select_mols.py [--pool_dir D:/crystal_datasets/paper_review_nov02/pool] [--pool8 PATH]

A later wave takes the next stretch of the same order: --skip N leaves out its first N skeletons, --train_only keeps
only split 'train' rows, --n_write and --out set how many rows are written and where. The defaults rewrite this
folder's file.

--pool8: pool8_nov09's pool8_mols.tsv (the molecules the pool8x6 store searched, key column): a candidate in it is
marked in_pool8 = 1, and build_mols.py takes its stored molecule from the pool8 chunk files instead of building a new
conformer, so a molecule has one geometry in both stores.
"""
import argparse
import csv
import gzip
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261221
N_WRITE = 40_000
COLUMNS = ('order', 'key', 'smiles', 'ik14', 'n_heavy', 'split', 'in_pool8')


def read_gz(path):
    with gzip.open(path, 'rt', newline='') as fh:
        yield from csv.DictReader(fh)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool_dir', default='D:/crystal_datasets/paper_review_nov02/pool')
    ap.add_argument('--pool8', default='D:/crystal_datasets/conditional/pool8_nov09/mols/pool8_mols.tsv')
    ap.add_argument('--skip', type=int, default=0)
    ap.add_argument('--n_write', type=int, default=N_WRITE)
    ap.add_argument('--train_only', action='store_true')
    ap.add_argument('--out', default=str(HERE / 'candidates.tsv.gz'))
    a = ap.parse_args(argv)
    pdir = Path(a.pool_dir)
    v0 = {r['ik14'] for r in read_gz(pdir / 'daylike_pool_v0.csv.gz')}
    day_ik, day_key = set(), set()
    with open(pdir / 'day_keys.csv', newline='') as fh:
        for r in csv.DictReader(fh):
            day_ik |= {r['ik14_perceived'], r['ik14_csd']} - {''}
            day_key |= {r['key_perceived'], r['key_csd']} - {''}
    v0_day = v0 & day_ik
    split = {r['key']: r['split'] for r in read_gz(pdir / 'split_v2_nov20' / 'pool_v1_split.csv.gz')}
    with open(a.pool8, newline='') as fh:
        pool8 = {r['key'] for r in csv.DictReader(fh, delimiter='\t')}
    by_skel = defaultdict(list)
    seen = dropped_rotor = dropped_day = dropped_split = 0
    for r in read_gz(pdir / 'pool_v1.csv.gz'):
        if r['ik14'] not in v0:
            continue
        seen += 1
        if r['n_rot'] != '0' or r['rotor'] != '0':
            dropped_rotor += 1
            continue
        if r['ik14'] in day_ik:
            dropped_day += 1
            continue
        if r['key'] not in split:
            dropped_split += 1
            continue
        by_skel[r['ik14']].append((r['key'], r['smiles'], r['ik14'], r['n_heavy'], split[r['key']]))
    skels = sorted(by_skel)
    rng = random.Random(SEED)
    rng.shuffle(skels)
    rows = []
    for i, s in enumerate(skels):
        if len(rows) == a.n_write:
            break
        key, smi, ik, nh, sp = rng.choice(sorted(by_skel[s]))   # drawn for skipped skeletons too: one fixed order
        if i < a.skip or (a.train_only and sp != 'train'):
            continue
        rows.append((i, key, smi, ik, nh, sp, int(key in pool8)))
    # Day exclusion, asserted on what is written: no Day skeleton, and no Day stereo-free SMILES (RDKit canonical)
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    def flat(smi):
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None
    assert not {r[3] for r in rows} & day_ik
    hits = [r[1] for r in rows if flat(r[2]) in day_key]
    assert not hits, f'{len(hits)} candidates share a stereo-free SMILES with a Day molecule: {hits[:5]}'
    out = Path(a.out)
    with gzip.open(out, 'wt', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n')
        w.writerow(COLUMNS)
        w.writerows(rows)
    n_split = defaultdict(int)
    for r in rows:
        n_split[r[5]] += 1
    print(f'v0 skeletons {len(v0):,} ({len(v0_day)} of them Day skeletons); v1 rows on v0 skeletons {seen:,}: '
          f'{dropped_rotor} with a rotor, {dropped_day} on a Day skeleton, {dropped_split} without a v2 split; '
          f'eligible {sum(map(len, by_skel.values())):,} keys on {len(skels):,} skeletons. Wrote '
          f'{len(rows):,} rows (order {rows[0][0]:,} to {rows[-1][0]:,}) to {out}: splits {dict(n_split)}, in pool8 {sum(r[6] for r in rows):,}; '
          f'no Day skeleton or stereo-free SMILES among them')


if __name__ == '__main__':
    main()
