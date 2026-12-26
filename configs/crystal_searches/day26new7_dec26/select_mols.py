"""Candidates of day26new7_dec26: rigid molecules of pool v1 that carry one or two CH3/OH/NH2/SH groups, which waves 1-3 left out.

Rows of pool_v1.csv.gz with n_rot 0 and rotor not 0, split 'train' in split v2, whose skeleton (ik14) is not a Day-1000
one, not one of waves 1-3's candidates, and whose stereo-free SMILES is not a Day molecule's or a searched held-out
molecule's, with at most MAX_ROTOR such groups. Skeletons in a seeded random order, one stereoisomer each; the first N_WRITE are written to
candidates.tsv.gz in day26_dec21/select_mols.py's columns.

    python select_mols.py
"""
import csv
import gzip
import random
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger

HERE = Path(__file__).resolve().parent
POOL = Path('D:/crystal_datasets/paper_review_nov02/pool')
POOL8 = 'D:/crystal_datasets/conditional/pool8_nov09/mols/pool8_mols.tsv'
WAVES = ('day26_dec21', 'day26w2_dec23', 'day26w3_dec24')
SEED = 20261226
N_WRITE = 200_000
MAX_ROTOR = 2
COLUMNS = ('order', 'key', 'smiles', 'ik14', 'n_heavy', 'split', 'in_pool8')


def read_gz(path, sep=','):
    with gzip.open(path, 'rt', newline='') as fh:
        yield from csv.DictReader(fh, delimiter=sep)


def flat(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None


ROTORS = [Chem.MolFromSmarts(s) for s in ('[CX4H3]', '[OX2H]', '[NX3H2]', '[SX2H]')]


def n_rotor(smi):
    m = Chem.MolFromSmiles(smi)
    return sum(len(m.GetSubstructMatches(q)) for q in ROTORS)


def main():
    RDLogger.DisableLog('rdApp.*')
    day_ik, avoid = set(), set()
    with open(POOL / 'day_keys.csv', newline='') as fh:
        for r in csv.DictReader(fh):
            day_ik |= {r['ik14_perceived'], r['ik14_csd']} - {''}
            avoid |= {r['key_perceived'], r['key_csd']} - {''}
    used = set()
    for w in WAVES:
        for r in read_gz(HERE.parent / w / 'candidates.tsv.gz', '\t'):
            used.add(r['ik14'])
            if r['split'] != 'train':
                avoid.add(flat(r['smiles']))
    split = {r['key']: r['split'] for r in read_gz(POOL / 'split_v2_nov20' / 'pool_v1_split.csv.gz')}
    with open(POOL8, newline='') as fh:
        pool8 = {r['key'] for r in csv.DictReader(fh, delimiter='\t')}
    by_skel, held = defaultdict(list), set()
    for r in read_gz(POOL / 'pool_v1.csv.gz'):
        if r['n_rot'] != '0':
            continue
        sp = split.get(r['key'])
        if sp is not None and sp != 'train':
            held.add(r['ik14'])
        if r['rotor'] == '0' or sp != 'train' or r['ik14'] in day_ik or r['ik14'] in used:
            continue
        by_skel[r['ik14']].append((r['key'], r['smiles'], r['ik14'], r['n_heavy'], sp))
    mixed = held & set(by_skel)
    skels = sorted(set(by_skel) - held)
    rng = random.Random(SEED)
    rng.shuffle(skels)
    rows, dropped, many = [], 0, 0
    for i, s in enumerate(skels):
        if len(rows) == N_WRITE:
            break
        c = rng.choice(sorted(by_skel[s]))
        if n_rotor(c[1]) > MAX_ROTOR:
            many += 1
            continue
        if flat(c[1]) in avoid:
            dropped += 1
            continue
        rows.append((i, *c, int(c[0] in pool8)))
    out = HERE / 'candidates.tsv.gz'
    with gzip.open(out, 'wt', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n')
        w.writerow(COLUMNS)
        w.writerows(rows)
    h = sorted(int(r[4]) for r in rows)
    print(f'{len(skels):,} skeletons ({len(mixed)} more dropped: also held out), wrote {len(rows):,}; {many:,} passed over with more than {MAX_ROTOR} rotor groups, {dropped} dropped as '
          f'a Day or held-out molecule; heavy atoms 5/50/95%: {[h[int(q * len(h))] for q in (.05, .5, .95)]}; '
          f'in pool8 {sum(r[6] for r in rows):,}')


if __name__ == '__main__':
    main()
