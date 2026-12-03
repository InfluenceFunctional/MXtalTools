"""The battery's molecule files: pool8_nov09's chunk k without the molecules of excluded_charges.tsv, written as
OUT/pool8x6_mols_chunk<k>.pt (chunk k of this battery searches the same molecules as eLJ chunk k, less those).

excluded_charges.tsv lists the 1,039 pool8 molecules whose MMFF partial charges cannot be computed from their SMILES
on their stored conformer (mxtaltools exp6_ff.rdkit_charges, census of all 72,464 on 2026-12-03): 645 whose MMFF
charges do not sum to the molecule's net charge (zwitterions and carbanions MMFF does not type), 394 whose SMILES does
not match the bond graph perceived from the geometry (strained small rings). Any of them would raise inside the exp-6
search and stop its whole task.

    python filter_mols.py SRC_DIR OUT_DIR [--chunks 0-2898]

SRC_DIR holds pool8_nov09's pool8_mols_chunk<k>.pt. A chunk whose output exists is checked and left alone.
"""
import argparse
import os
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
N_CHUNKS = 2899


def excluded():
    rows = (HERE / 'excluded_charges.tsv').read_text(encoding='utf-8').splitlines()
    head = rows[0].split('\t')
    i_key, i_chunk = head.index('key'), head.index('chunk')
    out = {}
    for r in rows[1:]:
        f = r.split('\t')
        out[f[i_key]] = int(f[i_chunk])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--chunks', default=f'0-{N_CHUNKS - 1}')
    a = ap.parse_args(argv)
    lo, hi = (int(v) for v in a.chunks.split('-'))
    drop = excluded()
    os.makedirs(a.out, exist_ok=True)
    kept_total = 0
    for k in range(lo, hi + 1):
        want = {key for key, c in drop.items() if c == k}
        dst = os.path.join(a.out, f'pool8x6_mols_chunk{k}.pt')
        mols = torch.load(os.path.join(a.src, f'pool8_mols_chunk{k}.pt'), weights_only=False)
        keys = [m.identifier for m in mols]
        missing = want - set(keys)
        if missing:
            raise ValueError(f'chunk {k}: excluded keys not in the chunk: {sorted(missing)}')
        kept = [m for m in mols if m.identifier not in want]
        if os.path.exists(dst):
            have = [m.identifier for m in torch.load(dst, weights_only=False)]
            if have != [m.identifier for m in kept]:
                raise ValueError(f'{dst} exists with other molecules')
        else:
            torch.save(kept, dst + '.tmp')
            os.replace(dst + '.tmp', dst)
        kept_total += len(kept)
    print(f'chunks {lo}-{hi}: {kept_total} molecules kept, {sum(lo <= c <= hi for c in drop.values())} excluded')


if __name__ == '__main__':
    main()
