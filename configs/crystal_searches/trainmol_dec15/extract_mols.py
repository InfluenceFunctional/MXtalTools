"""The battery's molecule files: molecule i of molecules.tsv taken unchanged from its pool8_nov09 chunk file (the object
the pool8x6_dec03 store searched, frame and handedness as stored) and written alone as OUT/trainmol_<i>.pt.

    python extract_mols.py CHUNK_DIR OUT_DIR

CHUNK_DIR holds pool8_nov09's pool8_mols_chunk<k>.pt. A file that exists is checked and left alone.
"""
import argparse
import csv
import os
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def molecules():
    with open(HERE / 'molecules.tsv', newline='') as fh:
        return list(csv.DictReader(fh, delimiter='\t'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('chunk_dir')
    ap.add_argument('out')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for i, row in enumerate(molecules()):
        dst = os.path.join(a.out, f'trainmol_{i}.pt')
        if os.path.exists(dst):
            have = [m.identifier for m in torch.load(dst, weights_only=False)]
            assert have == [row['key']], f'{dst} holds {have}, not {row["key"]}'
            continue
        chunk = torch.load(os.path.join(a.chunk_dir, f'pool8_mols_chunk{row["chunk"]}.pt'), weights_only=False)
        mol = [m for m in chunk if m.identifier == row['key']]
        assert len(mol) == 1, f'{row["key"]}: {len(mol)} copies in chunk {row["chunk"]}'
        torch.save(mol, dst + '.tmp')
        os.replace(dst + '.tmp', dst)
        print(f'trainmol_{i}: {row["key"]} {row["smiles"]}')
    print(f'{len(molecules())} molecule files in {a.out}')


if __name__ == '__main__':
    main()
