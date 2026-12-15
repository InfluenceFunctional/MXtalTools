"""The battery's molecules: 6 pool8 training molecules matched to the Day benchmark panel (dihixl, dunven, fowbau,
lijfug, mexcup, xdhurc: 7-8 heavy atoms, 11-14 atoms, rigid, neutral, C/H/N/O/F only), drawn with numpy
default_rng(0) from the pool8 molecules that are

  * in the train split of pool8_nov09's pool8_mols.tsv and in the exp-6 training store's condition file (conditions.pt
    of pool8x6_dec03/store_dec04, the exp6_dec11 runs' molecules_path), so every one is a molecule those runs trained on;
  * not in pool8x6_dec03/excluded_charges.tsv;
  * 7-8 heavy atoms, 11-14 atoms with hydrogens, no rotatable bond (n_rot 0), no formal charge, elements C/H/N/O/F;

and writes molecules.tsv here (key, SMILES, n_heavy, n_atoms, chunk: the pool8_nov09 chunk that holds the molecule).

    python select_mols.py POOL8_MOLS_TSV CONDITIONS_PT CHUNK_DIR [--n 6] [--seed 0]
"""
import argparse
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXCLUDED = HERE.parent / 'pool8x6_dec03' / 'excluded_charges.tsv'
ELEMENTS = {'C', 'H', 'N', 'O', 'F'}
N_HEAVY, N_ATOMS = (7, 8), (11, 14)


def eligible(row, excluded):
    from rdkit import Chem
    if row['split'] != 'train' or row['key'] in excluded or int(row['n_rot']) != 0 \
            or not N_HEAVY[0] <= int(row['n_heavy']) <= N_HEAVY[1]:
        return None
    m = Chem.MolFromSmiles(row['smiles'])
    if m is None or len(Chem.GetMolFrags(m)) != 1:
        return None
    mh = Chem.AddHs(m)
    if any(a.GetFormalCharge() for a in mh.GetAtoms()) or {a.GetSymbol() for a in mh.GetAtoms()} - ELEMENTS:
        return None
    n = mh.GetNumAtoms()
    return n if N_ATOMS[0] <= n <= N_ATOMS[1] else None


def main():
    import pandas as pd
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('mols_tsv')
    ap.add_argument('conditions')
    ap.add_argument('chunk_dir')
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    excluded = set(pd.read_csv(EXCLUDED, sep='\t').key)
    trained = set(torch.load(a.conditions, weights_only=False)['prior'].identifier)
    t = pd.read_csv(a.mols_tsv, sep='\t')
    t = t[t.key.isin(trained)]
    t = t.assign(n_atoms=[eligible(r, excluded) for _, r in t.iterrows()]).dropna(subset=['n_atoms'])
    print(f'{len(trained)} trained molecules; {len(t)} eligible')
    pick = t.iloc[np.sort(np.random.default_rng(a.seed).choice(len(t), a.n, replace=False))].copy()
    want, chunk = set(pick.key), {}
    for k in range(2899):
        for m in torch.load(os.path.join(a.chunk_dir, f'pool8_mols_chunk{k}.pt'), weights_only=False):
            if m.identifier in want:
                chunk[m.identifier] = k
        if len(chunk) == len(want):
            break
    pick['chunk'] = pick.key.map(chunk)
    assert pick.chunk.notna().all(), 'a picked molecule is in no chunk'
    pick['n_atoms'] = pick.n_atoms.astype(int)
    pick[['key', 'smiles', 'n_heavy', 'n_atoms', 'chunk']].astype({'chunk': int}).to_csv(
        HERE / 'molecules.tsv', sep='\t', index=False, lineterminator='\n')
    print(pick[['key', 'smiles', 'n_heavy', 'n_atoms']].assign(chunk=pick.chunk.astype(int)).to_string(index=False))


if __name__ == '__main__':
    main()
