"""The battery's molecule files, built once on the cluster before any search job (mols.sbatch).

Candidates are read from candidates.tsv.gz in its order (select_mols.py). Each one is built and checked until the
battery's molecules are filled: block b takes the survivors numbered b x M .. (b + 1) x M - 1 (M = make_battery's
MOLS_PER_BLOCK), cut in order into chunks of CHUNK_SIZE. Whether a candidate survives does not depend on its place
in the order, so every block is a uniform random sample of the surviving skeletons, and the blocks are disjoint.

Per candidate:
  1. molecule: a candidate marked in_pool8 is taken as the pool8x6_dec03 store searched it (pool8_nov09's chunk files,
     unchanged: frame, handedness and geometry), so a molecule has one geometry across both stores. Any other is built
     as pool8's were (gfn-diffusion data_processing/training_pool_conformers.py, reproduced here so the build needs
     MXtalTools and RDKit only): N_CONF ETKDGv3 embeddings seeded by the key (sha1), each MMFF94-optimised (at most
     MAX_ITERS steps), the lowest converged one kept, dropped unless the 3D stereo gives back the SMILES's; MolData with
     Gasteiger charges in x, identifier = pool key, smiles = pool SMILES, radius = largest atom distance from the
     centroid; then put in the standard frame (orient_molecule('std')) and dropped unless that frame is a fixed point
     (a second standardisation moves no atom by more than FIXED_POINT_TOL A; near-degenerate inertia frames move);
  2. exp-6 checks, the calls the search makes on every crystal: every atom typed by the parameter set
     (exp6_ff.type_atoms with tuned_v2.json), and MMFF94 charges from the SMILES on this geometry
     (exp6_ff.rdkit_charges(..., smiles=...): the SMILES must match the geometry's bond graph, RDKit must have MMFF94
     parameters, the charges must sum to the net charge). A molecule failing either would stop its whole search task
     (pool8x6_dec03: 1,039 of 72,464 failed the charge check).

    python build_mols.py OUT_DIR --blocks B --mols_per_block M [--chunk_size 25] [--workers 8]
        [--pool8_dir DIR] [--params tuned_v2.json]
        [--candidates candidates.tsv.gz] [--limit N]

writes OUT_DIR/day26_mols_chunk<k>.pt (list of MolData; chunk k = block k // (M / chunk_size)), OUT_DIR/molecules.tsv
(key, smiles, split, n_heavy, block, chunk, order, source built|pool8: the split table the store build reads) and
OUT_DIR/failed.tsv (order, key, smiles, reason). Stops with an error if the candidates run out. A finished build
(molecules.tsv present) is checked against the arguments and left alone. Every PART candidates are saved in
OUT_DIR/parts/ as they are done, and a rerun reads them back, so a stopped build loses at most one part. --limit builds only the first N candidates
and writes OUT_DIR/probe.tsv (a timing and failure-rate probe; no chunk files).
"""
import argparse
import csv
import gzip
import hashlib
import os
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
N_CONF, MAX_ITERS = 8, 2000
FIXED_POINT_TOL = 1e-4  # A, as prep_qm9_anchor_mols.py (pool8_nov09)
PARAMS = 'tuned_v2.json'
PART = 1000  # candidates per saved part
STALL_S = 600  # no result for this long: a worker died or the result pipe broke; stop rather than wait for the wall


def candidates(path):
    with gzip.open(path, 'rt', newline='') as fh:
        return list(csv.DictReader(fh, delimiter='\t'))


def _stereo_smiles(mol):
    from rdkit import Chem
    m = Chem.RemoveHs(mol)
    Chem.AssignStereochemistryFrom3D(m)
    return Chem.MolToSmiles(m)


def _moldata(smiles, mol, identifier):
    import torch
    from rdkit.Chem import AllChem
    from mxtaltools.dataset_utils.data_classes import MolData
    z = torch.tensor([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=torch.long)
    pos = torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float32)
    AllChem.ComputeGasteigerCharges(mol)
    x = torch.nan_to_num(torch.tensor([float(a.GetProp('_GasteigerCharge')) for a in mol.GetAtoms()],
                                      dtype=torch.float32))
    radius = (pos.double() - pos.double().mean(0)).norm(dim=1).max().float()
    return MolData(z=z, pos=pos, x=x, smiles=smiles, identifier=identifier, radius=radius, do_mol_analysis=True)


def _standard_frame(md):
    """md in the standard frame, or None when that frame is not a fixed point of a second standardisation."""
    from mxtaltools.dataset_utils.utils import collate_data_list
    b = collate_data_list([md])
    b.orient_molecule(mode='std')
    once = b.pos.clone()
    probe = collate_data_list(b.to_data_list())
    probe.orient_molecule(mode='std')
    if float((probe.pos - once).norm(dim=-1).max()) > FIXED_POINT_TOL:
        return None
    return b.to_data_list()[0].clone()


def conformer(key, smi):
    """(MolData in the standard frame, MMFF kcal/mol, None) or (None, None, reason)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    ref = Chem.MolToSmiles(Chem.MolFromSmiles(smi))
    p = AllChem.ETKDGv3()
    p.randomSeed = int(hashlib.sha1(key.encode()).hexdigest()[:7], 16)  # < 2^31: RDKit takes a signed int
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=N_CONF, params=p))
    if not cids:
        return None, None, 'no_embedding'
    if not AllChem.MMFFHasAllMoleculeParams(m):
        return None, None, 'no_mmff_params'
    res = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=MAX_ITERS)
    ok = [(e, c) for (nc, e), c in zip(res, cids) if nc == 0]
    if not ok:
        return None, None, 'not_converged'
    e, c = min(ok)
    keep = Chem.Mol(m)
    keep.RemoveAllConformers()
    keep.AddConformer(Chem.Conformer(m.GetConformer(c)), assignId=True)
    if _stereo_smiles(keep) != ref:
        return None, None, 'stereo_changed'
    md = _standard_frame(_moldata(smi, keep, key))
    if md is None:
        return None, None, 'frame_not_fixed_point'
    return md, float(e), None


def exp6_check(md, smi, params):
    """None, or the reason the search's exp-6 typing or charge call would raise on this molecule."""
    import torch
    from mxtaltools.analysis import exp6_ff
    try:
        exp6_ff.type_atoms(md.z, md.pos, torch.zeros(len(md.z), dtype=torch.long), params)
    except ValueError as ex:
        return f'exp6_typing: {ex}'
    try:
        exp6_ff.rdkit_charges(md.z, md.pos, 'mmff', smiles=smi)
    except ValueError as ex:
        return f'exp6_charges: {ex}'
    return None


_POOL8, _PARAMS = {}, None


def _init(pool8, params):
    global _POOL8, _PARAMS
    import torch
    torch.set_num_threads(1)
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    _POOL8, _PARAMS = pool8, params


def work(row):
    """(row, pickled MolData or None, MMFF energy, reason, source, seconds). The molecule goes back as bytes: a tensor
    returned through a Pool on Linux holds a file descriptor open in the parent for as long as it is kept, and the
    parent keeps thousands."""
    t0 = time.time()
    key, smi = row['key'], row['smiles']
    try:
        if row['in_pool8'] == '1' and key in _POOL8:
            md, e, why, source = _POOL8[key], None, None, 'pool8'
        else:
            source = 'built'
            md, e, why = conformer(key, smi)
        if why is None:
            why = exp6_check(md, smi, _PARAMS)
    except Exception as ex:  # one candidate that raises must not take the build down
        md, e, why, source = None, None, f'error: {type(ex).__name__}: {ex}', 'built'
    return row, (pickle.dumps(md) if why is None else None), e, why, source, time.time() - t0


def pool8_molecules(pool8_dir, keys):
    """{key: MolData} of the wanted keys, from pool8_nov09's chunk files."""
    import torch
    out = {}
    files = sorted(Path(pool8_dir).glob('pool8_mols_chunk*.pt'))
    if keys and not files:
        raise SystemExit(f'no pool8_mols_chunk*.pt in {pool8_dir}')
    for f in files:
        for m in torch.load(f, weights_only=False):
            if m.identifier in keys:
                out[m.identifier] = m
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--blocks', type=int, required=True)
    ap.add_argument('--mols_per_block', type=int, required=True)
    ap.add_argument('--chunk_size', type=int, default=25)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--pool8_dir', default=None)
    ap.add_argument('--params', default=str(HERE / PARAMS))
    ap.add_argument('--candidates', default=str(HERE / 'candidates.tsv.gz'))
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(argv)
    import torch
    from multiprocessing import Pool, TimeoutError as Stalled
    assert a.mols_per_block % a.chunk_size == 0, 'a block must be whole chunks'
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    need = a.blocks * a.mols_per_block
    cand = candidates(a.candidates)
    if a.limit:
        cand = cand[:a.limit]
    elif (out / 'molecules.tsv').exists():
        with open(out / 'molecules.tsv', newline='') as fh:
            have = list(csv.DictReader(fh, delimiter='\t'))
        assert len(have) == need, f'{out}/molecules.tsv holds {len(have)} molecules, not {need}'
        print(f'{out}: built before ({need} molecules)')
        return 0
    want8 = {r['key'] for r in cand if r['in_pool8'] == '1'}
    pool8 = pool8_molecules(a.pool8_dir, want8) if (a.pool8_dir and want8) else {}
    if want8 and not a.limit:
        missing = want8 - set(pool8)
        print(f'{len(want8)} candidates are pool8 molecules: {len(pool8)} found in the pool8 chunk files, '
              f'{len(missing)} not (charge-excluded or not built there): those are built here', flush=True)
    kept, failed, probe = [], [], []
    t0 = time.time()
    parts = out / 'parts'
    if not a.limit:
        parts.mkdir(exist_ok=True)
    with Pool(a.workers, initializer=_init, initargs=(pool8, a.params)) as p:
        for i in range(0, len(cand), PART):
            f = parts / f'candidates_{i}_{i + PART}.pkl'
            if not a.limit and f.exists():
                res = pickle.loads(f.read_bytes())
            else:
                res, it = [], p.imap(work, cand[i:i + PART])  # chunksize 1: only that iterator takes a timeout
                for _ in cand[i:i + PART]:
                    try:
                        res.append(it.next(timeout=STALL_S))
                    except Stalled:
                        p.terminate()
                        raise SystemExit(f'no result for {STALL_S} s after {i + len(res)} candidates: stopped')
                if not a.limit:
                    tmp = Path(str(f) + '.tmp')
                    tmp.write_bytes(pickle.dumps(res))
                    os.replace(tmp, f)
            for row, md, e, why, source, dt in res:
                if not a.limit and len(kept) >= need:
                    break
                probe.append((row['order'], row['key'], row['n_heavy'], source, why or '', f'{dt:.3f}'))
                if md is None:
                    failed.append((row['order'], row['key'], row['smiles'], why))
                else:
                    kept.append((row, pickle.loads(md), e, source))
            print(f'{len(probe)} candidates, {len(kept)} kept, {time.time() - t0:.0f} s', flush=True)
            if not a.limit and len(kept) >= need:
                p.terminate()
                break
    if a.limit:
        with open(out / 'probe.tsv', 'w', newline='') as fh:
            w = csv.writer(fh, delimiter='\t', lineterminator='\n')
            w.writerow(('order', 'key', 'n_heavy', 'source', 'reason', 'seconds'))
            w.writerows(probe)
        print(f'probe: {len(probe)} candidates, {len(kept)} kept, {len(failed)} failed, {time.time() - t0:.0f} s')
        return 0
    if len(kept) < need:
        raise SystemExit(f'candidates ran out: {len(kept)} molecules built of {need}; extend candidates.tsv.gz '
                         f'(select_mols.py N_WRITE)')
    per_block = a.mols_per_block // a.chunk_size
    rows = []
    for k in range(need // a.chunk_size):
        part = kept[k * a.chunk_size:(k + 1) * a.chunk_size]
        dst = out / f'day26_mols_chunk{k}.pt'
        torch.save([md for _, md, _, _ in part], str(dst) + '.tmp')
        os.replace(str(dst) + '.tmp', dst)
        for row, md, e, source in part:
            rows.append((row['key'], row['smiles'], row['split'], row['n_heavy'], k // per_block, k, row['order'],
                         source, '' if e is None else f'{e:.4f}'))
    last_order = int(kept[need - 1][0]['order'])
    failed = [f for f in failed if int(f[0]) <= last_order]
    with open(out / 'failed.tsv', 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n')
        w.writerow(('order', 'key', 'smiles', 'reason'))
        w.writerows(failed)
    with open(out / 'molecules.tsv', 'w', newline='') as fh:  # last: its presence marks the build done
        w = csv.writer(fh, delimiter='\t', lineterminator='\n')
        w.writerow(('key', 'smiles', 'split', 'n_heavy', 'block', 'chunk', 'order', 'source', 'mmff_kcal'))
        w.writerows(rows)
    print(f'{need} molecules in {need // a.chunk_size} chunks ({a.blocks} blocks) from candidates 0..{last_order}; '
          f'{len(failed)} failed; {time.time() - t0:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
