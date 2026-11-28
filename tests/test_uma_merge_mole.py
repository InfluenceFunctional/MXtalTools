"""init_uma_crystal_predictor(merge_mole=True): UMA's mixture of experts merged once for a batch of ONE composition.

Pinned on the CPU with a real UMA checkpoint: the merged model's energies on a batch of copies of one CSD crystal (its
cell lengths scaled, so one composition and different crystals) equal the unmerged model's, one crystal per call; a
batch of another composition is refused after the merge; a model without experts refuses merge_mole.

RUN (UMA-s 1.1, fairchem 2.16):
    UMA_CHECKPOINT=D:/crystal_datasets/uma-s-1p1.pt pytest tests/test_uma_merge_mole.py -q -rs
"""
import os

import pytest
import torch

from tests import test_uma_vs_stock_fairchem as T
from tests.test_uma_cpu_route import ckpt, cpu_only, crystals  # noqa: F401 (fixtures)

TOL_KJ = 0.05   # per molecule: float32 noise is ~0.004, a wrong expert mix is kJ/mol


def _predictor(path, merge_mole):
    from mxtaltools.mlip_interfaces.uma_utils import init_uma_crystal_predictor
    return init_uma_crystal_predictor(path, device='cpu', activation_checkpointing=False, merge_mole=merge_mole)


def _copies(crystal, scales):
    """one crystal at several cell scales: one composition, different crystals"""
    out = []
    for s in scales:
        c = crystal.clone()
        c.cell_lengths = c.cell_lengths * s
        out.append(c)
    return out


def test_merged_batch_equals_unmerged_single_calls(crystals, ckpt):
    copies = _copies(crystals[0], (1.0, 1.02, 0.99, 1.05))
    batch = T._built(copies, 4, 'cpu')
    merged = T._our_energies(batch, _predictor(ckpt, True))
    un = _predictor(ckpt, False)
    single = torch.cat([T._our_energies(T._built([c], 1, 'cpu'), un) for c in copies])
    per_mol = T._per_molecule_kj(merged - single, batch)
    print(f'\n[merge_mole] |merged - unmerged| per molecule {[round(float(x), 4) for x in per_mol]} kJ/mol')
    assert float(per_mol.max()) < TOL_KJ
    assert len(set(round(float(e), 3) for e in single)) > 1, 'the copies must be different crystals'


def test_a_batch_the_merge_does_not_route_runs_unmerged(crystals, ckpt):
    """after merging on crystals[0], a batch holding another molecule gets the unmerged model's energies"""
    p = _predictor(ckpt, True)
    T._our_energies(T._built(_copies(crystals[0], (1.0, 1.02)), 2, 'cpu'), p)       # merges on crystals[0]
    assert p._mxt_merged_key is not None
    mixed = T._built([crystals[0].clone(), crystals[1].clone()], 2, 'cpu')
    got = T._our_energies(mixed, p)
    ref = T._our_energies(mixed, _predictor(ckpt, False))
    assert p._mxt_unmerged_calls == 1
    assert float(T._per_molecule_kj(got - ref, mixed).max()) < TOL_KJ


def test_a_non_periodic_call_does_not_merge(crystals, ckpt):
    """an isolated-molecule call (pbc False, the gas leg) before any crystal runs unmerged and leaves the merge for the
    first periodic crystal"""
    from mxtaltools.mlip_interfaces.uma_utils import compute_crystal_uma_on_mxt_batch
    p = _predictor(ckpt, True)
    b = T._built([crystals[0].clone()], 1, 'cpu')
    compute_crystal_uma_on_mxt_batch(b.clone(), std_orientation=False, predictor=p, pbc=False, force_rebuild=False)
    assert p._mxt_merged_key is None and p._mxt_unmerged_calls == 1
    T._our_energies(b, p)
    assert p._mxt_merged_key is not None


def test_a_model_without_experts_refuses(ckpt):
    path = os.environ.get('ESEN_CHECKPOINT', 'D:/crystal_datasets/esen_s.pt')
    if not os.path.exists(path):
        pytest.skip('set ESEN_CHECKPOINT to an eSEN checkpoint to run this test')
    with pytest.raises(ValueError, match='no mixture of experts'):
        _predictor(path, True)
