"""
crystal_building/p1_expansion.py: a Z'=1 crystal re-described as a P1 crystal of N molecules.

1. Box lattices: sublattice_bases(k) lists every index-k sublattice of Z^3 once: a(k) = 1, 7, 13, 35, 155 for
   k = 1, 2, 3, 4, 8 (checked against the set of lattice points mod k).
2. Primitive cells: centring is read from the space-group operators, so Z_A (molecules per primitive cell) is 2 for
   P-1, 4 for P2_1/c and C2/c, 6 for R-3 (hexagonal setting, 18 operators); a box size that is not a multiple of Z_A
   is refused, and so is a Z' > 1 parent.
3. Geometry: for crystals of nine space groups (triclinic to rhombohedral, centred, non-centrosymmetric, a
   non-standard setting among them) and every box lattice at k = 1 and 2 (three random ones at k = 4), every atom of
   the P1 unit cell lies on an atom of the parent crystal and no two coincide modulo the box: the P1 cell is the
   parent crystal, atom for atom.
4. The a(2) = 7 doubled boxes of a P-1 crystal reduce to 7 different cells, each of twice the primitive volume.
5. Energy: the eLJ energy per molecule of each P1 re-description equals the parent's.
6. A box drawn at random is reproducible with a seeded generator and covers every box lattice.

CPU only.
"""
from pathlib import Path

import pytest
import torch

from mxtaltools.crystal_building.p1_expansion import (expand_crystal, n_box_lattices, primitive_content,
                                                      sublattice_bases)
from mxtaltools.dataset_utils.utils import collate_data_list

CSD = Path(__file__).resolve().parent / 'datasets' / 'mini_new_csd.pt'
DROP = ['mace', 'mace_pot', 'mace_gas_pot', 'elj', 'lj', 'reduction_en', 'rdf', 'fingerprint', 'rdf_bins']
#: one Z'=1 crystal of each: P-1, P2_1, Cc, P2_1/c, C2/c, P2_1 2_1 2_1, Pbca, P3_1, R-3
SPACE_GROUPS = (2, 4, 9, 14, 15, 19, 61, 145, 148)


def _strip(c):
    c = c.clone()
    for k in DROP:
        if k in c.keys():
            delattr(c, k)
    return c


@pytest.fixture(scope='module')
def crystals():
    if not CSD.exists():
        pytest.skip(f'{CSD} not present')
    torch.set_num_threads(2)
    data = torch.load(CSD, weights_only=False)
    out = {}
    for c in data:
        sg = int(c.sg_ind)
        if sg in SPACE_GROUPS and int(c.z_prime) == 1 and sg not in out:
            out[sg] = _strip(c)
    return out


def _ops(c):
    return torch.as_tensor(c.symmetry_operators).reshape(-1, 4, 4)


# ------------------------------------------------------------------ 1. box lattices
@pytest.mark.parametrize('k, a', [(1, 1), (2, 7), (3, 13), (4, 35), (8, 155)])
def test_every_sublattice_once(k, a):
    H = sublattice_bases(k)
    assert len(H) == a == n_box_lattices(k)
    assert all(round(float(torch.linalg.det(h.double()))) == k for h in H)
    keys = set()
    for h in H:  # the lattice's points mod k: kZ^3 lies in every index-k sublattice
        pts = {tuple(int(x) % k for x in h @ torch.tensor(n)) for n in torch.cartesian_prod(*[torch.arange(k)] * 3).tolist()}
        keys.add(frozenset(pts))
    assert len(keys) == a


# ------------------------------------------------------------------ 2. primitive content, refusals
@pytest.mark.parametrize('sg, z_a', [(2, 2), (14, 4), (15, 4), (61, 8), (148, 6)])
def test_molecules_per_primitive_cell(crystals, sg, z_a):
    assert primitive_content(_ops(crystals[sg]))[0] == z_a


def test_refusals(crystals):
    with pytest.raises(ValueError):
        expand_crystal(crystals[14], 6)  # not a multiple of Z_A = 4
    data = torch.load(CSD, weights_only=False)
    zp2 = next(c for c in data if int(c.z_prime) == 2)
    with pytest.raises(ValueError):
        expand_crystal(_strip(zp2), 8)


# ------------------------------------------------------------------ 3. geometry, atom for atom
def _cases():
    for sg in SPACE_GROUPS:
        for k in (1, 2):
            for box in range(n_box_lattices(k)):
                yield pytest.param(sg, k, box, id=f'sg{sg}-k{k}-box{box}')
        for box in (0, 17, 34):
            yield pytest.param(sg, 4, box, id=f'sg{sg}-k4-box{box}')


@pytest.mark.parametrize('sg, k, box', list(_cases()))
def test_p1_cell_is_the_parent_atom_for_atom(crystals, sg, k, box):
    c = crystals[sg]
    z_a = primitive_content(_ops(c))[0]
    p1, out = expand_crystal(c, k * z_a, box=box, check=True, tol=1e-3)  # check raises on any mismatch
    assert int(p1.sg_ind) == 1 and int(p1.z_prime) == k * z_a
    assert out['deviation'] < 1e-3 and out['min_separation'] > 0.1
    v_parent = float(torch.linalg.det(c.T_fc.reshape(3, 3).double()))
    v_p1 = float(torch.linalg.det(p1.T_fc.reshape(3, 3).double()))
    assert abs(v_p1 - v_parent * k * z_a / len(_ops(c))) < 1e-3 * v_p1


@pytest.mark.parametrize('corrupt', ['centroid', 'rotvec', 'cell'])
def test_the_check_catches_a_wrong_p1_cell(crystals, corrupt):
    """negative control: one molecule moved 0.05 of the cell, one molecule turned 0.2 rad, or the cell stretched 1%
    (rigid molecules at unchanged fractional centres: about 0.06 A off). Each lands at least 10x the default tol."""
    from mxtaltools.crystal_building.p1_expansion import expansion_deviation
    c = crystals[14]
    p1, out = expand_crystal(c, 8, box=3, check=False)
    bad = p1.clone()
    if corrupt == 'centroid':
        cen = bad.aunit_centroid.clone().reshape(-1)
        cen[3] += 0.05
        bad.aunit_centroid = cen.reshape(bad.aunit_centroid.shape)
    elif corrupt == 'rotvec':
        rv = bad.aunit_orientation.clone().reshape(-1)
        rv[3] += 0.2
        bad.aunit_orientation = rv.reshape(bad.aunit_orientation.shape)
    else:
        bad.cell_lengths = bad.cell_lengths * 1.01
        bad.box_analysis()
    worst, sep = expansion_deviation(c, bad, out['basis'])
    assert worst > 1e-2 or sep < 0.1, (worst, sep)


# ------------------------------------------------------------------ 4. distinct boxes
def test_seven_distinct_doubled_boxes_of_a_p_1_crystal(crystals):
    c = crystals[2]
    cells = torch.stack([torch.cat([o['lengths'], o['angles']])
                         for o in (expand_crystal(c, 4, box=b, check=False)[1] for b in range(7))])
    d = torch.cdist(cells, cells) + torch.eye(7) * 1e9
    assert float(d.min()) > 1e-2, cells


# ------------------------------------------------------------------ 5. energy per molecule
@pytest.mark.parametrize('sg', [2, 14, 15, 148])
def test_energy_per_molecule_equals_the_parents(crystals, sg):
    c = crystals[sg]
    z_a = primitive_content(_ops(c))[0]
    k = 2
    p1s = [expand_crystal(c, k * z_a, box=b, check=False)[0] for b in range(n_box_lattices(k))]
    with torch.no_grad():
        e0 = c.clone()
        e_parent = float(collate_data_list([e0]).analyze(['elj'], cutoff=10.0)['elj'][0])
        e_p1 = collate_data_list([p.clone() for p in p1s], max_z_prime=k * z_a).analyze(['elj'], cutoff=10.0)['elj']
    e_p1 = e_p1.double() / (k * z_a)
    assert torch.allclose(e_p1, torch.full_like(e_p1, e_parent), rtol=1e-3, atol=1e-2), (e_parent, e_p1)


# ------------------------------------------------------------------ 7. many rows at once
@pytest.mark.parametrize('sg', [2, 14, 15, 19])
def test_expand_rows_equals_expand_params_row_by_row(sg):
    from mxtaltools.crystal_building.p1_expansion import expand_params, expand_rows
    data = torch.load(CSD, weights_only=False)
    rows = [c for c in data if int(c.sg_ind) == sg and int(c.z_prime) == 1]
    ops = _ops(rows[0])
    rows = [c for c in rows if torch.equal(_ops(c), ops)][:6]
    z_a = primitive_content(ops)[0]
    N = 2 * z_a
    box = torch.arange(len(rows)) % 7
    cell = torch.stack([torch.cat([c.cell_lengths.reshape(-1), c.cell_angles.reshape(-1)]) for c in rows]).double()
    cen = torch.stack([c.aunit_centroid.reshape(-1)[:3] for c in rows]).double()
    rv = torch.stack([c.aunit_orientation.reshape(-1)[:3] for c in rows]).double()
    h = torch.stack([c.aunit_handedness.reshape(-1)[0] for c in rows]).double()
    out = expand_rows(cell, cen, rv, h, ops, N, box)
    for i in range(len(rows)):
        ref = expand_params(cell[i, :3], cell[i, 3:], cen[i], rv[i], float(h[i]), ops, N, int(box[i]))
        assert torch.allclose(out['cell'][i], torch.cat([ref['lengths'], ref['angles']]), atol=1e-10)
        assert torch.allclose(out['centroid'][i], ref['centroid'], atol=1e-10)
        assert torch.allclose(out['rotvec'][i], ref['rotvec'], atol=1e-8)
        assert torch.equal(out['handedness'][i], ref['handedness'])


@pytest.mark.parametrize('sg', [2, 14, 15, 148])
def test_reduce_p1_rows_undoes_a_scrambled_basis(crystals, sg):
    """a P1 cell re-described in a random other basis (det +1) reduces back to the same cell and the same crystal."""
    from mxtaltools.common.geometry_utils import batch_compute_fractional_transform, rotvec2rotmat
    from mxtaltools.crystal_building.p1_expansion import expansion_deviation, reduce_p1_rows
    from mxtaltools.crystal_building.zp_doubling import proper_rotvecs
    from mxtaltools.crystal_fd.ops import cell_from_metric_tensor
    c = crystals[sg]
    z_a = primitive_content(_ops(c))[0]
    p1, out = expand_crystal(c, 2 * z_a, box=5, check=False)
    N = 2 * z_a
    cell = torch.cat([out['lengths'], out['angles']])[None]
    gen = torch.Generator().manual_seed(sg)
    while True:
        M = torch.randint(-2, 3, (3, 3), generator=gen).double()
        if round(float(torch.linalg.det(M))) == 1:
            break
    t_fc = batch_compute_fractional_transform(cell[:, :3], cell[:, 3:])[0][0].double()
    V = t_fc @ M
    cell2 = cell_from_metric_tensor((V.T @ V)[None])
    u = batch_compute_fractional_transform(cell2[:, :3], cell2[:, 3:])[0][0].double() @ torch.linalg.inv(V)
    cen2 = out['centroid'] @ torch.linalg.inv(M).T
    pose = rotvec2rotmat(out['rotvec']).double() * torch.stack([out['handedness'], torch.ones(N, dtype=torch.float64),
                                                                 torch.ones(N, dtype=torch.float64)], 1)[:, None, :]
    rv2, h2 = proper_rotvecs(u @ pose)
    red = reduce_p1_rows(cell2, cen2[None], rv2[None], h2[None])
    assert torch.allclose(red['cell'][0], cell[0], atol=1e-8)
    back = p1.clone()
    back.aunit_centroid = red['centroid'][0].reshape(back.aunit_centroid.shape).float()
    back.aunit_orientation = red['rotvec'][0].reshape(back.aunit_orientation.shape).float()
    back.aunit_handedness = red['handedness'][0].reshape(back.aunit_handedness.shape).float()
    worst, sep = expansion_deviation(c, back, out['basis'])
    assert worst < 1e-3 and sep > 0.1, (worst, sep)


def test_fast_pose_split_matches_proper_rotvecs():
    """random rotations, half mirrored, some near pi, each perturbed by 1e-6: the Newton polar projection gives
    proper_rotvecs' rotation vectors and hands."""
    from mxtaltools.common.geometry_utils import rotvec2rotmat
    from mxtaltools.crystal_building.p1_expansion import proper_rotvecs_polar
    from mxtaltools.crystal_building.zp_doubling import proper_rotvecs
    g = torch.Generator().manual_seed(0)
    axis = torch.nn.functional.normalize(torch.randn(400, 3, generator=g, dtype=torch.float64), dim=1)
    angle = torch.rand(400, 1, generator=g, dtype=torch.float64) * torch.pi
    angle[:50] = torch.pi - 1e-4 * torch.rand(50, 1, generator=g, dtype=torch.float64)
    R = rotvec2rotmat(axis * angle).double()
    R[::2, :, 0] *= -1
    R = R + 1e-6 * torch.randn(400, 3, 3, generator=g, dtype=torch.float64)
    rv0, h0 = proper_rotvecs(R)
    rv1, h1 = proper_rotvecs_polar(R)
    assert torch.equal(h0, h1)
    assert torch.allclose(rotvec2rotmat(rv0).double(), rotvec2rotmat(rv1).double(), atol=1e-9)


@pytest.mark.parametrize('sg', [2, 14])
def test_reduce_device_and_chunk_change_nothing(sg):
    from mxtaltools.crystal_building.p1_expansion import expand_rows
    data = torch.load(CSD, weights_only=False)
    rows = [c for c in data if int(c.sg_ind) == sg and int(c.z_prime) == 1]
    ops = _ops(rows[0])
    rows = [c for c in rows if torch.equal(_ops(c), ops)][:6]
    cell = torch.stack([torch.cat([c.cell_lengths.reshape(-1), c.cell_angles.reshape(-1)]) for c in rows]).double()
    cen = torch.stack([c.aunit_centroid.reshape(-1)[:3] for c in rows]).double()
    rv = torch.stack([c.aunit_orientation.reshape(-1)[:3] for c in rows]).double()
    h = torch.stack([c.aunit_handedness.reshape(-1)[0] for c in rows]).double()
    z_a = primitive_content(ops)[0]
    box = torch.arange(len(rows)) % 7
    a = expand_rows(cell, cen, rv, h, ops, 2 * z_a, box)
    b = expand_rows(cell, cen, rv, h, ops, 2 * z_a, box, reduce_device='cpu', reduce_chunk=2)
    for k in ('cell', 'centroid', 'rotvec', 'handedness', 'basis'):
        assert torch.equal(a[k], b[k]), k
    from mxtaltools.crystal_building.p1_expansion import reduce_p1_rows
    r1 = reduce_p1_rows(a['cell'], a['centroid'], a['rotvec'], a['handedness'])
    r2 = reduce_p1_rows(a['cell'], a['centroid'], a['rotvec'], a['handedness'], reduce_device='cpu', reduce_chunk=2)
    for k in ('cell', 'centroid', 'rotvec', 'handedness', 'change'):
        assert torch.equal(r1[k], r2[k]), k


# ------------------------------------------------------------------ 9. random P1 starts at a fixed hand composition
def _p1_rows(c, N, hands):
    from mxtaltools.crystal_building.zp_doubling import _molecule_of
    from mxtaltools.dataset_utils.data_classes import MolCrystalData
    mol = _molecule_of(c)
    rows = [MolCrystalData(molecule=[mol.clone() for _ in range(N)], sg_ind=1, z_prime=torch.tensor([N]), max_z_prime=N,
                           cell_lengths=torch.full((3,), 10.0), cell_angles=torch.full((3,), torch.pi / 2),
                           aunit_centroid=torch.full((3 * N,), 0.5), aunit_orientation=torch.full((3 * N,), 0.1),
                           aunit_handedness=hands.clone(), do_box_analysis=True) for _ in range(16)]
    return collate_data_list(rows, max_z_prime=N)


@pytest.mark.parametrize('sampler', ['sample_random_crystal_parameters', 'sample_random_reduced_crystal_parameters'])
def test_keep_handedness_changes_nothing_but_the_hands(crystals, sampler):
    hands = torch.tensor([1.0, 1.0, -1.0, -1.0])
    a, b = _p1_rows(crystals[14], 4, hands), _p1_rows(crystals[14], 4, hands)
    getattr(a, sampler)(seed=11)
    getattr(b, sampler)(seed=11, keep_handedness=True)
    for k in ('cell_lengths', 'cell_angles', 'aunit_centroid', 'aunit_orientation'):
        assert torch.equal(getattr(a, k), getattr(b, k)), k
    assert torch.equal(b.aunit_handedness.float(), hands.expand(16, 4))
    assert not torch.equal(a.aunit_handedness.float(), hands.expand(16, 4))  # the default still draws hands


@pytest.mark.parametrize('reduced', [True, False])
def test_search_start_draw_keeps_hands_on_request(crystals, reduced):
    """crystal_search.utils.get_initial_state: cfg init_keep_handedness keeps the batch's hands at Z' > 1 (the
    search's blank crystals carry +1); absent, every unit's hand is redrawn."""
    from types import SimpleNamespace
    from mxtaltools.crystal_search.utils import get_initial_state
    hands = torch.ones(4)
    for keep, want in ((True, True), (None, False)):
        cfg = SimpleNamespace(init_sample_method='random', init_target_cp=0.65, init_reduced=reduced, opt_seed=5)
        if keep is not None:
            cfg.init_keep_handedness = keep
        b = get_initial_state(cfg, _p1_rows(crystals[14], 4, hands), 'cpu', 0)
        assert torch.equal(b.aunit_handedness.float(), hands.expand(16, 4)) == want


def test_random_p1_starts_keep_their_composition_through_a_relaxation(crystals):
    from mxtaltools.crystal_building.p1_expansion import random_p1_batch
    from mxtaltools.crystal_building.zp_doubling import _molecule_of
    b = random_p1_batch(_molecule_of(crystals[14]), 4, 2, 4, seed=3)
    assert int(b.sg_ind.unique()) == 1 and b.aunit_handedness.shape == (4, 4)
    assert bool((b.aunit_handedness.sum(1) == 0).all())
    out, rec = b.optimize_crystal_parameters(
        return_record=True, optim_target='elj', enforce_reduced=False, compression_factor=1.0, cutoff=10, init_lr=0.05,
        convergence_eps=0.0, optimizer_func='rprop', anneal_lr=False, grad_norm_clip=0.1, show_tqdm=False,
        max_num_steps=30, target_packing_coeff=None, centroid_boundary='wrap')
    hands = torch.stack([o.aunit_handedness.reshape(-1)[:4] for o in out])
    assert bool((hands.sum(1) == 0).all()) and bool(torch.isfinite(rec['elj']).all())


# ------------------------------------------------------------------ 8. count weight
@pytest.mark.parametrize('sg, N, n', [(2, 4, 7 / 2), (14, 4, 1 / 2), (14, 8, 7 / 4), (15, 8, 7 / 4), (148, 6, 1 / 3),
                                      (19, 4, 1 / 4)])
def test_count_weight(crystals, sg, N, n):
    from mxtaltools.crystal_building.p1_expansion import count_weight
    assert count_weight(_ops(crystals[sg]), N) == pytest.approx(n)


@pytest.mark.parametrize('sg', SPACE_GROUPS)
def test_spglib_reads_the_same_count_weight_off_the_p1_box(crystals, sg):
    """independent check of the counting: spglib finds the crystal's k translations and rotations inside the box."""
    from mxtaltools.crystal_building.p1_expansion import box_symmetry, count_weight
    c = crystals[sg]
    ops = _ops(c)
    z_a = primitive_content(ops)[0]
    p1, _ = expand_crystal(c, 2 * z_a, box=3, check=False)
    got = box_symmetry(p1)
    assert got['k'] == 2 and got['z_a'] == z_a, got
    assert got['count_weight'] == pytest.approx(count_weight(ops, 2 * z_a)), got
    if sg == 148:  # box 3's lattice is not kept by the 3-fold: spglib sees 1 of the 3 rotations on the box's basis
        assert (got['rotations'], got['rotations_in_box']) == (3, 1), got


# ------------------------------------------------------------------ 6. random box
def test_random_box_is_seeded_and_covers_every_lattice(crystals):
    c = crystals[2]
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    a = [expand_crystal(c, 4, generator=g1, check=False)[1]['box'] for _ in range(60)]
    b = [expand_crystal(c, 4, generator=g2, check=False)[1]['box'] for _ in range(60)]
    assert a == b and set(a) == set(range(7))
