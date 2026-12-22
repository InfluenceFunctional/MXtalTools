"""
A Z'=1 crystal re-described as a P1 crystal of N molecules: the P1 unit cell for the target Z.

A crystal with Z_A molecules per primitive cell fits a periodic box of N = k Z_A molecules in a(k) ways: the box
lattice can be any index-k sublattice of the crystal's primitive lattice (a(1) = 1, a(2) = 7, a(3) = 13, a(4) = 35,
a(8) = 155). Each choice is a different box shape holding the same crystal, so a sampler of N-molecule P1 boxes sees
the crystal in all a(k) of them, with equal weight; a training row picks one uniformly at random.

expand_params builds one choice. The primitive lattice is read from the operators themselves: the pure translations
among them are the centring vectors, so centred settings (C, I, F, R in hexagonal axes) need no table. The box
lattice is P H (P: a primitive basis, H: sublattice_bases(k)[box], both in the parent's fractional coordinates); it
is put in its tri_niggli reduced basis by crystal_fd.ops.triclinic_basis, so each box lattice has one cell. Every
molecule of the parent (each operator image, under every lattice translation) is mapped into that box and the
copies equal modulo the box are merged, leaving exactly N.

Conventions as zp_doubling (mxtaltools: a along x, b in the xy plane, molecule atoms = R(rotvec) diag(h, 1, 1) X_std
+ T_fc f). An operator (W, w) moves a centre to W f + w and a pose to (T_fc W T_fc^-1) R diag(h, 1, 1), as
MolCrystalOps._transform_aunit_params does; the new cell's frame is reached by U = T_fc(new) V^-1 (V: the new lattice
vectors in the parent's frame); proper_rotvecs splits each pose into a canonical rotvec and a handedness.

Molecules come out in a fixed order (operator, then translation); nothing here pins or shuffles them.

expand_rows does the same for many crystals of one space group and setting at once (a loader's path; no
MolCrystalData is built). count_weight is the crystal's weight n_A = a(k) / (k |Rot_A|) in an N-molecule box, with
|Rot_A| the proper rotations of its point group (rotation_count); box_symmetry reads k, the space group and the same
weight off a P1 crystal's atoms with spglib, which also covers P1 crystals that were never expanded (search minima).
"""
from typing import Optional

import torch

from mxtaltools.common.geometry_utils import batch_compute_fractional_transform, rotvec2rotmat
from mxtaltools.constants.space_group_info import SYM_OPS
from mxtaltools.crystal_building.zp_doubling import _molecule_of, _t_fc, _unit_cell_frac, proper_rotvecs
from mxtaltools.crystal_fd.ops import cell_from_metric_tensor, triclinic_basis

F64 = torch.float64
#: common denominator of every centring translation (halves for C, I, F; thirds for R in hexagonal axes)
_DEN = 6
#: fractional distance below which two molecule centres count as the same modulo the box
_MERGE_TOL = 1e-5



def proper_rotvecs_polar(poses: torch.Tensor):
    """zp_doubling.proper_rotvecs for poses within ~1e-5 of orthogonal, with the polar projection done by three
    Newton steps X <- (X + X^-T) / 2 instead of an SVD (several times cheaper in batches; for a deviation e the
    error after three steps is of order e^8). Same outputs as proper_rotvecs to rounding
    (tests/test_p1_expansion.py)."""
    from mxtaltools.common.geometry_utils import rotmat2rotvec_stable
    from mxtaltools.crystal_building.utils import canonicalize_rotvec
    h = torch.sign(torch.linalg.det(poses))
    flip = torch.ones(len(poses), 3, dtype=poses.dtype, device=poses.device)
    flip[:, 0] = h
    rot = poses * flip[:, None, :]
    for _ in range(3):
        rot = 0.5 * (rot + torch.linalg.inv(rot).transpose(1, 2))
    return canonicalize_rotvec(rotmat2rotvec_stable(rot)), h


def n_box_lattices(k: int) -> int:
    """a(k), the number of index-k sublattices of a 3D lattice: sum over d | k of d times the sum of the divisors of
    d."""
    return sum(d * sum(e for e in range(1, d + 1) if d % e == 0) for d in range(1, k + 1) if k % d == 0)


def sublattice_bases(k: int) -> torch.Tensor:
    """[a(k), 3, 3] long: every index-k sublattice of Z^3 once, as the lower-triangular column Hermite normal form H
    of the lattice H Z^3: diagonal (a, d, f) with a d f = k, 0 <= H[1, 0] < d, 0 <= H[2, 0], H[2, 1] < f."""
    if k < 1:
        raise ValueError(f'k must be a positive integer, got {k}')
    out = []
    for a in range(1, k + 1):
        if k % a:
            continue
        for d in range(1, k // a + 1):
            if (k // a) % d:
                continue
            f = k // (a * d)
            for b in range(d):
                for c in range(f):
                    for e in range(f):
                        out.append([[a, 0, 0], [b, d, 0], [c, e, f]])
    return torch.tensor(out, dtype=torch.long)


def _lattice_basis(cols):
    """3 integer column vectors (lists) spanning the full-rank lattice spanned by `cols`, triangular with positive
    pivots (Euclid on each row in turn)."""
    cols = [list(c) for c in cols if any(c)]
    basis = []
    for i in range(3):
        piv, rest = None, []
        for c in cols:
            if c[i] == 0:
                rest.append(c)
            elif piv is None:
                piv = c
            else:
                while c[i] != 0:
                    q = piv[i] // c[i]
                    piv = [p - q * x for p, x in zip(piv, c)]
                    piv, c = c, piv
                if any(c):
                    rest.append(c)
        if piv is None:
            raise ValueError('the operators do not span a 3D lattice')
        if piv[i] < 0:
            piv = [-x for x in piv]
        basis.append(piv)
        cols = rest
    return basis


def primitive_content(ops) -> tuple:
    """(Z_A, number of centring vectors c, P): the molecules per primitive cell of a Z'=1 crystal with these
    operators ([Z, 4, 4] fractional affine), the order of its centring, and a primitive basis P [3, 3] float64
    (columns, in the operators' fractional coordinates, det P = 1 / c > 0). Raises ValueError when a centring vector
    is not a multiple of 1/6 or Z is not a multiple of c."""
    ops = torch.as_tensor(ops, dtype=F64).reshape(-1, 4, 4)
    W, w = ops[:, :3, :3], ops[:, :3, 3]
    pure = (W - torch.eye(3, dtype=F64)).abs().amax((1, 2)) < 1e-6
    t = w[pure] - torch.floor(w[pure] + 1e-9)
    n = torch.round(t * _DEN)
    if bool(((t * _DEN - n).abs() > 1e-6).any()):
        raise ValueError(f'centring vectors {t.tolist()} are not multiples of 1/{_DEN}')
    c, z = int(pure.sum()), len(ops)
    if z % c:
        raise ValueError(f'{z} operators are not a multiple of the {c} centring vectors')
    gens = [[_DEN if i == j else 0 for i in range(3)] for j in range(3)] + [[int(x) for x in v] for v in n.tolist()]
    basis = torch.tensor(_lattice_basis(gens), dtype=F64).T / _DEN
    return z // c, c, basis


def _merge_mod1(x: torch.Tensor, tol: float = _MERGE_TOL) -> torch.Tensor:
    """indices of the rows of x [n, 3] kept when rows equal modulo 1 (within tol in every component) are merged, the
    first of each group kept."""
    d = x[:, None] - x[None]
    d = d - torch.round(d)
    same = d.abs().amax(-1) < tol
    earlier = torch.tril(same, diagonal=-1).any(1)
    return torch.nonzero(~earlier).flatten()


def expand_params(lengths, angles, centroid, rotvec, handedness: float, ops, n_molecules: int, box: int = 0) -> dict:
    """The P1 description, with n_molecules molecules, of the Z'=1 crystal with cell (lengths [3], angles [3] in
    radians), first molecule (fractional centroid [3], rotvec [3], handedness) and operators ops [Z, 4, 4], on box
    lattice `box` (an index into sublattice_bases(k), k = n_molecules / Z_A).

    Returns dict(lengths [3], angles [3] (radians), centroid [N, 3] in [0, 1), rotvec [N, 3] (canonical, +z
    hemisphere), handedness [N], basis [3, 3] = the box vectors (columns) in the parent's fractional coordinates,
    sublattice [3, 3] long = H, box, k, z_a, n_centring, n_boxes = a(k)), all float64. Raises ValueError when
    n_molecules is not a positive multiple of Z_A or box is out of range, RuntimeError when the reduced basis is not a
    proper change of basis or the merge does not leave exactly n_molecules molecules."""
    lengths, angles, centroid, rotvec = (torch.as_tensor(x, dtype=F64).reshape(-1)[:3]
                                         for x in (lengths, angles, centroid, rotvec))
    ops = torch.as_tensor(ops, dtype=F64).reshape(-1, 4, 4)
    z_a, c, P = primitive_content(ops)
    if n_molecules < 1 or n_molecules % z_a:
        raise ValueError(f'a box of {n_molecules} molecules does not hold whole primitive cells of {z_a} molecules')
    k = n_molecules // z_a
    H_all = sublattice_bases(k)
    if not 0 <= box < len(H_all):
        raise ValueError(f'box {box} is not one of the {len(H_all)} index-{k} box lattices')
    H = H_all[box]
    t_fc = _t_fc(lengths, angles)

    # the box lattice in its reduced basis
    B = P @ H.to(F64)
    V = t_fc @ B
    N_red, _, _, _ = triclinic_basis(cell_from_metric_tensor((V.T @ V)[None]))
    N_red = N_red[0].to(F64)
    if round(float(torch.linalg.det(N_red))) != 1:
        raise RuntimeError('the reduced basis is not a proper change of basis')
    B = B @ N_red
    V = t_fc @ B
    cell = cell_from_metric_tensor((V.T @ V)[None])[0]
    new_lengths, new_angles = cell[:3], cell[3:]
    u = _t_fc(new_lengths, new_angles) @ torch.linalg.inv(V)
    if not (torch.allclose(u @ u.T, torch.eye(3, dtype=F64), atol=1e-6) and torch.linalg.det(u) > 0):
        raise RuntimeError('the box cell is not a proper rotation of the parent lattice')

    # primitive translations, one per class modulo the box: 0 <= x_i < H_ii in primitive coordinates
    diag = [int(H[i, i]) for i in range(3)]
    reps = torch.cartesian_prod(*[torch.arange(n, dtype=F64) for n in diag]).reshape(-1, 3)
    shifts = reps @ P.T
    B_inv = torch.linalg.inv(B)

    # every operator image (centring included) under every such translation, in box coordinates, merged modulo the box
    W, w = ops[:, :3, :3], ops[:, :3, 3]
    images = torch.einsum('zij,j->zi', W, centroid) + w  # [Z, 3]
    cand = (images[:, None] + shifts[None]) @ B_inv.T  # [Z, T, 3]
    cand = (cand - torch.floor(cand)).reshape(-1, 3)
    keep = _merge_mod1(cand)
    if len(keep) != n_molecules:
        raise RuntimeError(f'{len(keep)} distinct molecules in the box, expected {n_molecules}')
    pose0 = rotvec2rotmat(rotvec[None].to(F64))[0].to(F64) @ torch.diag(
        torch.tensor([float(handedness), 1.0, 1.0], dtype=F64))
    poses = u @ t_fc @ W @ torch.linalg.inv(t_fc) @ pose0  # [Z, 3, 3]
    poses = poses[:, None].expand(-1, len(shifts), -1, -1).reshape(-1, 3, 3)[keep]
    cen = cand[keep]
    cen = cen - torch.floor(cen)
    rv, h = proper_rotvecs(poses)
    return dict(lengths=new_lengths, angles=new_angles, centroid=cen, rotvec=rv.to(F64), handedness=h.to(F64),
                basis=B, sublattice=H, box=box, k=k, z_a=z_a, n_centring=c, n_boxes=len(H_all))


def _shifts_and_keep(ops: torch.Tensor, P: torch.Tensor, H: torch.Tensor):
    """(shifts [k, 3], keep [N] long): the primitive translations expand_params adds to each operator image, and the
    indices (operator-major, then translation) of the candidates it keeps. Two candidates coincide modulo the box
    exactly when their operators share the rotation part and their translations differ by a box vector, whatever the
    centre, so for a molecule in general position the kept set depends only on the operators and the box lattice; it
    is read here at one fixed, generic centre."""
    W, w = ops[:, :3, :3], ops[:, :3, 3]
    diag = [int(H[i, i]) for i in range(3)]
    reps = torch.cartesian_prod(*[torch.arange(n, dtype=F64) for n in diag]).reshape(-1, 3)
    shifts = reps @ P.T
    generic = torch.tensor([0.1234567, 0.3571113, 0.6789012], dtype=F64)
    cand = ((W @ generic + w)[:, None] + shifts[None]) @ torch.linalg.inv(P @ H.to(F64)).T
    return shifts, _merge_mod1((cand - torch.floor(cand)).reshape(-1, 3))


def expand_rows(cell, centroid, rotvec, handedness, ops, n_molecules: int, box, reduce_device=None,
                reduce_chunk: int = 256) -> dict:
    """expand_params for many crystals of one space group (and setting) at once: cell [B, 6] (lengths, angles in
    radians), centroid [B, 3], rotvec [B, 3], handedness [B], ops [Z, 4, 4], box [B] long (indices into
    sublattice_bases(k)). Returns dict(cell [B, 6] (the reduced box cell), centroid [B, N, 3] in [0, 1), rotvec
    [B, N, 3], handedness [B, N], basis [B, 3, 3], box [B], k, z_a, n_boxes), float64, rows and molecules in
    expand_params' order: row b equals expand_params on row b (tests/test_p1_expansion.py checks it). Raises as
    expand_params does. reduce_device runs the reduced-basis search (crystal_fd.ops.triclinic_basis, most of the
    cost) on that device in chunks of reduce_chunk rows; the result is the same integer basis change, and everything
    else stays on the CPU."""
    cell = torch.as_tensor(cell, dtype=F64).reshape(-1, 6)
    n = cell.shape[0]
    centroid = torch.as_tensor(centroid, dtype=F64).reshape(n, -1)[:, :3]
    rotvec = torch.as_tensor(rotvec, dtype=F64).reshape(n, -1)[:, :3]
    handedness = torch.as_tensor(handedness, dtype=F64).reshape(n)
    box = torch.as_tensor(box, dtype=torch.long).reshape(n)
    ops = torch.as_tensor(ops, dtype=F64).reshape(-1, 4, 4)
    z_a, c, P = primitive_content(ops)
    if n_molecules < 1 or n_molecules % z_a:
        raise ValueError(f'a box of {n_molecules} molecules does not hold whole primitive cells of {z_a} molecules')
    k = n_molecules // z_a
    H_all = sublattice_bases(k)
    if n and not (0 <= int(box.min()) and int(box.max()) < len(H_all)):
        raise ValueError(f'box indices must lie in [0, {len(H_all)}) for index-{k} box lattices')
    W, w = ops[:, :3, :3], ops[:, :3, 3]
    t_fc = batch_compute_fractional_transform(cell[:, :3], cell[:, 3:])[0].to(F64)
    t_cf = torch.linalg.inv(t_fc)
    out = dict(cell=torch.zeros(n, 6, dtype=F64), centroid=torch.zeros(n, n_molecules, 3, dtype=F64),
               rotvec=torch.zeros(n, n_molecules, 3, dtype=F64), handedness=torch.zeros(n, n_molecules, dtype=F64),
               basis=torch.zeros(n, 3, 3, dtype=F64), box=box.clone(), k=k, z_a=z_a, n_boxes=len(H_all))
    flip = torch.ones(n, 3, dtype=F64)
    flip[:, 0] = handedness
    pose0 = rotvec2rotmat(rotvec).to(F64) * flip[:, None, :]  # R diag(h, 1, 1)
    for b in torch.unique(box).tolist():
        rows = torch.nonzero(box == b).flatten()
        H = H_all[b].to(F64)
        shifts, keep = _shifts_and_keep(ops, P, H)
        B0 = P @ H
        V = t_fc[rows] @ B0
        G = (V.transpose(1, 2) @ V)
        if reduce_device is not None:
            G = G.to(reduce_device)
        N_red = triclinic_basis(cell_from_metric_tensor(G), chunk=reduce_chunk)[0].cpu().to(F64)
        if bool((torch.linalg.det(N_red).round() != 1).any()):
            raise RuntimeError('the reduced basis is not a proper change of basis')
        B = B0 @ N_red
        V = t_fc[rows] @ B
        new_cell = cell_from_metric_tensor(V.transpose(1, 2) @ V)
        u = batch_compute_fractional_transform(new_cell[:, :3], new_cell[:, 3:])[0].to(F64) @ torch.linalg.inv(V)
        eye = torch.eye(3, dtype=F64).expand(len(rows), 3, 3)
        if not (torch.allclose(u @ u.transpose(1, 2), eye, atol=1e-6) and bool((torch.linalg.det(u) > 0).all())):
            raise RuntimeError('a box cell is not a proper rotation of its parent lattice')
        images = torch.einsum('zij,rj->rzi', W, centroid[rows]) + w  # [r, Z, 3]
        cand = (images[:, :, None] + shifts[None, None]).reshape(len(rows), -1, 3)[:, keep]  # [r, N, 3]
        cen = torch.einsum('rij,rnj->rni', torch.linalg.inv(B), cand)
        op_of = torch.arange(len(ops)).repeat_interleave(len(shifts))[keep]  # [N]
        poses = u[:, None] @ t_fc[rows][:, None] @ W[op_of][None] @ t_cf[rows][:, None] @ pose0[rows][:, None]
        rv, h = proper_rotvecs_polar(poses.reshape(-1, 3, 3))
        out['cell'][rows] = new_cell
        out['centroid'][rows] = cen - torch.floor(cen)
        out['rotvec'][rows] = rv.to(F64).reshape(len(rows), -1, 3)
        out['handedness'][rows] = h.to(F64).reshape(len(rows), -1)
        out['basis'][rows] = B
    return out


def reduce_p1_rows(cell, centroid, rotvec, handedness, reduce_device=None, reduce_chunk: int = 256) -> dict:
    """P1 boxes put in their tri_niggli reduced basis, crystal unchanged: cell [B, 6] (lengths, angles in radians),
    centroid [B, N, 3] fractional, rotvec [B, N, 3], handedness [B, N]. A basis change N (new vectors = old vectors N,
    det +1, crystal_fd.ops.triclinic_basis) maps a centre f to N^-1 f, wrapped into [0, 1), and a pose to U pose with
    U = T_fc(new) (T_fc(old) N)^-1, the frame rotation of expand_params. Returns dict(cell, centroid, rotvec (canonical),
    handedness, change [B, 3, 3] long), float64. The reduced cell of a lattice does not depend on the basis it came in
    (tests/test_p1_expansion.py scrambles one); molecule order is kept. reduce_device / reduce_chunk run the
    reduced-basis search there, as in expand_rows."""
    cell = torch.as_tensor(cell, dtype=F64).reshape(-1, 6)
    n = cell.shape[0]
    centroid = torch.as_tensor(centroid, dtype=F64).reshape(n, -1, 3)
    m = centroid.shape[1]
    rotvec = torch.as_tensor(rotvec, dtype=F64).reshape(n, m, 3)
    handedness = torch.as_tensor(handedness, dtype=F64).reshape(n, m)
    change, new_cell, _, _ = triclinic_basis(cell if reduce_device is None else cell.to(reduce_device),
                                             chunk=reduce_chunk)
    change, new_cell = change.cpu(), new_cell.cpu()
    Nf = change.to(F64)
    if bool((torch.linalg.det(Nf).round() != 1).any()):
        raise RuntimeError('the reduced basis is not a proper change of basis')
    t_fc = batch_compute_fractional_transform(cell[:, :3], cell[:, 3:])[0].to(F64)
    V = t_fc @ Nf
    u = batch_compute_fractional_transform(new_cell[:, :3], new_cell[:, 3:])[0].to(F64) @ torch.linalg.inv(V)
    cen = torch.einsum('bij,bnj->bni', torch.linalg.inv(Nf), centroid)
    flip = torch.ones(n, m, 3, dtype=F64)
    flip[..., 0] = handedness
    poses = u[:, None] @ (rotvec2rotmat(rotvec.reshape(-1, 3)).to(F64).reshape(n, m, 3, 3) * flip[:, :, None, :])
    rv, h = proper_rotvecs_polar(poses.reshape(-1, 3, 3))
    return dict(cell=new_cell.to(F64), centroid=cen - torch.floor(cen), rotvec=rv.to(F64).reshape(n, m, 3),
                handedness=h.to(F64).reshape(n, m), change=change)


def random_p1_batch(molecule, n_molecules: int, n_plus: int, n_rows: int, reduced: bool = True,
                    target_packing_coeff=None, seed: Optional[int] = None):
    """Collated MolCrystalData of n_rows random P1 boxes (sg 1, Z' = n_molecules), each n_molecules copies of
    `molecule` (a MolData), the first n_plus at hand +1 and the rest -1: random starts for a P1 search at a fixed hand
    composition. Cells, centres and orientations come from MolCrystalOps.sample_random_reduced_crystal_parameters
    (reduced=True) or sample_random_crystal_parameters, both with keep_handedness=True; `seed` is forwarded (it
    reseeds the global torch RNG). Hands are a property of the MXtalTools default frame (std_orientation True)."""
    from mxtaltools.dataset_utils.data_classes import MolCrystalData
    from mxtaltools.dataset_utils.utils import collate_data_list
    N = int(n_molecules)
    if not 0 <= n_plus <= N:
        raise ValueError(f'n_plus must lie in [0, {N}], got {n_plus}')
    hands = torch.ones(N)
    hands[n_plus:] = -1
    rows = [MolCrystalData(molecule=[molecule.clone() for _ in range(N)] if N > 1 else molecule.clone(), sg_ind=1,
                           z_prime=torch.tensor([N]), max_z_prime=N,
                           cell_lengths=torch.full((3,), 10.0), cell_angles=torch.full((3,), torch.pi / 2),
                           aunit_centroid=torch.full((3 * N,), 0.5), aunit_orientation=torch.full((3 * N,), 0.1),
                           aunit_handedness=hands.clone(), do_box_analysis=True)
            for _ in range(n_rows)]
    b = collate_data_list(rows, max_z_prime=N)
    if reduced:
        b.sample_random_reduced_crystal_parameters(target_packing_coeff, seed=seed, keep_handedness=True)
    else:
        b.sample_random_crystal_parameters(target_packing_coeff, seed=seed, keep_handedness=True)
    return b


def rotation_count(ops) -> int:
    """|Rot_A|: the number of distinct proper rotation parts (det +1) among the operators ([Z, 4, 4] fractional
    affine); centring copies of a rotation count once."""
    W = torch.as_tensor(ops, dtype=F64).reshape(-1, 4, 4)[:, :3, :3]
    proper = W[torch.linalg.det(W) > 0]
    return len(torch.unique(torch.round(proper).long().reshape(-1, 9), dim=0))


def has_improper(ops) -> bool:
    """True when an operator ([Z, 4, 4] fractional affine) inverts handedness (rotation part of det -1)."""
    W = torch.as_tensor(ops, dtype=F64).reshape(-1, 4, 4)[:, :3, :3]
    return bool((torch.linalg.det(W) < 0).any())


def count_weight(ops, n_molecules: int, twin_counted: bool = False) -> float:
    """n_A = a(k) / (k |Rot_A|): the weight of the crystal's copies in an n_molecules-molecule P1 box (k = n_molecules
    / Z_A), the term ln n_A subtracted when box probabilities are turned into per-molecule free energies of the
    infinite crystal. Raises ValueError when n_molecules is not a multiple of Z_A.

    A crystal with no improper operation has a mirror twin. ``twin_counted``: the box probability p_A this weight is
    used with counts the twin as A, and the box can hold it (its composition is its own mirror image: an achiral
    molecule, or as many units of either hand). The weight of such a crystal is then doubled; a crystal with an
    improper operation is its own twin and keeps its weight. An RDF is the same for both twins, so identity by RDF
    counts the twin."""
    z_a = primitive_content(ops)[0]
    if n_molecules < 1 or n_molecules % z_a:
        raise ValueError(f'a box of {n_molecules} molecules does not hold whole primitive cells of {z_a} molecules')
    k = n_molecules // z_a
    twins = 2 if twin_counted and not has_improper(ops) else 1
    return twins * n_box_lattices(k) / (k * rotation_count(ops))


def box_symmetry(crystal, symprec: float = 1e-3) -> dict:
    """spglib's reading of a P1 crystal (a single MolCrystalData, sg 1): dict(sg, k, rotations, rotations_in_box,
    z_a, count_weight). sg is the space group spglib finds; k the number of the crystal's lattice translations inside
    the box (spglib's pure translations); rotations = |Rot_A|, the proper rotations of sg's point group; z_a = Z' / k;
    count_weight = a(k) / (k |Rot_A|), the mirror twin not counted (count_weight's default). rotations_in_box counts only the rotations that map this box's lattice onto
    itself, all that spglib can express on the box's own basis: a rotation that maps the box lattice onto another of
    the a(k) does not appear, which is why the weight takes |Rot_A| from the space group. The unit cell is built as
    the energy routes build it (mol2ucell, std_orientation=True). For an expanded crystal the weight agrees with
    count_weight of the parent's operators (tests/test_p1_expansion.py)."""
    import spglib
    f, z, t_fc = _unit_cell_frac(crystal)
    lattice = t_fc.T.numpy()  # spglib: lattice vectors as rows
    data = spglib.get_symmetry_dataset((lattice, f.numpy(), z.numpy()), symprec=symprec)
    if data is None:
        raise RuntimeError('spglib found no symmetry dataset')
    rot = torch.as_tensor(data.rotations if hasattr(data, 'rotations') else data['rotations']).long()
    sg = int(data.number if hasattr(data, 'number') else data['number'])
    k = int(((rot - torch.eye(3, dtype=torch.long)).abs().reshape(len(rot), -1).sum(1) == 0).sum())
    det = torch.linalg.det(rot.double())
    in_box = len(torch.unique(rot[det > 0].reshape(-1, 9), dim=0))
    n_rot = rotation_count(SYM_OPS[sg])
    if n_rot % in_box:
        raise RuntimeError(f'{in_box} rotations in the box do not divide the {n_rot} of space group {sg}')
    zp = int(crystal.z_prime)
    return dict(sg=sg, k=k, rotations=n_rot, rotations_in_box=in_box, z_a=zp // k,
                count_weight=n_box_lattices(k) / (k * n_rot))


def expansion_deviation(parent, expanded, basis: torch.Tensor) -> tuple:
    """(largest distance in Angstrom from an atom of the expanded P1 unit cell to the nearest atom of the same
    element of the parent crystal, smallest distance between two expanded atoms modulo the box). Both unit cells are
    built by mol2ucell(std_orientation=True) as the energy routes build them; `basis` [3, 3] holds the box vectors in
    the parent's fractional coordinates (expand_params' 'basis'). With the expanded cell holding N times the
    molecule's atoms, every atom on the parent and no two coinciding, the expanded cell is the parent crystal modulo
    the box, atom for atom. Neither crystal is modified."""
    fp, zp, t_fc_p = _unit_cell_frac(parent)
    fe, ze, t_fc_e = _unit_cell_frac(expanded)
    x = fe @ basis.to(F64).T  # expanded atoms in the parent's fractional coordinates
    worst = 0.0
    for e in torch.unique(ze):
        a, b = x[ze == e], fp[zp == e]
        if len(b) == 0:
            return float('inf'), 0.0
        d = a[:, None] - b[None]
        d = d - torch.round(d)
        worst = max(worst, float(torch.linalg.norm(d @ t_fc_p.T, dim=-1).min(1).values.max()))
    d = fe[:, None] - fe[None]
    d = d - torch.round(d)
    sep = torch.linalg.norm(d @ t_fc_e.T, dim=-1) + torch.eye(len(fe), dtype=F64) * 1e9
    return worst, float(sep.min())


def expand_crystal(crystal, n_molecules: int, box: Optional[int] = None, generator: Optional[torch.Generator] = None,
                   check: bool = True, tol: float = 1e-3):
    """(p1, params): the P1 MolCrystalData (sg 1, Z' = n_molecules) describing the Z'=1 crystal `crystal`, and the
    expand_params dict it was built from, with 'deviation' and 'min_separation' added when check=True. `crystal` is
    a single MolCrystalData and is not modified; its symmetry_operators (SYM_OPS[sg] if absent) and first molecule's
    pose are read, and z, pos and any of x, smiles, identifier, mol_volume, mass and radius it carries go into every
    molecule. box=None draws the box lattice uniformly with `generator`. check=True rebuilds both unit cells and
    raises RuntimeError unless every expanded atom is within `tol` Angstrom of a parent atom of its element and no
    two expanded atoms are within 0.1 Angstrom modulo the box. Raises ValueError for a Z' > 1 parent and from
    expand_params. Cell parameters and poses are stored float32, as search outputs are; energies are not copied (per
    molecule they equal the parent's)."""
    from mxtaltools.dataset_utils.data_classes import MolCrystalData
    from mxtaltools.dataset_utils.utils import collate_data_list
    if int(crystal.z_prime) != 1:
        raise ValueError(f"expand_crystal needs a Z'=1 crystal, got Z'={int(crystal.z_prime)}")
    if 'symmetry_operators' in crystal.keys() and crystal.symmetry_operators is not None:
        ops = torch.as_tensor(crystal.symmetry_operators, dtype=F64).reshape(-1, 4, 4)
    else:
        ops = torch.as_tensor(SYM_OPS[int(crystal.sg_ind)], dtype=F64)
    if box is None:
        z_a = primitive_content(ops)[0]
        if n_molecules < 1 or n_molecules % z_a:
            raise ValueError(f'a box of {n_molecules} molecules does not hold whole primitive cells of {z_a} molecules')
        box = int(torch.randint(n_box_lattices(n_molecules // z_a), (1,), generator=generator))
    out = expand_params(crystal.cell_lengths.reshape(-1), crystal.cell_angles.reshape(-1),
                        crystal.aunit_centroid.reshape(-1)[:3], crystal.aunit_orientation.reshape(-1)[:3],
                        float(crystal.aunit_handedness.reshape(-1)[0]), ops, n_molecules, box)
    mol = _molecule_of(crystal)
    p1 = MolCrystalData(
        molecule=[mol.clone() for _ in range(n_molecules)] if n_molecules > 1 else mol, sg_ind=1,
        z_prime=torch.tensor([n_molecules]), max_z_prime=n_molecules,
        cell_lengths=out['lengths'].float(), cell_angles=out['angles'].float(),
        aunit_centroid=out['centroid'].reshape(-1).float(), aunit_orientation=out['rotvec'].reshape(-1).float(),
        aunit_handedness=out['handedness'].float(), identifier=getattr(crystal, 'identifier', None),
        do_box_analysis=True)
    # round trip through a batch: the attribute shapes of search outputs (run_search saves batch_to_list items)
    p1 = collate_data_list([p1], max_z_prime=n_molecules).batch_to_list()[0]
    if check:
        worst, sep = expansion_deviation(crystal, p1, out['basis'])
        out['deviation'], out['min_separation'] = worst, sep
        if worst > tol or sep < 0.1:
            raise RuntimeError(f'P1 crystal does not reproduce its parent: largest atom deviation {worst:.2e} A '
                               f'(tol {tol}), smallest separation {sep:.3f} A')
    return p1, out
