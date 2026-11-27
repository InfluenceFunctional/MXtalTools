"""Grimme D3 dispersion added to an MLIP trained without it.

For models whose reference energies carry no dispersion, e.g. MACE-CSP-25.2 (Hafizi, Gittins, Taylor and Day, 2026:
VASP PBE, dispersion to be added at use as D3 with Becke-Johnson damping). The D3 energy is computed by torch-dftd
(``pip install --no-deps torch-dftd``; an optional dependency, imported on first use) on this package's own batched
periodic neighbour list, so it is differentiable in the Cartesian positions and, through the edge shifts, in the cell.
"""
import torch

from mxtaltools.common.geometry_utils import fractional_transform
from mxtaltools.mlip_interfaces.pbc_neighbours import batched_pbc_neighbour_list

EDGES_PER_CHUNK = 250_000


class D3Dispersion:
    """D3 dispersion energy of a batch of periodic cells or isolated molecules.

    Parameters
    ----------
    xc : str, default 'pbe'
        Functional whose D3 parameters are used (``torch_dftd.dftd3_xc_params.get_dftd3_default_params``).
    damping : str, default 'bj'
        'zero', 'bj', 'zerom' or 'bjm'.
    cutoff : float, default 15.0
        Pair cutoff, Angstrom. torch-dftd's default is 95 bohr (50.3 A); at the MACE-CSP-25.2 panel anchors,
        2026-11-19, 15 A put the D3 lattice term 0.2-1.1 kJ/mol above its 50 A value (the shift is nearly the same
        for two polymorphs of one molecule: paracetamol I and II differ by 3.59 at 50 A, 3.56 at 15 A) and 25 A
        within 0.25 kJ/mol.
    cnthr : float, default 15.0
        Coordination-number cutoff, Angstrom; clipped to `cutoff`.
    n_chunks : int or None
        Passed to torch-dftd to split the C6 computation and lower peak memory; None: one chunk per
        ``EDGES_PER_CHUNK`` edges of each call.
    """

    def __init__(self, xc='pbe', damping='bj', cutoff=15.0, cnthr=15.0, n_chunks=None):
        from torch_dftd.dftd3_xc_params import get_dftd3_default_params
        from torch_dftd.nn.dftd3_module import DFTD3Module
        self.xc, self.damping, self.cutoff = xc, damping, float(cutoff)
        self.module = DFTD3Module(get_dftd3_default_params(damping, xc), cutoff=float(cutoff),
                                  cnthr=min(float(cnthr), float(cutoff)), dtype=torch.float64, bidirectional=True,
                                  n_chunks=n_chunks)
        self.n_chunks = n_chunks
        self._device = None

    def __call__(self, z, pos, batch_ind, T_fc, pbc=True):
        """
        Parameters
        ----------
        z : torch.Tensor
            [N] atomic numbers.
        pos : torch.Tensor
            [N] x 3 Cartesian positions (Angstrom), graphs concatenated, `batch_ind` sorted.
        batch_ind : torch.Tensor
            [N] graph index of each atom.
        T_fc : torch.Tensor
            [G, 3, 3] fractional-to-Cartesian matrices (column convention, as ``MolCrystalData.T_fc``); used for the
            periodic images when `pbc`, and only for the graph count otherwise.
        pbc : bool
            Periodic on all three axes, or isolated (no images).

        Returns
        -------
        torch.Tensor
            [G] D3 energy per graph in eV, in `pos`'s dtype, differentiable in `pos` and `T_fc`.
        """
        if self._device != pos.device:
            self.module = self.module.to(pos.device)
            self._device = pos.device
        cells_t = T_fc.transpose(-2, -1)
        e_i, e_s, e_g = batched_pbc_neighbour_list(pos.detach(), batch_ind, cells_t.detach(), self.cutoff, pbc=pbc)
        shifts = fractional_transform(e_s.to(T_fc.dtype), T_fc[e_g]) if pbc else pos.new_zeros((e_g.numel(), 3))
        # torch-dftd: r_ij = |pos_i - (pos_j + shift)|, the neighbour list's convention; `cell` sizes the per-graph
        # sum (and is read only by the three-body term, which is off). The graphs go to torch-dftd in groups of at
        # most EDGES_PER_CHUNK edges (one graph alone when it has more), each graph's energy depending on its own
        # atoms and edges only. This bounds the peak: unsplit, 8 crystals of up to 160 atoms at 15 A ran a 6.4 GB GPU
        # cap out of memory (2026-11-19). It also keeps torch-dftd's own C6 chunking (n_chunks) off multi-graph
        # calls: it sizes a chunk as ceil(n_edges / n_chunks) in float32, which past ~2^24 edges rounds down and drops
        # the last edges (99,258,020 edges in 398 chunks lost 4 and raised a size mismatch: acr_nov25 tb_macecspl,
        # 2026-11-27)
        G = T_fc.shape[0]
        order = torch.argsort(e_g, stable=True)
        e_i, e_g, shifts = e_i[:, order], e_g[order], shifts[order]
        n_e = torch.bincount(e_g, minlength=G).tolist()
        a_ptr = [0] + torch.cumsum(torch.bincount(batch_ind, minlength=G), 0).tolist()
        e_ptr = [0]
        for n in n_e:
            e_ptr.append(e_ptr[-1] + n)
        out, g0 = [], 0
        while g0 < G:
            g1 = g0 + 1
            while g1 < G and e_ptr[g1 + 1] - e_ptr[g0] <= EDGES_PER_CHUNK:
                g1 += 1
            (a0, a1), (s0, s1) = (a_ptr[g0], a_ptr[g1]), (e_ptr[g0], e_ptr[g1])
            n_edges = s1 - s0
            # one graph over EDGES_PER_CHUNK: torch-dftd's chunks, exact below 2^24 edges (the float32 quotient's
            # error stays under 1 / n_chunks)
            k = self.n_chunks or -(-n_edges // EDGES_PER_CHUNK)
            if k > 1 and n_edges >= 2 ** 24:
                raise ValueError(f'D3Dispersion: one graph with {n_edges} edges at cutoff {self.cutoff} A; torch-dftd '
                                 f'chunks it inexactly past 2^24 edges')
            self.module.n_chunks = k if k > 1 else None
            out.append(self.module.calc_energy_batch(
                z[a0:a1].long(), pos[a0:a1].double(), e_i[:, s0:s1] - a0, cell=cells_t[g0:g1].double(),
                shift_pos=shifts[s0:s1].double(), batch=batch_ind[a0:a1] - g0, batch_edge=e_g[s0:s1] - g0,
                damping=self.damping))
            g0 = g1
        return torch.cat(out).to(pos.dtype)
