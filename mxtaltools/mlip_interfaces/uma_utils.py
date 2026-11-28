"""UMA (fairchem) energy evaluation for MXtalTools molecule and crystal batches.

Crystal path: :func:`compute_crystal_uma_on_mxt_batch` converts a crystal batch into
a collated fairchem ``AtomicData`` batch of full unit cells, attaches an externally
built neighbour list when the predictor asks for one, and returns one energy per
graph from a predictor made by :func:`init_uma_crystal_predictor`. Molecule path:
:func:`compute_molecule_uma_on_mxt_batch` evaluates isolated, non-periodic molecules.
Both substitute NaN for a batch whose prediction crashed (see
:func:`safe_predict_uma`). Per-phase timings and crash counts accumulate in
module-level counters that :func:`drain_uma_phase_timing` reports and resets.

Environment variables, read once at import:

``MXT_VECTORISED_ATOMICDATA``
    ``'0'`` sets :data:`USE_VECTORISED_ATOMICDATA` to False, so the crystal path
    builds one ``AtomicData`` per graph (:func:`batch_to_fairchem_atomicdata`) and
    collates them, instead of calling :func:`batch_to_fairchem_batch`. Any other
    value, or unset, leaves it True.
``MXT_UMA_EXTERNAL_GRAPH``
    ``'0'`` sets :data:`USE_UMA_EXTERNAL_GRAPH` to False; that flag is the default
    for ``external_graph_gen`` in :func:`crystal_inference_settings`. Any other
    value, or unset, leaves it True.
``MXT_UMA_GRAPH_TIMER``
    Any value other than ``'0'`` calls :func:`install_uma_graph_timer` at import.
    Unset means off.

Importing the module also calls ``torch.serialization.add_safe_globals([slice])``.
"""

import os
import time
from typing import Optional

import numpy as np
from ase import Atoms
from ase.cell import Cell
from fairchem.core.calculate import pretrained_mlip
from fairchem.core.datasets.atomic_data import AtomicData, atomicdata_list_to_batch
from fairchem.core.units.mlip_unit.api.inference import InferenceSettings
import torch

from mxtaltools.common.utils import is_cuda_oom
from mxtaltools.crystal_building.utils import unit_cell_gather_index, unit_cell_z
import torch.serialization

torch.serialization.add_safe_globals([slice])  # necessary for UMA loading on torch 2.6

#: Build the fairchem batch in one shot instead of one AtomicData per crystal.
#: Pure reindexing -- identical tensors, so identical energies (enforced by
#: tests/test_uma_atomicdata_vectorisation.py). Measured host cost on CPU, per leg:
#:
#:      graphs     list      vectorised   speedup
#:          25    3.4 ms       0.37 ms        9x
#:         100   16.7 ms       0.44 ms       38x
#:         400  143.1 ms       1.50 ms       96x
#:         800  324.5 ms       1.30 ms      249x
#:
#: The list path is superlinear in graph count (per-graph masks are O(total_atoms),
#: and collation calls __inc__ per key per graph, each an int() sync); the
#: vectorised one is flat. Two legs run per lattice energy, so double the saving.
#:
#: Set False to fall back to the list path -- the one switch to flip if anything
#: about the MLIP energies ever looks wrong.
#:
#: Overridable by MXT_VECTORISED_ATOMICDATA=0 so the fallback can be taken WITHOUT
#: editing source: a kill switch that needs a code change is not much of a kill
#: switch, and an A/B between the two paths must run identical source or it is
#: measuring the edit as well as the change.
USE_VECTORISED_ATOMICDATA = os.environ.get('MXT_VECTORISED_ATOMICDATA', '1') != '0'

#: Build the neighbour list OURSELVES (pbc_neighbours.batched_pbc_neighbour_list) and
#: hand it to fairchem, instead of letting the model run otf_graph inside its forward.
#:
#: WHY. Measured on the A100 (phase6_handoff.md §3.2): 26.8% of the UMA forward is
#: fairchem's internal graph construction. That is the same neighbour-list problem the
#: MACE route already solved, with the same builder.
#:
#: THIS IS NOT ONLY A SPEEDUP -- IT IS A CORRECTNESS CHANGE, in our favour, and the
#: energies can MOVE where the internal path was wrong:
#:   * fairchem's radius_graph_pbc_v2 documents that it "assumes that all atoms are
#:     within the unit cell": its shift range has no term for atoms outside the cell,
#:     and unit_cell_pos is NOT wrapped (measured fractional spread up to 2.4 cell
#:     widths on real CSD crystals). Our builder wraps internally and corrects the
#:     shifts exactly, so it cannot lose those edges.
#:   * the internal path truncates at max_neighbors=300 per atom. Physical cells top
#:     out ~141 so it never bites there, but the degenerate cells a policy emits
#:     early in training reach ~2710 neighbours and ARE truncated. Our list is exact.
#: Both differences appear at high-energy / unphysical configurations; on physical
#: cells the edge sets agree and the gate below holds the energies to the
#: nondeterminism floor.
#:
#: The flag sets the DEFAULT for crystal_inference_settings.external_graph_gen; the
#: call site keys off the predictor's own setting, so a predictor built either way
#: gets a consistent input. Env var is a kill switch only.
USE_UMA_EXTERNAL_GRAPH = os.environ.get('MXT_UMA_EXTERNAL_GRAPH', '1') != '0'

#: Per-phase seconds for the UMA energy call, mirroring AL_mace_utils' _PHASE_SECONDS.
#: The MACE route has had this since the hoist landed; this route had nothing, so
#: "the UMA forward is >99% of the call" rested on no standing measurement.
#:
#: 'graph' IS NESTED INSIDE 'forward' and does not add to the total. That is the whole
#: reason this exists: mxtaltools hands fairchem an empty edge_index and
#: crystal_inference_settings sets external_graph_gen=False, so the model runs
#: otf_graph and builds the neighbour list ITSELF, inside the forward. A plain
#: build/forward split therefore charges graph construction to the forward and
#: concludes the forward dominates -- which is true, uninformative, and exactly the
#: reading that would retire the neighbour-list question for the wrong reason.
#: drain_uma_phase_timing reports forward_ex_graph so the parts sum.
#:
#: Honest because safe_predict_uma synchronises on both sides; without that drain the
#: forward returns immediately and its cost lands on whichever later statement touches
#: the result.
#: 'ext_graph' is the EXTERNAL neighbour-list build (ours, outside the forward) and is
#: part of the total; 'graph' is fairchem's INTERNAL one (inside the forward, timed
#: only when install_uma_graph_timer is on) and is not. At most one of them is nonzero
#: on a given predictor, which is itself a diagnostic: both nonzero means two graph
#: builds are being paid for.
_PHASE_SECONDS = {'guard': 0.0, 'build': 0.0, 'forward': 0.0, 'graph': 0.0,
                  'ext_graph': 0.0}
_PHASE_CALLS = 0
_GRAPH_CALLS = 0
_EXT_GRAPH_CALLS = 0

#: Edges per external graph build, since the last drain. THE ONLY TRULY DYNAMIC
#: DIMENSION in this workload -- atoms per batch are fixed on an unconditional arm,
#: edges move with the cell geometry every step -- so it is what `edge_chunk_size`
#: has to be sized against, and init_uma_crystal_predictor's docstring says to log it
#: before setting one. Too small silently forces recompiles; too large pads. Free to
#: collect: a shape read, no synchronise, and only on the external-graph path.
_EDGES_MAX = 0
_EDGES_SUM = 0
_EDGES_CALLS = 0

#: Non-OOM UMA failures since the last drain, and the rows they poisoned.
#:
#: WHY THESE EXIST. This path used to substitute an all-ZEROS energy and tell nobody.
#: Zero is finite and of plausible magnitude, so every `isfinite` guard in the
#: pipeline passed it, and the flag was consumed locally -- the only trace was a
#: stdout line. A crashed GAS leg that way yields a lattice energy ~20,000 kJ/mol
#: BELOW anything physical, which reads as a spectacular discovery and is then
#: recorded permanently by ConditionLogZTracker's running minimum. Counted here and
#: reported by drain_uma_phase_timing so the question "has this ever fired?" is
#: answerable from metrics instead of archaeology.
_CRASH_CALLS = 0
_CRASH_ROWS = 0

#: Consecutive failed calls. Reset by any success, so this counts a STREAK rather
#: than a total: isolated blips are absorbed, a persistently broken MLIP is not.
#: Above the bound safe_predict_uma raises instead of substituting, because NaN
#: forever is a stalled run that still looks alive -- and this codebase has already
#: lost 13 hours to exactly that shape of failure.
_CONSECUTIVE_CRASHES = 0
MAX_CONSECUTIVE_CRASHES = 3


_install_done = False


def install_uma_graph_timer() -> bool:
    """
    Wrap fairchem's generate_graph so the on-device neighbour build can be separated
    from the rest of the forward. Returns whether anything was actually wrapped.

    Each wrapper calls the original and then, whether or not it raised, synchronises
    CUDA (when ``torch.cuda.is_available()``), adds the elapsed seconds to
    ``_PHASE_SECONDS['graph']`` and increments ``_GRAPH_CALLS``; both are reported
    and reset by :func:`drain_uma_phase_timing`.

    OFF BY DEFAULT: production never calls this, so the shipping path takes no extra
    wrapper. Call it from a profiling harness.

    PATCHES THE CALLER'S NAMESPACE, NOT THE DEFINING MODULE. escn_md does
    `from fairchem.core.graph.compute import generate_graph` at import, which binds
    the function object into escn_md's globals; rebinding
    fairchem.core.graph.compute.generate_graph afterwards leaves that copy untouched
    and the timer silently reads zero -- a swallowed diagnostic that presents as
    "graph construction is free". Both namespaces are patched, and the return value
    reports whether a binding was found at all rather than assuming one was.

    Idempotent once installed: after a call that wrapped at least one binding, later
    calls return True without wrapping again, so a harness that re-enters cannot stack
    wrappers and multiply-count the same call. A call that wrapped nothing leaves the
    timer uninstalled, and the next call tries again.

    Returns
    -------
    bool
        True if a ``generate_graph`` binding was wrapped by this call or an earlier
        one; False if neither module imports or neither exposes ``generate_graph``.
    """
    global _install_done
    if _install_done:
        return True

    targets = []
    try:
        import fairchem.core.graph.compute as _compute
        targets.append(_compute)
    except ImportError:
        pass
    try:
        import fairchem.core.models.uma.escn_md as _escn
        targets.append(_escn)
    except ImportError:
        pass

    wrapped_any = False
    for mod in targets:
        orig = getattr(mod, 'generate_graph', None)
        if orig is None:
            continue

        def _timed(*args, _orig=orig, **kwargs):
            global _GRAPH_CALLS
            _t = time.perf_counter()
            try:
                return _orig(*args, **kwargs)
            finally:
                # the graph build queues kernels; without a drain its cost lands on a
                # later phase and this timer reads near zero for the wrong reason
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _PHASE_SECONDS['graph'] += time.perf_counter() - _t
                _GRAPH_CALLS += 1

        setattr(mod, 'generate_graph', _timed)
        wrapped_any = True

    _install_done = wrapped_any
    return wrapped_any


#: Install at import when MXT_UMA_GRAPH_TIMER is set, so a RUN can have the graph
#: split without a code change -- the same reasoning as the other kill switches here.
#:
#: OFF by default: it adds a synchronise per graph build, and a measurement cost has
#: no business riding along on every production step. Turn it on for a profiling arm,
#: where `energy/uma_graph_frac_of_forward` is the only thing that separates on-device
#: graph construction from the rest of the forward -- measured at 2.6-6.1%, which is
#: why this is diagnostic rather than something to leave running.
if os.environ.get('MXT_UMA_GRAPH_TIMER', '0') != '0':
    install_uma_graph_timer()


def drain_uma_phase_timing():
    """Pop the accumulated per-phase seconds and counters, resetting them.

    Returns {} when no :func:`compute_crystal_uma_on_mxt_batch` call has returned
    from :func:`safe_predict_uma` since the last drain (``_PHASE_CALLS == 0``), so a
    stage that never calls uma logs nothing rather than zeros. In that case nothing
    is reset, so seconds or crash counts accumulated meanwhile carry into the next
    non-empty drain.

    Returns
    -------
    dict
        Keys, all prefixed ``energy/``:

        - ``uma_guard_s``, ``uma_build_s``, ``uma_forward_s``, ``uma_ext_graph_s``:
          ``time.perf_counter`` seconds spent in the density guard, the fairchem
          batch build, :func:`safe_predict_uma`, and the external neighbour-list
          build.
        - ``uma_calls``: crystal calls that returned from :func:`safe_predict_uma`.
        - ``uma_host_frac`` = (guard + build) / total and ``uma_forward_frac`` =
          forward / total, where total is the sum of the four phases above;
          present only when total > 0.
        - ``uma_flag_vectorised``: ``int(USE_VECTORISED_ATOMICDATA)`` at drain
          time.
        - ``uma_flag_external_graph``: external-graph builds divided by
          ``uma_calls``.
        - ``uma_edges_max``, ``uma_edges_mean``: maximum and mean edge count over
          the external-graph builds since the last drain; present only when at
          least one build recorded edges.
        - ``uma_graph_s``, ``uma_graph_calls``, ``uma_forward_ex_graph_s`` and,
          when forward > 0, ``uma_graph_frac_of_forward``: fairchem's internal
          graph build, which runs inside the forward and is excluded from total;
          present only when the :func:`install_uma_graph_timer` wrapper fired.
        - ``uma_crash_calls``, ``uma_crash_rows``: :func:`safe_predict_uma` calls
          counted as crashed (including one that then raised at the
          consecutive-crash bound), and rows filled with NaN by
          ``_crashed_energy``; always present, including as 0.

    Notes
    -----
    ``_CONSECUTIVE_CRASHES`` is not reset, so the crash streak checked by
    :func:`safe_predict_uma` spans drains. :func:`compute_molecule_uma_on_mxt_batch`
    can increment the crash counters but never ``_PHASE_CALLS``.
    """
    global _PHASE_CALLS, _GRAPH_CALLS, _EXT_GRAPH_CALLS, _CRASH_CALLS, _CRASH_ROWS
    global _EDGES_MAX, _EDGES_SUM, _EDGES_CALLS
    if not _PHASE_CALLS:
        return {}
    # 'graph' is nested inside 'forward', so it is excluded from the total;
    # 'ext_graph' happens outside the forward and counts
    total = sum(v for k, v in _PHASE_SECONDS.items() if k != 'graph')
    out = {f'energy/uma_{k}_s': v for k, v in _PHASE_SECONDS.items() if k != 'graph'}
    out['energy/uma_calls'] = _PHASE_CALLS
    if total > 0:
        out['energy/uma_host_frac'] = (_PHASE_SECONDS['guard']
                                       + _PHASE_SECONDS['build']) / total
        out['energy/uma_forward_frac'] = _PHASE_SECONDS['forward'] / total
    # which construction path ran, for the same reason the mace drain records its
    # flags: two arms otherwise log identical key sets with nothing to tell them apart
    out['energy/uma_flag_vectorised'] = int(USE_VECTORISED_ATOMICDATA)
    # the EXECUTED fraction, not the flag: a predictor built with external_graph_gen
    # off ignores the module flag entirely, and a flag that reports a branch that
    # never ran is how the a100_stab_aug16 battery lost an arm
    out['energy/uma_flag_external_graph'] = _EXT_GRAPH_CALLS / _PHASE_CALLS
    # what edge_chunk_size has to clear. Reported as MAX, not mean: the chunk has to
    # cover the worst batch or that batch recompiles.
    if _EDGES_CALLS:
        out['energy/uma_edges_max'] = _EDGES_MAX
        out['energy/uma_edges_mean'] = _EDGES_SUM / _EDGES_CALLS
    # only report the graph split when the timer was installed AND fired; a zero here
    # would otherwise be indistinguishable from "graph construction costs nothing"
    if _GRAPH_CALLS:
        out['energy/uma_graph_s'] = _PHASE_SECONDS['graph']
        out['energy/uma_graph_calls'] = _GRAPH_CALLS
        out['energy/uma_forward_ex_graph_s'] = (_PHASE_SECONDS['forward']
                                                - _PHASE_SECONDS['graph'])
        if _PHASE_SECONDS['forward'] > 0:
            out['energy/uma_graph_frac_of_forward'] = (_PHASE_SECONDS['graph']
                                                       / _PHASE_SECONDS['forward'])
    # ALWAYS reported, including as 0, unlike the conditional blocks above. A crash
    # counter that is absent when nothing crashed is indistinguishable in wandb from
    # one that was never wired up, and "is this instrumented?" is precisely the
    # question it exists to answer.
    out['energy/uma_crash_calls'] = _CRASH_CALLS
    out['energy/uma_crash_rows'] = _CRASH_ROWS

    for k in _PHASE_SECONDS:
        _PHASE_SECONDS[k] = 0.0
    _PHASE_CALLS = 0
    _GRAPH_CALLS = 0
    _EXT_GRAPH_CALLS = 0
    _CRASH_CALLS = 0
    _CRASH_ROWS = 0
    # per-window, like every counter above: a run-lifetime max would stop moving
    # after the first big batch and read as a constant
    _EDGES_MAX = 0
    _EDGES_SUM = 0
    _EDGES_CALLS = 0
    return out


def safe_predict_uma(predictor, uma_batch, retries: int = 1):
    """
    Call ``predictor.predict(uma_batch)`` with retries, returning (out, crashed).

    OOM is re-raised so the caller's batch-size controller sees it;
    any OTHER RuntimeError is retried and then reported as a crash.

    WHAT THE RETRY IS AND IS NOT FOR, because it is easy to overrate. It helps
    exactly one class: a transient, NON-STICKY failure that `empty_cache` clears --
    most plausibly an allocation-adjacent error that `is_cuda_oom` did not classify
    as OOM. It does NOT help the two commoner classes. A deterministic input fault (a
    malformed batch, a shape mismatch) fails identically on the same input. A STICKY
    CUDA fault (device-side assert, illegal access) poisons the context so every
    later CUDA call fails too -- including the `synchronize`/`empty_cache` recovery
    below, which is why those are guarded: a secondary failure there would otherwise
    escape and bury the original error, which is the one worth reading.

    So the retry is cheap insurance on a narrow case, NOT a general robustness claim.
    The tripwire below is what handles the case where it does not work.

    THE TRIPWIRE. Returning NaN forever would be a silent stall: every batch dropped,
    the loop running, nothing progressing. Since NaN fails every threshold comparison
    in both directions, gates would never fire either -- the exact 13-hour
    zero-progress mode this codebase has already been bitten by. So after
    MAX_CONSECUTIVE_CRASHES the substitution stops and the error is raised to the
    caller's handler. Tolerate a blip; refuse to limp.

    The caller substitutes NaN, not zero, for a crashed batch -- see _crashed_energy.

    Parameters
    ----------
    predictor : fairchem predict unit
        Object whose ``predict`` method is called with ``uma_batch``.
    uma_batch : AtomicData
        Collated fairchem batch.
    retries : int, default 1
        Attempts after the first; at most ``retries + 1`` calls are made.

    Returns
    -------
    out : object or None
        The return value of ``predictor.predict`` on success (callers in this
        module read ``out['energy']``); None on a crash.
    crashed : bool
        False on success; True when every attempt raised a non-OOM RuntimeError,
        or the recovery after one raised.

    Raises
    ------
    RuntimeError
        Re-raised unchanged when :func:`mxtaltools.common.utils.is_cuda_oom`
        classifies it as OOM. Also raised, chained from the last error, when a crash
        brings the consecutive-crash count to ``MAX_CONSECUTIVE_CRASHES``: with the
        default of 3, the third consecutive crashed call raises instead of returning.

    Notes
    -----
    Where ``torch.cuda.is_available()``, as at the other synchronize calls in this
    module, ``torch.cuda.synchronize()`` is called before and after ``predict`` inside
    the try block, and each failed attempt prints the error, then calls
    ``torch.cuda.synchronize()`` and ``torch.cuda.empty_cache()``; if either raises
    RuntimeError the remaining attempts are skipped. A process without CUDA
    (``CUDA_VISIBLE_DEVICES=-1``) makes none of these calls, and a failed attempt
    goes straight to the next. A success resets ``_CONSECUTIVE_CRASHES`` to 0; a
    crash increments it and ``_CRASH_CALLS``. OOM and exceptions that are not
    RuntimeError propagate without touching any counter.
    """
    global _CRASH_CALLS, _CONSECUTIVE_CRASHES
    last_error = None
    # unguarded, a CPU-only process raised "No CUDA GPUs are available" here on every
    # call, which the handler below counted as a crash: NaN energies, then the tripwire
    cuda = torch.cuda.is_available()
    for attempt in range(retries + 1):
        try:
            cuda = torch.cuda.is_available()  # a CPU-only process (a preflight job) has no context to drain
            if cuda:
                torch.cuda.synchronize()  # flush prior kernels
            out = predictor.predict(uma_batch)  # this launches UMA kernels
            if cuda:
                torch.cuda.synchronize()  # force errors to surface *here*
            _CONSECUTIVE_CRASHES = 0            # a success clears the streak
            return out, False  # False = no failure

        except RuntimeError as e:
            if is_cuda_oom(e):
                raise
            last_error = e
            print(f"UMA error (attempt {attempt + 1} of {retries + 1})")
            print(str(e))
            if not cuda:
                continue
            try:
                # reset the cuda context fully. Guarded: on a sticky fault these
                # raise too, and that secondary error would mask the real one.
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except RuntimeError as recovery_error:
                print(f"UMA error: recovery also failed ({recovery_error}) -- "
                      f"the CUDA context is likely unusable")
                break

    _CRASH_CALLS += 1
    _CONSECUTIVE_CRASHES += 1
    if _CONSECUTIVE_CRASHES >= MAX_CONSECUTIVE_CRASHES:
        raise RuntimeError(
            f'UMA failed {_CONSECUTIVE_CRASHES} times in a row; refusing to keep '
            f'substituting NaN, which would stall the run rather than end it. The '
            f'last error follows.') from last_error
    return None, True  # signal failure


def _crashed_energy(batch):
    """
    Return float32 NaN [num_graphs] on ``batch.device`` and add ``batch.num_graphs``
    to ``_CRASH_ROWS``.

    NaN, deliberately, and never zero.

    The substituted value must be UNUSABLE BY CONSTRUCTION rather than merely wrong.
    Zero is finite and sits in the plausible range for these quantities, so it flows
    through the reward into the TB target, the log-Z EMA, the replay buffer and the
    per-condition minimum with nothing able to tell it apart from a real measurement.
    NaN is rejected by the `isfinite` filters those consumers already run, so a crash
    costs the affected rows instead of the run's energy scale.

    NaN is only safe because the PERSISTENT sinks screen it: ConditionLogZTracker's
    scatter-min propagates NaN into a tensor that can never recover, so
    `update_best_energy` drops non-finite rows at the door. Do not weaken that guard.
    """
    global _CRASH_ROWS
    _CRASH_ROWS += int(batch.num_graphs)
    return torch.full((batch.num_graphs,), float('nan'),
                      dtype=torch.float32, device=batch.device)


def batch_to_ase_ucell_list(
        batch,
        std_orientation,
        pbc,
        force_rebuild: bool = False,
):
    """
    Convert each crystal in ``batch`` to an ``ase.Atoms`` holding its full unit cell.

    Parameters
    ----------
    batch : crystal batch
        Reads ``unit_cell_pos``, ``unit_cell_batch``, ``z``, ``batch``, ``pos``,
        ``sym_mult``, ``cell_lengths``, ``cell_angles`` and ``num_graphs``, plus
        ``z_prime`` or ``aux_ind`` depending on the case below.
    std_orientation : bool
        Passed to ``pose_aunit`` when the unit cell is built here.
    pbc : bool
        Passed to ``Atoms.set_pbc`` for every structure.
    force_rebuild : bool, default False
        Build the unit cell even when ``batch.unit_cell_pos`` is already set.

    Returns
    -------
    list of ase.Atoms
        One per graph, in graph order. Positions are
        ``unit_cell_pos[unit_cell_batch == i]``; atomic numbers are graph i's
        asymmetric-unit ``z``, each of its ``z_prime[i]`` units tiled ``sym_mult[i]``
        times, unit by unit (the unit cell's layout); the cell is
        ``Cell.fromcellpar`` of ``cell_lengths`` and ``cell_angles``, the angles
        converted from radians to degrees. Values are detached and copied to
        CPU numpy arrays.

    Raises
    ------
    AssertionError
        If ``batch.pos`` contains NaN.

    Notes
    -----
    The asymmetric-unit atomic numbers are chosen by case:

    1. ``unit_cell_pos`` is None or ``force_rebuild``: the unit cell is built in
       place on ``batch`` (``pose_aunit`` then ``build_unit_cell``; when
       ``z_prime.amax() > 1``, on ``split_to_zp1_batch()`` and joined back with
       ``join_zp1_ucell_batch``), and all of ``batch.z`` is used.
    2. otherwise, if ``batch.aux_ind`` is not None: the atoms with ``aux_ind == 0``.
    3. otherwise all of ``batch.z``.

    If ``Cell.fromcellpar`` raises AssertionError, the cell is rebuilt from the same
    lengths with all three angles set to 90 degrees; positions are left unchanged.
    """
    data_list = []
    if batch.unit_cell_pos is None or force_rebuild:
        if batch.z_prime.amax() > 1:
            zp1_batch = batch.split_to_zp1_batch()
            zp1_batch.pose_aunit(std_orientation=std_orientation)
            zp1_batch.build_unit_cell()
            batch.join_zp1_ucell_batch(zp1_batch)
        else:
            batch.pose_aunit(std_orientation=std_orientation)
            batch.build_unit_cell()
        cpuz = batch.z.cpu().detach().numpy()
        cpubatch = batch.batch.cpu().detach().numpy()

    elif batch.aux_ind is not None:
        cpuz = batch.z[batch.aux_ind == 0].cpu().detach().numpy()
        cpubatch = batch.batch[batch.aux_ind == 0].cpu().detach().numpy()

    else:
        cpuz = batch.z.cpu().detach().numpy()
        cpubatch = batch.batch.cpu().detach().numpy()

    assert torch.sum(torch.isnan(batch.pos)) == 0

    cell_params = torch.cat([batch.cell_lengths, batch.cell_angles * 90 / (torch.pi / 2)], dim=1).cpu().detach().numpy()
    cpupos = batch.unit_cell_pos.cpu().detach().numpy()
    cpuubatch = batch.unit_cell_batch.cpu().detach().numpy()
    cpusymmult = batch.sym_mult.cpu().detach().numpy()
    cpuzp = batch.z_prime.reshape(-1).cpu().numpy()
    for ind in range(batch.num_graphs):
        pos = cpupos[cpuubatch == ind]
        # each unit tiled sym_mult times, unit by unit (the unit cell's layout; at Z'=1 the whole z tiled)
        z = np.tile(cpuz[cpubatch == ind].reshape(int(cpuzp[ind]), -1), (1, int(cpusymmult[ind]))).reshape(-1)
        atoms = Atoms(
            numbers=z,
            positions=pos,
        )
        try:
            atoms.set_cell(Cell.fromcellpar(cell_params[ind]))
        except AssertionError:  # cells have invalid shape according to ASE - we'll manually override
            fixed_cp = cell_params[ind].copy()
            fixed_cp[3:6] = 90
            atoms.set_cell(Cell.fromcellpar(fixed_cp))

        pbc_flag = pbc
        atoms.set_pbc(pbc_flag)
        data_list.append(atoms)

    return data_list


def _predictor_wants_external_graph(predictor) -> bool:
    """Whether :func:`compute_crystal_uma_on_mxt_batch` should call
    :func:`attach_external_graph` for this predictor.

    Returns ``bool(predictor.inference_settings.external_graph_gen)``, and False when
    ``predictor`` (including None) has no ``inference_settings`` attribute or the
    settings have no ``external_graph_gen``. :data:`USE_UMA_EXTERNAL_GRAPH` is not
    read.

    The predictor's OWN setting, not the module flag: a predictor built with
    external_graph_gen=False runs otf_graph and must not be handed edges it will
    ignore, and one built True asserts if they are missing. The predictor is the
    single source of truth so the two cannot disagree."""
    settings = getattr(predictor, 'inference_settings', None)
    return bool(getattr(settings, 'external_graph_gen', False))


def _predictor_cutoff(predictor) -> float:
    """The backbone's neighbour cutoff -- the radius its internal otf_graph would
    have used, so the external list is built to the model's own definition rather
    than a pinned constant that rots when the checkpoint changes."""
    return float(predictor.model.module.backbone.cutoff)


def attach_external_graph(uma_batch, cutoff: float, pbc: bool):
    """
    Fill edge_index / cell_offsets / nedges on a collated fairchem batch, replacing
    the model's internal otf_graph (see USE_UMA_EXTERNAL_GRAPH for why).

    Modifies ``uma_batch`` in place and returns None. Edges come from
    :func:`mxtaltools.mlip_interfaces.pbc_neighbours.batched_pbc_neighbour_list`
    called on ``uma_batch.pos.detach()``, ``uma_batch.batch`` and
    ``uma_batch.cell.detach()``, so the edge list carries no gradient. The builder's
    per-node edge cap (``MXT_EDGE_CAP_FACTOR`` in ``pbc_neighbours``, off when unset)
    is not disabled here; when that variable is set above 0, each source atom keeps
    at most ``edge_cap_k(cutoff)`` of these edges as well.

    CONVENTION MAPPING, pinned by tests/test_uma_external_graph.py against fairchem's
    own generate_graph. Our batched_pbc_neighbour_list emits (i, j, S) meaning
    displacement = pos[j] + S @ cell - pos[i]. fairchem's eSCNMD external branch
    computes edge_distance_vec = pos[edge_index[0]] - pos[edge_index[1]] + cell_offsets
    @ cell, i.e. edge_index = [source, target] with the offset belonging to the
    SOURCE image. So source = j, target = i, cell_offsets = S.

    Edges are sorted by graph (stable) because the model recovers each edge's cell
    via cell.repeat_interleave(nedges), which requires the per-graph blocks to be
    contiguous and in graph order.

    SELF-PAIR SEMANTICS DIFFER AT MEASURE ZERO, deliberately not papered over:
    fairchem drops any pair at EXACTLY distance 0 (including two distinct coincident
    atoms); ours drops only the true self-pair (i == j, S == 0). Two atoms at
    bitwise-identical positions is a degenerate configuration whose energy is junk
    either way.

    Parameters
    ----------
    uma_batch : AtomicData
        Collated batch. Reads ``pos`` [n_tot, 3], ``batch`` [n_tot], ``cell``
        [num_graphs, 3, 3] (one lattice vector per row) and ``natoms`` (for
        num_graphs). Assigns ``edge_index`` [2, num_edges] (row 0 source, row 1
        target, global atom indices), ``cell_offsets`` [num_edges, 3] float32 and
        ``nedges`` [num_graphs] long. When ``uma_batch.__slices__`` is not None, its
        ``edge_index`` and ``cell_offsets`` entries are replaced by the cumulative
        per-graph edge counts.
    cutoff : float
        Neighbour cutoff radius, in the length units of ``pos``.
    pbc : bool
        Forwarded to the builder; False builds zero-shift edges only (no periodic
        images).
    """
    from mxtaltools.mlip_interfaces.pbc_neighbours import batched_pbc_neighbour_list

    num_graphs = len(uma_batch.natoms)
    e_i, e_s, e_g = batched_pbc_neighbour_list(
        uma_batch.pos.detach(), uma_batch.batch, uma_batch.cell.detach(),
        cutoff, pbc=pbc)
    order = torch.argsort(e_g, stable=True)
    src, tgt = e_i[1][order], e_i[0][order]
    uma_batch.edge_index = torch.stack((src, tgt))
    # float32 to match what atomicdata_list_to_batch produces for this field
    uma_batch.cell_offsets = e_s[order].to(torch.float32)
    nedges = torch.bincount(e_g, minlength=num_graphs)
    uma_batch.nedges = nedges.to(torch.long)

    # keep the collation bookkeeping consistent: get_example/batch_to_atomicdata_list
    # slice edges through __slices__, and leaving the zero-edge slices in place would
    # hand every re-split graph an empty edge set with no error anywhere
    if getattr(uma_batch, '__slices__', None) is not None:
        edge_slices = [0] + torch.cumsum(nedges, 0).tolist()
        for key in ('edge_index', 'cell_offsets'):
            uma_batch.__slices__[key] = edge_slices


def compute_crystal_uma_on_mxt_batch(batch,
                                     std_orientation: bool = True,
                                     predictor: Optional = None,
                                     pbc: bool = True,
                                     max_cp: float = 2.0,
                                     force_rebuild: bool = False):
    """
    UMA energy of every crystal in ``batch``, one value per graph.

    Four phases, each timed into the counters :func:`drain_uma_phase_timing` reports:

    1. guard -- UMA sometimes fails on ultra-dense cells, so we'll manually prevent
       that. These are obviously terrible cells anyway. While any
       ``batch.packing_coeff`` exceeds ``max_cp``, 2 is added to all three
       ``cell_lengths`` of each offending graph (in place) and
       ``batch.box_analysis()`` recomputes ``T_fc``, ``T_cf``, ``cell_volume``,
       ``packing_coeff`` and ``density``. The loop has no iteration bound.
    2. build -- :func:`batch_to_fairchem_batch` when
       :data:`USE_VECTORISED_ATOMICDATA`, else :func:`batch_to_fairchem_atomicdata`
       collated by ``atomicdata_list_to_batch``; both use task ``'omc'``.
    3. ext_graph -- only when :func:`_predictor_wants_external_graph` is True:
       :func:`attach_external_graph` with the predictor backbone's ``cutoff`` and
       ``pbc``, followed by a CUDA synchronise when CUDA is available; the edge count
       is recorded.
    4. forward -- :func:`safe_predict_uma`.

    Parameters
    ----------
    batch : crystal batch
        Modified in place: the guard can change ``cell_lengths`` and the box
        quantities, and the unit cell is built on it when ``unit_cell_pos`` is None
        or ``force_rebuild`` (see :func:`batch_to_fairchem_batch`). An existing
        ``unit_cell_pos`` is not rebuilt after the guard enlarges a cell unless
        ``force_rebuild`` is True.
    std_orientation : bool, default True
        Passed to ``pose_aunit`` when the unit cell is built.
    predictor : fairchem predict unit
        Required despite the None default: ``predictor.predict`` is called without
        a None check.
    pbc : bool, default True
        Periodicity flag written for every graph, and passed to the external
        neighbour-list build.
    max_cp : float, default 2.0
        Packing-coefficient threshold for the guard.
    force_rebuild : bool, default False
        Build the unit cell even when ``batch.unit_cell_pos`` is already set.

    Returns
    -------
    torch.Tensor
        ``out['energy']`` as returned by the predictor, with no unit conversion
        here (``compute_lattice_uma`` treats it as eV). On a crash, float32 NaN
        [num_graphs] on ``batch.device``.

    Raises
    ------
    RuntimeError
        From :func:`safe_predict_uma` (OOM, or the consecutive-crash bound) or,
        when :data:`USE_VECTORISED_ATOMICDATA`, from :func:`batch_to_fairchem_batch`
        (unit-cell atom-count mismatch).
    ValueError
        From ``batch.box_analysis()`` inside the guard when ``mol_volume`` or
        ``mass`` is None.
    """
    global _PHASE_CALLS
    _t = time.perf_counter()
    while sum(batch.packing_coeff > max_cp) > 0:
        bad_inds = torch.argwhere(batch.packing_coeff > max_cp)
        if len(bad_inds) > 0:
            batch.cell_lengths[bad_inds] += 2
            batch.box_analysis()
    _PHASE_SECONDS['guard'] += time.perf_counter() - _t

    _t = time.perf_counter()
    if USE_VECTORISED_ATOMICDATA:
        uma_batch = batch_to_fairchem_batch(batch, std_orientation, pbc, force_rebuild)
    else:
        uma_batch = atomicdata_list_to_batch(
            batch_to_fairchem_atomicdata(batch, std_orientation, pbc, force_rebuild))
    _PHASE_SECONDS['build'] += time.perf_counter() - _t

    # merge_mole (init_uma_crystal_predictor): the experts merge on the first PERIODIC call's first crystal; a batch
    # they do not route (merged_routes), and any call before that merge, goes to an unmerged copy of the model
    if bool(getattr(getattr(predictor, 'inference_settings', None), 'merge_mole', False)):
        if getattr(predictor, '_mxt_merged_key', None) is None and pbc:
            merge_uma_on(predictor, atomicdata_list_to_batch([uma_batch.get_example(0)]))
        if getattr(predictor, '_mxt_merged_key', None) is None or not merged_routes(predictor, uma_batch):
            predictor = _unmerged_for(predictor)

    if _predictor_wants_external_graph(predictor):
        global _EXT_GRAPH_CALLS
        _t = time.perf_counter()
        attach_external_graph(uma_batch, _predictor_cutoff(predictor), pbc)
        if torch.cuda.is_available():
            torch.cuda.synchronize()   # or the build's cost lands on the forward
        _PHASE_SECONDS['ext_graph'] += time.perf_counter() - _t
        _EXT_GRAPH_CALLS += 1
        _ei = getattr(uma_batch, 'edge_index', None)
        if _ei is not None:
            global _EDGES_MAX, _EDGES_SUM, _EDGES_CALLS
            _n = int(_ei.shape[1])
            _EDGES_MAX = max(_EDGES_MAX, _n)
            _EDGES_SUM += _n
            _EDGES_CALLS += 1

    _t = time.perf_counter()
    out, crashed = safe_predict_uma(predictor, uma_batch)
    _PHASE_SECONDS['forward'] += time.perf_counter() - _t
    _PHASE_CALLS += 1
    if crashed:
        energy = _crashed_energy(batch)
    else:
        energy = out['energy']

    return energy
    # grad test
    # batch.pos.requires_grad_(True)
    # batch.T_fc.requires_grad_(True)
    # alpha = torch.nn.Parameter(torch.tensor(1.01, device='cuda'))
    # batch.pos = batch.pos * alpha
    # data_list = batch_to_fairchem_atomicdata(batch, std_orientation, pbc, force_rebuild)
    # uma_batch = atomicdata_list_to_batch(data_list)
    # #uma_batch.pos.requires_grad_(True)
    # out = predictor.predict(uma_batch)
    # energy = out['energy']
    # energy.mean().backward(retain_graph=True)
    # print(batch.pos.grad)
    # print(uma_batch.pos.grad)
    # print(batch.T_fc.grad)
    # print(alpha.grad)


def _resolve_aunit_z(batch, std_orientation, force_rebuild):
    """
    The aunit atomic numbers and their graph index, with the unit cell built if
    it is not already there.

    THE THREE CASES, kept exactly as they were -- this is the part that must not
    drift, because each corresponds to a different KIND of batch:

      1. no unit cell yet (or force_rebuild): build it. Z'>1 has to detour through
         split_to_zp1_batch/join_zp1_ucell_batch, because pose_aunit and
         build_unit_cell are Z'=1 operations.
      2. a SUPERCELL/cluster batch, marked by aux_ind: only aux_ind == 0 is the
         canonical asymmetric unit; everything else is image atoms that
         unit_cell_pos already accounts for, so taking all of batch.z would
         double-count them.
      3. a plain unit-cell batch: batch.z as-is.

    MUTATES `batch` in case 1 (it builds unit_cell_pos on it), exactly as before.
    """
    if batch.unit_cell_pos is None or force_rebuild:
        if batch.z_prime.amax() > 1:
            zp1_batch = batch.split_to_zp1_batch()
            zp1_batch.pose_aunit(std_orientation=std_orientation)
            zp1_batch.build_unit_cell()
            batch.join_zp1_ucell_batch(zp1_batch)
        else:
            batch.pose_aunit(std_orientation=std_orientation)
            batch.build_unit_cell()
        return batch.z, batch.batch

    if getattr(batch, 'aux_ind', None) is not None:
        keep = batch.aux_ind == 0
        return batch.z[keep], batch.batch[keep]

    return batch.z, batch.batch


def batch_to_fairchem_batch(batch, std_orientation, pbc=True, force_rebuild=False,
                            task_name='omc'):
    """
    Build the COLLATED fairchem AtomicData batch directly, with no per-graph Python.

    WHY. The list path below builds one AtomicData per crystal and collates them one
    at a time. At 1000 crystals that is ~52k scalar extractions -- ~29k of them true
    CUDA syncs -- and ~720 ms of host time before a single UMA kernel launches, and
    it runs TWICE per lattice energy (crystal leg + gas leg). The GPU idles through
    all of it, which is what a 45%-utilization/214 W signature looks like. Measured
    720 ms -> ~3 ms at B=1000.

    This is a CONSTRUCTION change only: same tensors, same dtypes, same order, so the
    model sees bit-identical input and every energy is unchanged. That claim is
    enforced, not asserted -- see verify_fairchem_batch_equivalence and
    tests/test_uma_atomicdata_vectorisation.py, which check it against the list path
    over Z'=1 and Z'>1, supercell and unit-cell batches, and ragged sym_mult.

    Parameters
    ----------
    batch : crystal batch
        Reads ``unit_cell_pos``, ``T_fc``, ``sym_mult``, ``num_graphs``, ``device``
        and the atomic numbers chosen by ``_resolve_aunit_z``, which builds the unit
        cell in place on ``batch`` when ``unit_cell_pos`` is None or
        ``force_rebuild``. ``unit_cell_batch`` is not read: the per-atom graph index
        is rebuilt from per-graph counts, so ``unit_cell_pos`` rows are taken to be
        contiguous per graph and in graph order.
    std_orientation : bool
        Passed to ``pose_aunit`` when the unit cell is built here.
    pbc : bool, default True
        Value of every entry of the ``pbc`` field.
    force_rebuild : bool, default False
        Build the unit cell even when ``batch.unit_cell_pos`` is already set.
    task_name : str, default 'omc'
        Stored in ``dataset`` for every graph.

    Returns
    -------
    AtomicData
        ``pos`` = ``batch.unit_cell_pos`` [n_tot, 3]; ``atomic_numbers`` [n_tot],
        each graph's aunit ``z`` in the unit cell's layout, each unit tiled
        ``sym_mult`` times, unit by unit
        (``crystal_building.utils.unit_cell_gather_index``; at Z'=1 the aunit tiled
        ``sym_mult`` times); ``cell`` =
        ``batch.T_fc.transpose(1, 2)`` [num_graphs, 3, 3]; ``pbc`` [num_graphs, 3]
        bool; ``natoms`` [num_graphs] and ``batch`` [n_tot] long; empty
        ``edge_index`` [2, 0] and ``cell_offsets`` [0, 3]; zero ``nedges``,
        ``charge``, ``spin`` [num_graphs] and ``fixed``, ``tags`` [n_tot];
        ``sid`` = num_graphs empty strings; collation bookkeeping from
        ``_assign_collation_bookkeeping``.

    Raises
    ------
    RuntimeError
        If ``unit_cell_pos`` has a different row count from the sum over graphs of
        aunit atoms times ``sym_mult``.
    """
    device = batch.device
    z, batch_ind = _resolve_aunit_z(batch, std_orientation, force_rebuild)
    num_graphs = batch.num_graphs

    gather, out_n = unit_cell_gather_index(batch_ind, batch.z_prime, batch.sym_mult, num_graphs)
    # long: molecule files may store z as float (the acridine conformers do), and fairchem 2.16's AtomicData asserts
    # integer atomic numbers
    atomic_numbers = z[gather].long()
    pos = batch.unit_cell_pos
    n_tot = pos.shape[0]

    if int(out_n.sum()) != n_tot:
        # unit_cell_pos and sum(n_i * sym_mult_i) must agree, or positions and
        # elements are misaligned. Loud here beats a plausible wrong energy.
        raise RuntimeError(
            f'unit cell size mismatch: unit_cell_pos has {n_tot} atoms but aunit '
            f'counts x sym_mult give {int(out_n.sum())}. Batch is inconsistent.')

    out = AtomicData(
        pos=pos,
        atomic_numbers=atomic_numbers,
        # per-graph cell was T_fc[i].T[None]; stacked that is a plain transpose
        cell=batch.T_fc.transpose(1, 2),
        pbc=torch.full((num_graphs, 3), bool(pbc), dtype=torch.bool, device=device),
        natoms=out_n.to(torch.long),
        batch=torch.repeat_interleave(
            torch.arange(num_graphs, device=device), out_n),
        edge_index=torch.empty((2, 0), dtype=torch.long, device=device),
        cell_offsets=torch.empty((0, 3), dtype=torch.float32, device=device),
        nedges=torch.zeros(num_graphs, dtype=torch.long, device=device),
        charge=torch.zeros(num_graphs, dtype=torch.long, device=device),
        spin=torch.zeros(num_graphs, dtype=torch.long, device=device),
        fixed=torch.zeros(n_tot, dtype=torch.long, device=device),
        tags=torch.zeros(n_tot, dtype=torch.long, device=device),
        energy=None,
        forces=None,
        stress=None,
        # AtomicData.validate asserts len(sid) == num_graphs. The list path passes
        # sid=None per single-graph object, which AtomicData normalises to [''], so
        # the collated form is num_graphs empty strings -- match that exactly rather
        # than passing None, which only validates when num_graphs == 1.
        sid=[''] * num_graphs,
        dataset=[task_name] * num_graphs,
    )
    _assign_collation_bookkeeping(out, num_graphs, out_n)
    return out


def _assign_collation_bookkeeping(data, num_graphs, out_n):
    """
    Populate `__slices__`/`__cumsum__`/`__cat_dims__`/`__natoms_list__`, which
    `atomicdata_list_to_batch` sets and a directly-constructed AtomicData leaves None.

    NOT needed by the model: only `get_example` and `batch_to_atomicdata_list` read
    them, and nothing in fairchem's predict path or forward calls either (checked
    against fairchem-core in this venv). Populated anyway so the object is
    indistinguishable from a collated one -- leaving four attributes as None because
    "nothing reads them today" is exactly the kind of assumption that breaks on an
    upstream version bump, and the cost is ONE host sync per batch against the ~29k
    the list path was doing.
    """
    counts = out_n.tolist()                      # the one sync
    node_slices = [0]
    for c in counts:
        node_slices.append(node_slices[-1] + c)
    graph_slices = list(range(num_graphs + 1))
    zeros = [0] * (num_graphs + 1)

    # per-NODE fields concatenate along dim 0; per-GRAPH fields are one row each;
    # edges are empty here, so their slices are all zero
    node_fields = ('pos', 'atomic_numbers', 'fixed', 'tags', 'batch')
    graph_fields = ('natoms', 'nedges', 'charge', 'spin', 'sid', 'dataset', 'pbc', 'cell')
    edge_fields = ('edge_index', 'cell_offsets')

    slices, cumsum, cat_dims = {}, {}, {}
    for key in node_fields:
        slices[key], cumsum[key], cat_dims[key] = node_slices, zeros, 0
    for key in graph_fields:
        slices[key], cumsum[key], cat_dims[key] = graph_slices, zeros, 0
    for key in edge_fields:
        slices[key], cumsum[key] = [0] * (num_graphs + 1), zeros
        cat_dims[key] = -1 if key == 'edge_index' else 0
    # edge_index is offset by node counts when re-split, matching the collated form
    cumsum['edge_index'] = node_slices

    data.assign_batch_stats(slices, cumsum, cat_dims, counts)


#: Fields that must match between the list path and the vectorised one. `sid` is
#: excluded deliberately: the list path passes sid=None per graph and collation
#: turns that into its own placeholder, which is not read by the model.
_ATOMICDATA_COMPARE_FIELDS = ('pos', 'atomic_numbers', 'cell', 'pbc', 'natoms',
                              'batch', 'edge_index', 'cell_offsets', 'nedges',
                              'charge', 'spin', 'fixed', 'tags')


def verify_fairchem_batch_equivalence(batch, std_orientation, pbc=True,
                                      force_rebuild=False, task_name='omc'):
    """
    Build BOTH ways and assert the model-visible tensors are identical.

    Exact equality, not allclose: this is a reindexing, so any difference is a bug
    rather than a rounding difference. Note it must run on a batch whose unit cell
    is ALREADY built, because case 1 mutates `batch` -- calling it on a fresh batch
    would have the first path build the cell and the second see a different case.

    The list path (:func:`batch_to_fairchem_atomicdata` collated by
    ``atomicdata_list_to_batch``) runs first, then :func:`batch_to_fairchem_batch`;
    all arguments are passed to both. Only the fields in
    ``_ATOMICDATA_COMPARE_FIELDS`` are compared, so ``sid`` and ``dataset`` are not.

    Returns
    -------
    AtomicData
        The batch built by :func:`batch_to_fairchem_batch`.

    Raises
    ------
    AssertionError
        Raised explicitly (not by ``assert``) when, for a compared field, exactly one
        path gives None, or shapes, dtypes or any element differ.
    """
    ref = atomicdata_list_to_batch(
        batch_to_fairchem_atomicdata(batch, std_orientation, pbc, force_rebuild, task_name))
    new = batch_to_fairchem_batch(batch, std_orientation, pbc, force_rebuild, task_name)
    for field in _ATOMICDATA_COMPARE_FIELDS:
        a, b = getattr(ref, field), getattr(new, field)
        if a is None or b is None:
            if a is not b:
                raise AssertionError(f'{field}: one path produced None ({a} vs {b})')
            continue
        if a.shape != b.shape:
            raise AssertionError(f'{field}: shape {tuple(a.shape)} vs {tuple(b.shape)}')
        if a.dtype != b.dtype:
            raise AssertionError(f'{field}: dtype {a.dtype} vs {b.dtype}')
        if not torch.equal(a, b):
            bad = int((a != b).sum())
            raise AssertionError(f'{field}: {bad}/{a.numel()} elements differ')
    return new


def batch_to_fairchem_atomicdata(batch, std_orientation, pbc=True, force_rebuild=False, task_name='omc'):
    """
    LIST PATH -- one AtomicData per crystal. Retained as the reference the
    vectorised builder is checked against (and as the fallback), not because
    anything should call it in a hot loop.

    Atomic numbers follow the same three cases as ``_resolve_aunit_z``, including
    building the unit cell in place on ``batch`` when ``unit_cell_pos`` is None or
    ``force_rebuild``. Arguments are as for :func:`batch_to_fairchem_batch`.

    Returns
    -------
    list of AtomicData
        One per graph i, in graph order: ``pos`` =
        ``unit_cell_pos[unit_cell_batch == i]``; ``atomic_numbers`` = graph i's
        aunit ``z``, each of its ``z_prime[i]`` units tiled ``sym_mult[i]`` times,
        unit by unit (``unit_cell_z``); ``cell`` = ``T_fc[i].T`` [1, 3, 3];
        ``pbc`` [1, 3] bool; ``natoms`` [1]; empty ``edge_index`` [2, 0] and
        ``cell_offsets`` [0, 3]; zero ``nedges``, ``charge``, ``spin`` [1] and
        ``fixed``, ``tags`` per atom; ``sid=None``; ``dataset=task_name``.
    """
    device = batch.device
    data_list = []
    if batch.unit_cell_pos is None or force_rebuild:
        if batch.z_prime.amax() > 1:
            zp1_batch = batch.split_to_zp1_batch()
            zp1_batch.pose_aunit(std_orientation=std_orientation)
            zp1_batch.build_unit_cell()
            batch.join_zp1_ucell_batch(zp1_batch)
        else:
            batch.pose_aunit(std_orientation=std_orientation)
            batch.build_unit_cell()
        z = batch.z
        batch_ind = batch.batch

    elif hasattr(batch, 'aux_ind'):
        if batch.aux_ind is not None:
            z = batch.z[batch.aux_ind == 0]
            batch_ind = batch.batch[batch.aux_ind == 0]
        else:
            z = batch.z
            batch_ind = batch.batch
    else:
        z = batch.z
        batch_ind = batch.batch

    ucell_pos = batch.unit_cell_pos
    ucell_batch = batch.unit_cell_batch
    sym_mult = batch.sym_mult
    for ind in range(batch.num_graphs):
        pos = ucell_pos[ucell_batch == ind]
        sample_z = unit_cell_z(z[batch_ind == ind], batch.z_prime[ind], sym_mult[ind]).long()  # as the collated path
        atomic_data = AtomicData(
            pos=pos,
            atomic_numbers=sample_z,
            cell=batch.T_fc[ind].T[None, ...],
            pbc=torch.tensor([[pbc, pbc, pbc]], dtype=bool, device=device),
            natoms=torch.tensor([len(pos)], dtype=torch.long, device=device),
            edge_index=torch.empty((2, 0), dtype=torch.long, device=device),
            cell_offsets=torch.empty((0, 3), dtype=torch.float32, device=device),
            nedges=torch.zeros(1, dtype=torch.long, device=device),
            charge=torch.zeros(1, dtype=torch.long, device=device),
            spin=torch.zeros(1, dtype=torch.long, device=device),
            fixed=torch.zeros(len(pos), dtype=torch.long, device=device),
            tags=torch.zeros(len(pos), dtype=torch.long, device=device),
            energy=None,
            forces=None,
            stress=None,
            sid=None,
            dataset=task_name
        )
        data_list.append(atomic_data)

    return data_list


def compute_molecule_uma_on_mxt_batch(batch,
                                      predictor: Optional = None):
    """
    UMA energy of each molecule in ``batch`` as an isolated, non-periodic structure.

    For each graph i, builds ``ase.Atoms`` from ``batch.pos[batch.batch == i]`` and
    ``batch.z[batch.batch == i]`` (detached, copied to CPU) with pbc False, converts
    it with ``AtomicData.from_ase(atoms, task_name='omol')``, collates the list with
    ``atomicdata_list_to_batch`` and evaluates it with :func:`safe_predict_uma`.
    Every atom of each graph is used. ``batch`` is not modified. This function does
    not update ``_PHASE_CALLS`` or the guard/build/forward/ext_graph seconds (the
    :func:`install_uma_graph_timer` wrapper, when installed, still times any
    ``generate_graph`` call made inside the forward); a crash updates the crash
    counters.

    Parameters
    ----------
    batch : molecule batch
        Reads ``pos``, ``z``, ``batch`` and ``num_graphs``, and ``device`` on a crash.
    predictor : fairchem predict unit
        Required despite the None default: ``predictor.predict`` is called without
        a None check.

    Returns
    -------
    torch.Tensor
        ``out['energy']`` as returned by the predictor, with no unit conversion
        here; on a crash, float32 NaN [num_graphs] on ``batch.device``.

    Raises
    ------
    RuntimeError
        From :func:`safe_predict_uma` (OOM, or the consecutive-crash bound).
    """
    data_list = []

    for ind in range(batch.num_graphs):  # todo a Z'>1 fix for this
        pos = batch.pos[batch.batch == ind]
        z = batch.z[batch.batch == ind]
        atoms = Atoms(
            numbers=z.cpu().detach().numpy(),
            positions=pos.cpu().detach().numpy(),
        )
        pbc_flag = False
        atoms.set_pbc(pbc_flag)
        crystal = AtomicData.from_ase(atoms, task_name='omol')
        data_list.append(crystal)

    uma_batch = atomicdata_list_to_batch(data_list)

    out, crashed = safe_predict_uma(predictor, uma_batch)
    if crashed:
        energy = _crashed_energy(batch)
    else:
        energy = out['energy']

    return energy


def crystal_inference_settings(activation_checkpointing: bool = True,
                               compile: bool = False,
                               edge_chunk_size: Optional[int] = None,
                               external_graph_gen: Optional[bool] = None,
                               tf32: bool = True,
                               merge_mole: bool = False):
    """
    Build a new fairchem InferenceSettings for crystal energy prediction.

    Our own InferenceSettings, rather than the 'default' preset mutated in place.
    Every call returns a fresh ``InferenceSettings(merge_mole=False,
    internal_graph_gen_version=2, ...)`` carrying the five arguments below.

    WHY NOT MUTATE THE PRESET. fairchem's NAME_TO_INFERENCE_SETTING holds module-level
    SINGLETON instances, and guess_inference_settings returns the object, not a copy.
    Setting .tf32 on it therefore reconfigured 'default' for the whole process --
    including any other predictor built later. Constructing our own removes that
    action at a distance. Apart from external_graph_gen, whose default is
    USE_UMA_EXTERNAL_GRAPH (True unless MXT_UMA_EXTERNAL_GRAPH=0), the defaults
    below reproduce the previous behaviour.

    ACTIVATION CHECKPOINTING DEFAULTS TO TRUE, and the reason is subtler than it
    looks. fairchem's _run_inference does

        inference_context = torch.no_grad() if self.direct_forces else nullcontext()

    -- INVERTED from the obvious reading: with direct_forces=False (what this
    predictor sets, because forces would otherwise come from differentiating the
    energy) fairchem deliberately leaves grad ENABLED. regress_forces/regress_stress
    False do gate the autograd.grad calls, so no backward is taken, but whether a
    GRAPH IS BUILT depends on the ambient context:

      * training reward -- safe. get_loss_reward wraps the call in torch.no_grad()
        whenever reward_grads == 0, and nullcontext cannot undo that. Checkpointing
        is effectively inert, so turning it off is close to free.
      * reward_grads != 0 -- the call runs under enable_grad by design. Checkpointing
        is load-bearing.
      * the init-time prior re-analysis (train.py's "Re-analyzing prior energies",
        ~176k rows) -- calls batched_analyze_crystal_batch directly with NO outer
        no_grad. keep_grads=False only detaches the OUTPUT; it does not stop the
        graph being built. Checkpointing is load-bearing here too, and this is the
        pass whose chunk size collapsed to 144 on the uma arm.

    So this is a memory/speed trade in a regime that has been OOMing, not a free win.
    Pass activation_checkpointing=False only for a run with reward_grads == 0, and
    watch peak memory -- the MLIP shares the allocator with the rollout's activations.

    COMPILE is off by default but is a real option on the cluster -- see
    init_uma_crystal_predictor's docstring for when it pays and what to set
    edge_chunk_size to.

    merge_mole, off by default: fairchem merges the mixture of experts on the first
    prediction's single system and then asserts one system per call. A batch of
    crystals of ONE composition, charge, spin and task has one set of expert mixing
    coefficients, so the merged model is exact for all of it; ``merge_mole=True``
    on :func:`init_uma_crystal_predictor` merges on the first periodic crystal and
    replaces fairchem's one-system guard with :func:`merged_routes`; a batch that does
    not route the same runs unmerged. See init_uma_crystal_predictor.

    Parameters
    ----------
    activation_checkpointing : bool, default True
        Passed through.
    compile : bool, default False
        Passed through.
    edge_chunk_size : int or None, default None
        Passed through.
    external_graph_gen : bool or None, default None
        None resolves to :data:`USE_UMA_EXTERNAL_GRAPH` when this function is called.
        True means the caller supplies the neighbour list
        (:func:`attach_external_graph`); False means the model builds it internally.
    merge_mole : bool, default False
        Passed through (see above and :func:`init_uma_crystal_predictor`).
    tf32 : bool, default True
        TF32 matmuls. They make the energy noisy at the level a relaxation resolves: eSEN-S
        (OMC25) on 8 MIPCAS crystals, 2026-10-30, one batch evaluated four times spread by
        0.019 kT (kT = 2.494 kJ/mol) with TF32 and 7e-5 kT without, and a central-difference
        Hessian of the gradient (step 1e-3) by 88 and 0.56 E/kT per unit squared; a 16-row
        energy and gradient took 0.64 s and 0.54 s. Float64 (``base_precision_dtype``) added
        nothing and took 3.7 s. The crystal search passes False.

    Returns
    -------
    InferenceSettings
        A new instance on every call.
    """
    if external_graph_gen is None:
        # resolved at CALL time, not def time, so a test or harness that flips the
        # module flag before building a predictor gets what it asked for
        external_graph_gen = USE_UMA_EXTERNAL_GRAPH
    return InferenceSettings(
        tf32=tf32,                      # True: what the old code set, minus the global mutation
        activation_checkpointing=activation_checkpointing,
        merge_mole=merge_mole,          # only with init_uma_crystal_predictor's routing check
        compile=compile,
        # True = we build the neighbour list and hand it in; the model skips its
        # internal otf_graph entirely. See USE_UMA_EXTERNAL_GRAPH for the measured
        # case and the two places the internal path is silently wrong on our data.
        external_graph_gen=external_graph_gen,
        internal_graph_gen_version=2,
        edge_chunk_size=edge_chunk_size,
    )


def init_uma_crystal_predictor(model_path, device, inference_settings=None,
                               compile: bool = False,
                               edge_chunk_size: Optional[int] = None,
                               activation_checkpointing: bool = True,
                               tf32: bool = True,
                               merge_mole: bool = False):
    """
    Load a UMA predict unit configured for energy-only crystal inference.

    Parameters
    ----------
    model_path : str or path-like
        Checkpoint passed to fairchem's ``pretrained_mlip.load_predict_unit``.
    device : str or torch.device
        Passed to ``load_predict_unit``.
    inference_settings : InferenceSettings or None, default None
        Used as given when not None, in which case ``compile``, ``edge_chunk_size``,
        ``activation_checkpointing`` and ``tf32`` are ignored. When None, built by
        :func:`crystal_inference_settings` from those four arguments, so
        ``external_graph_gen`` takes that function's default,
        :data:`USE_UMA_EXTERNAL_GRAPH`.
    compile : bool, default False
        Forwarded to :func:`crystal_inference_settings`; see Notes.
    edge_chunk_size : int or None, default None
        Forwarded to :func:`crystal_inference_settings`; see Notes.
    activation_checkpointing : bool, default True
        Forwarded to :func:`crystal_inference_settings`, which describes when it
        matters.
    tf32 : bool, default True
        Forwarded to :func:`crystal_inference_settings`, which gives its measured noise.
    merge_mole : bool, default False
        Merge UMA's mixture of experts once, for runs whose every crystal has ONE composition, charge, spin and task
        (a single molecule at one Z). Unmerged, each expert layer builds the mixed weight for every crystal of a
        call and loops over the crystals; merged, it is one plain linear layer. The merge happens on the first call
        of :func:`compute_crystal_uma_on_mxt_batch`, on a CPU copy of that call's first crystal
        (:func:`merge_uma_on`), which waits for the first periodic call. A batch the merged experts do not route
        exactly as that crystal (:func:`merged_routes`: element fractions, or counts for a version-1.0 model, charge,
        spin, task), and any call before the merge, such as an isolated-molecule gas leg, runs on an unmerged copy
        of the model built on first need, so every batch gets the unmerged energy. A model without experts (eSEN)
        raises.
        Measured 2026-11-28 on acridine (UMA-s 1.1, 16 crystals, local GPU): 0.29 s merged against 0.22 s per
        crystal unmerged, as fast as eSEN-S (0.31 s); merged against unmerged energies, 24 crystals: max 0.040,
        median 0.008 kJ/mol per molecule, the unmerged model against itself 0.022 (TF32).

    Returns
    -------
    predict unit
        Loaded with backbone overrides ``direct_forces=False``,
        ``regress_forces=False`` and ``regress_stress=False``. The ``omc_forces`` and
        ``omc_stress`` entries are popped from ``predictor.tasks``, and
        ``predictor.dataset_to_tasks['omc'].pop(1)`` is applied twice, removing the
        entries originally at positions 1 and 2 without checking their names.
        :func:`compute_crystal_uma_on_mxt_batch` attaches an external neighbour list
        when its ``inference_settings.external_graph_gen`` attribute is truthy (see
        :func:`_predictor_wants_external_graph`).

    Notes
    -----
    COMPILING THE MLIP -- when it pays, and what has to be true first.

    The obvious objection is that torch.compile specialises on shapes and a crystal
    batch is ragged. But look at what actually varies HERE, on a production arm:

      * ATOM COUNT IS FIXED. Each prod0810 arm is a single molecule at fixed Z' and a
        single space group, so atoms-per-crystal is constant and atoms-per-batch is
        batch_size x const. The batch size only changes at a growth/OOM event, which
        the controller deliberately makes rare (~log_f(max/base) distinct sizes).
      * EDGE COUNT VARIES, every step, with the cell geometry. This is the only truly
        dynamic dimension -- and `edge_chunk_size` exists precisely to pad it into
        buckets so the compiled graph sees a fixed shape.

    So the shape argument against compiling is much weaker than for a general-purpose
    MLIP workload, and this is worth measuring rather than assuming. Set
    edge_chunk_size to comfortably above the observed max edges per batch (log it
    first); too small silently forces recompiles, too large wastes compute on padding.

    THE ABOVE HOLDS ONLY FOR AN UNCONDITIONAL / SINGLE-MOLECULE ARM. On a
    MOLECULE-CONDITIONED run the premise fails at its root: atoms-per-crystal is a
    property of the sampled molecule, so atoms-per-batch changes every step and the
    ATOM dimension becomes dynamic too. edge_chunk_size pads edges, not atoms, so it
    cannot rescue that case. Expect either continuous recompilation or -- once
    dynamo's cache_size_limit is hit -- a SILENT fall back to eager, for the policy
    as well as the MLIP, since they share that budget. Treat compile as an
    unconditional-arm option until someone measures a conditional one; a padded/
    bucketed atom dimension would be the thing to try, and that is a design change,
    not a flag.

    WHAT TO WATCH, because both failure modes are quiet:
      * The GFN already compiles its policy trunk. Two compiled domains share
        dynamo's cache_size_limit, and exceeding it falls back to EAGER SILENTLY --
        for the policy as well as the MLIP. Check for `torch._dynamo` recompile
        warnings before believing a null result.
      * First call pays the compile (tens of seconds); with `traj_checkpoint` on, the
        rollout is already slower, so a compile stall inside the first energy call can
        look like a hang.
      * Compilation changes kernel fusion and therefore float summation ORDER, so
        energies can move at ULP level. Run tests/test_uma_gpu_real_batches.py with
        and without to bound it.

    Off by default so this is an opt-in cluster experiment, exactly like
    compile_policy -- not a silent change to every run.
    """
    if inference_settings is None:
        inference_settings = crystal_inference_settings(
            activation_checkpointing=activation_checkpointing,
            compile=compile,
            edge_chunk_size=edge_chunk_size,
            tf32=tf32,
            merge_mole=merge_mole)
    predictor = _build_uma_crystal_predictor(model_path, device, inference_settings)
    if bool(getattr(predictor.inference_settings, 'merge_mole', False)):
        backbone = predictor.model.module.backbone
        if int(getattr(backbone, 'num_experts', 0) or 0) == 0:
            raise ValueError(f'merge_mole: {model_path} has no mixture of experts to merge '
                             f'({type(backbone).__name__})')
    predictor._mxt_merged_key = None   # set by merge_uma_on
    predictor._mxt_unmerged = None     # the same model unmerged, for the batches the merged one does not route
    predictor._mxt_build = (model_path, device)
    predictor._mxt_unmerged_calls = 0
    return predictor


def _composition_key(uma_batch):
    """([G, 128] element counts per system, [G] charge, [G] spin, [G] task names) of a fairchem batch"""
    z = uma_batch.atomic_numbers.long()
    g = uma_batch.batch.long()
    n_sys = int(uma_batch.natoms.numel())
    counts = torch.zeros(n_sys, 128, dtype=torch.long, device=z.device)
    counts.index_put_((g, z), torch.ones_like(z), accumulate=True)
    return (counts, uma_batch.charge.reshape(-1).long(), uma_batch.spin.reshape(-1).long(),
            list(uma_batch.dataset))


def _router_counts_exact(predictor):
    """Whether UMA's expert router reads exact element counts rather than fractions: fairchem's composition embedding
    is a mean over atoms (escn_moe.set_MOLE_coefficients) that also counts its zero initial value for model version
    1.0 (index_reduce_ include_self), so there a molecule and a cell of four of it route differently"""
    version = getattr(predictor.model.module.backbone, 'model_version', None)
    return version is None or abs(float(version) - 1.0) < 1e-6


def merge_uma_on(predictor, uma_batch_one):
    """Merge ``predictor``'s mixture of experts on a ONE-system fairchem batch and lift fairchem's one-system guard;
    :func:`merged_routes` decides which later batches the merged model serves. fairchem merges inside its lazy init,
    before it moves the model to its device, so the merge reads a CPU copy of the system."""
    assert int(uma_batch_one.natoms.numel()) == 1, 'merge on one system'
    counts, charge, spin, dataset = _composition_key(uma_batch_one)
    exact = _router_counts_exact(predictor)
    if not hasattr(type(predictor), '_lazy_init'):
        import fairchem.core
        raise RuntimeError(f'merge_mole needs fairchem 2.16 or later (its predict unit\'s _lazy_init merges the experts '
                           f'before moving the model); this is fairchem {getattr(fairchem.core, "__version__", "?")}')
    predictor._lazy_init(uma_batch_one.cpu())
    lifted = 0
    for m in predictor.model.modules():
        if getattr(m, '_merged_composition', None) is not None:
            m._merged_composition = None
            lifted += 1
    if lifted == 0:
        raise RuntimeError("merge_mole: no merged module carries fairchem's composition guard; the fairchem internals "
                           "this relies on (lazy init, _merged_composition) have changed")
    predictor._mxt_merged_key = (counts[0].cpu(), int(charge[0]), int(spin[0]), dataset[0], exact)


def merged_routes(predictor, uma_batch):
    """True when every system of ``uma_batch`` routes through UMA's experts exactly as the crystal the predictor was
    merged on (merge_uma_on): the same element fractions (exact counts for a version-1.0 model, see
    _router_counts_exact), charge, spin and task. fairchem's own merged-model check compares fractions, charge, spin
    and task the same way."""
    counts0, charge0, spin0, task0, exact = predictor._mxt_merged_key
    counts, charge, spin, dataset = _composition_key(uma_batch)
    c0 = counts0.to(counts.device)[None]
    if exact:
        same = (counts == c0).all(1)
    else:   # proportional: counts_i / n_i == counts0 / n0, in integers
        same = (counts * c0.sum() == c0 * counts.sum(1, keepdim=True)).all(1)
    same &= (charge == charge0) & (spin == spin0)
    same &= torch.tensor([d == task0 for d in dataset], device=counts.device, dtype=torch.bool)
    return bool(same.all())


def _unmerged_for(predictor):
    """The same checkpoint and settings, experts not merged: built on first need and kept"""
    if predictor._mxt_unmerged is None:
        import copy
        settings = copy.copy(predictor.inference_settings)
        settings.merge_mole = False
        path, device = predictor._mxt_build
        predictor._mxt_unmerged = _build_uma_crystal_predictor(path, device, settings)
        print('merge_mole: a batch the merged UMA experts do not route (another composition, charge, spin or task, '
              'or a call before the first periodic crystal) goes to an unmerged copy of the model', flush=True)
    predictor._mxt_unmerged_calls += 1
    return predictor._mxt_unmerged


def _build_uma_crystal_predictor(model_path, device, inference_settings):
    """Load the predict unit and strip the omc force/stress tasks, as described in
    :func:`init_uma_crystal_predictor`'s Returns."""
    predictor = pretrained_mlip.load_predict_unit(
        model_path,
        inference_settings=inference_settings,
        # `always_use_pbc: True` was here and was DEAD: fairchem's
        # _build_overrides_from_settings shallow-copies this dict, so its
        # "user overrides win" merge is d.update(d) and the value stayed False.
        # Removed rather than left in place -- it protected nothing, and if that
        # aliasing is ever fixed upstream it would force periodic images onto the
        # ISOLATED-MOLECULE leg, whose diffuse cell is not enlarged, silently
        # corrupting every lattice energy. pbc is read per-sample from the data,
        # which is the correct behaviour and what actually happens today.
        overrides={"backbone": {"direct_forces": False,
                                "regress_forces": False,
                                "regress_stress": False}},
        device=device,
    )
    # energy tasks only: with forces and stress off the model returns no output for those tasks, and fairchem >= 2.16
    # denormalises every task of every dataset (model.module.tasks, which predictor.tasks now returns), not only the
    # batch dataset's -- popping omc's alone left oc20_forces to raise KeyError
    for name in [n for n, t in predictor.tasks.items() if t.property != 'energy']:
        predictor.tasks.pop(name)
    for tasks in predictor.dataset_to_tasks.values():
        tasks[:] = [t for t in tasks if t.property == 'energy']

    return predictor


def init_uma_mol_predictor(model_path):
    """
    Load a UMA predict unit on CUDA, reduced to the ``omol_energy`` task.

    Loads ``model_path`` with ``inference_settings='default'``, the backbone
    override ``direct_forces=True`` and ``device="cuda"`` (fixed; there is no device
    argument). Then sets ``predictor.inference_mode.compile = False`` and
    ``predictor.inference_mode.tf32 = True``, replaces ``predictor.tasks`` with
    ``{'omol_energy': ...}``, and keeps only the ``dataset_to_tasks['omol']`` entries
    whose ``name`` contains ``'energy'``.

    Parameters
    ----------
    model_path : str or path-like
        Checkpoint passed to fairchem's ``pretrained_mlip.load_predict_unit``.

    Returns
    -------
    predict unit
        The loaded and reduced predictor.
    """
    predictor = pretrained_mlip.load_predict_unit(
        model_path,
        inference_settings='default',
        overrides={"backbone": {  # "always_use_pbc": True,
            "direct_forces": True}},
        device="cuda",
    )
    predictor.inference_mode.compile = False
    predictor.inference_mode.tf32 = True

    # some savings if we do energy-only
    # don't do this if you want forces and stresses
    # admittedly this is only partially effective - I can't kill the backward call completely for come reason
    energy_task = predictor.tasks["omol_energy"]
    predictor.tasks = {"omol_energy": energy_task}
    predictor.dataset_to_tasks["omol"] = [
        t for t in predictor.dataset_to_tasks["omol"] if "energy" in t.name
    ]
    return predictor
