"""Streaming search: a fixed set of slots, each carrying one start through every stage on its own clock.

Opt-in through the search config's ``stream`` block (``run_search.crystal_search``); ``run_search._search_loop`` is
not used then.

In a batch search every row of a batch steps until the batch stops (its slowest row, the 95% quorum or the step
cap), so rows retired early (cascade, capture, convergence) leave the batch smaller but the batch's sequential depth
unchanged, and a GPU step of a small batch costs much the same at any occupancy. Here each of ``slots`` slots holds
one start and its own state: the stage it is in, its step count in that stage, its Rprop step sizes, its best state
and loss in the stage, and its convergence record. Every step evaluates all occupied slots together; every
``check_every`` steps each slot is tested and, when its row has finished its stage, moved to the next stage in place
(from its best state, Rprop state reset to the new stage's lr) or, after the last stage, emitted; an emptied slot
takes the next start at once.

Per stage, as ``gradient_descent_optimization`` would run it (wrap mode, Rprop):
- the loss is the stage target's compute plus, with ``compression_factor``, its pressure term
  (``compute_auxiliary_loss``), per row;
- a row leaves the stage at ``max_num_steps - 1`` evaluated steps; with ``convergence_eps`` > 0, from 50 steps on,
  when its own EMA-smoothed parameter change (``ema_trajectory``, alpha 0.1; the mean absolute step-to-step change
  over its last 50 smoothed steps) is below ``convergence_eps`` -- ``check_convergence``'s per-row test, without
  the batch's 95% quorum;
- ``early_stop`` retires a row whose loss at its first check past each listed step exceeds the lowest finished
  final energy of its condition + margin x ``early_stop_kT`` (inactive until one has finished); with ``minima`` the
  final energy
  is the enveloped one at the last stage's cutoff (``minimum_f`` x kT), as the stages evaluate, and a bfgs row's loss
  is that of its accepted point (a stage at another cutoff still reads its own loss against it);
- Rprop is torch's rule (etas 0.5 / 1.2, step sizes in [1e-6, 50], first step lr); the gradient-norm clip and
  anneal_lr, which do not change Rprop's steps, are not applied;
- each stage is evaluated at its own ``cutoff``, ``supercell_size`` and ``optim_target`` (rows of stages that share
  all three are evaluated in one call, so stages that differ cost one call each per step): a search may relax under
  eLJ first and finish under an MLIP (``minima.MLIP_TARGETS``, its model loaded once by ``utils.parse_opt_config``
  from ``cfg:mace_predictor_path`` / ``cfg:uma_predictor_path``); the last stage's target is the minima's, and each
  target's rows per call are halved on its own out-of-memory errors (an MLIP call holds far fewer rows than an eLJ
  one: MACE-OFF24 on MIPCAS ~175 MB per row for a gradient, 2026-10-30);
- before each step a row whose cell is flat -- each angle within ``clean_cell_parameters``' range ``ANGLE_RANGE`` but
  together giving volume / (a b c) below ``FLAT_VF`` -- is dropped (not in the output; counted in the effort file's
  ``flat_dropped``; a resumed run draws it again) and its slot refilled: its periodic cluster would take gigabytes
  (on MIPCAS eLJ, 2026-10-30, one such row asked for 6.4 GB, and the out-of-memory fallback then halved every
  call for 200 steps).
The last stage may instead be ``optimizer_func: bfgs`` (needs ``minima``, no compression): per row, gradient-only
BFGS on the stage's loss, one trial point per step (``_bfgs_step``), each step capped per block by
``minima.POLISH_CAPS`` times a trust factor; a row leaves the stage when, after at least ``BFGS_MIN_UPDATES``
updates, the BFGS decrement 0.5 g^T B g / kT is below ``convergence_eps`` (kT; default 1e-4), at ``max_num_steps - 1``
steps, or after ``minima.POLISH_TRIES`` rejected trials twice in a row (the inverse Hessian reset to the identity in
between). It takes the polish's work into the stream's
batched calls: rows reach ``finish_minima`` close to converged, so its Newton polish needs few iterations.
With the search config's ``minima`` block every stage is evaluated with ``minima.lj_envelope`` (the LJ-family
computes switched off smoothly over the last ``lj_envelope`` A before the stage's cutoff, as the polish evaluates
them), the last stage captures (``MinimaLibrary.capture_query`` every ``capture_every`` steps; on MIPCAS eLJ,
2026-10-30, rows captured in the first stage reached the captured minimum on a full polish 80% of the time, with or
without its compression term, against 89-95% in the last stage, and capturing there saved no time), and emitted
rows are finished in groups of ``polish_chunk`` (default 1,000) by ``minima.finish_minima``, whose polish captures
too. The first random-start group can be smaller (``first_polish_chunk``, default ``polish_chunk``), so the library
starts filling sooner: on MIPCAS eLJ (2026-10-30) a first group of 250 cut the polish's evaluations by 12% and its
converged polishes from 510 to 272, but the extra group cost wall time, so it suits energies whose calls are costly
rather than eLJ. With ``polish_defer`` (iterations; default ``POLISH_DEFER`` under the Newton polish, none under
bfgs, whose inverse-Hessian estimate a deferral would lose), a group's polish stops there and a row it leaves
unconverged awaits the next group, at its polished point (``finish_minima``'s ``defer_after``; seeds too, except under ``stop_p``), so the few rows far
from a minimum no longer hold every group open; the effort file counts them (``polish_deferred``), and at the end the
remaining rows are polished in groups until none is deferred. At the end the run writes ``<run>_minima.pt``, one row
per minimum with its hit counts (``minima.minimum_rows``), and with ``basin_set`` the same minima as a basin set
(``basin_set.write_basin_set``) in ``<run>_basins/``, its header naming the energy (target, model id, units, the
analysis settings), the search (run, config hash, stop rule, counts) and the identity rules; an earlier folder there
is moved aside, never overwritten. Seeds are deferred as random starts are (except under ``stop_p``, whose seed rule
counts whole groups), and with a ``quota`` a seed whose condition has met it is skipped (``seeds_skipped``); with
``cfg:num_samples`` 0 a run polishes its seeds and draws no random start. With ``cfg:min_intermolecular_contact``
(A; default off) every group is tested before its polish, and a row (seed or emitted start) whose closest
intermolecular atom pair is nearer is dropped (``drop_contact_clashes``; ``contact_dropped`` in the effort file), so
an MLIP hole of interpenetrating molecules never enters the library, the outputs, the cascade's running minimum or the
stop rule. A row emitted unrelaxed (cascaded, or at a stage's step cap) is tested as it is.

A search's conditions are its (molecule, space group, Z') combinations (``minima.row_key``; the stream gets one
template of each, ``utils.init_samples_to_optim`` with ``num_samples=1``), in identifier order, each with
``cfg:num_samples`` starts at most: start ``k = c N + j`` is start j of condition c. A condition's starts are drawn in
blocks of M = min(``slots``, N) (``get_initial_state`` seeded by c times the blocks per condition plus the block, so a
one-condition stream with ``slots`` equal to a batch search's ``batch_size`` relaxes the same starts) and carry
``start_index``. With a ``quota`` the blocks are of min(``slots``, N, ``quota``). An emptied slot takes the next start of the drawing condition with the fewest rows in slots among those
with fewer rows outstanding (in slots or awaiting the polish) than the minima they still need for their quota (no
bound without one); when no drawing condition may take one, the next condition is admitted, in order, at most
``window`` (default: all) drawing at once, and when none can be, the start goes to the drawing condition least over
its need rather than leave the slot idle. A condition stops drawing when its starts are all drawn or it meets its
quota. The cascade compares a row with its own condition's lowest finished
energy. With ``quota`` (needs ``minima``; not with ``stop_p``) a condition is done once its library minima within
``quota_band_kT`` (default 10) of its lowest number ``quota``: checked after each polish group, it draws no more
starts, and its rows in slots and awaiting the polish are dropped (``quota_dropped`` in the effort file; a resumed
run finds the condition done and draws nothing for it). The run writes ``<run>_conditions.json``: per condition its
finished random starts, minima, minima within the band (``quota_band_kT`` with a quota, else ``stop_band_kT``), lowest
E/kT and whether it met its quota. Admitting conditions only as the slots need them keeps a condition's rows together, so its
library, capture and cascade reference fill early while it is still drawing, and the bound on its outstanding rows
keeps the rows dropped at its quota few. With ``connected_starts``
(default on) a start whose molecules' contact network at the first stage's cutoff does not span three dimensions
(``contact_dimension``: isolated layers, chains or molecules, which no force under the cut-off energy can bring
together) is drawn again, at most ``MAX_REDRAWS`` times; the effort file counts them (``starts_disconnected``,
``starts_redrawn``, ``starts_kept_disconnected``). On NEHZOR eLJ (P2_1/c, 2026-10-30) 28% of the random starts were
such slabs, an axis over 40 A at normal density, and about as many ended as isolated layers 5 kT and more above the
lowest minimum; on MIPCAS (P-1) 1 in 500. With ``seeds`` (a saved
list of crystal rows, e.g. another search's output or a set of known structures; needs ``minima``) the seeds come
first, each put on this search's copy of its molecule and polished directly, without a descent stage, in groups of
``polish_chunk``, with start index -(j + 1): the polish relaxes them, takes their Hessians and merges or captures
the repeats, and their minima are in the library before any random start reaches it. (On MIPCAS eLJ, 2026-10-29:
the 13,505 anchors of an earlier eLJ prior polished to 100 minima and the 9,237 of a UMA prior to 80; each set
reached all 15 minima within 2 kT of the lowest that a random run found. Entering at the last stage instead took
about as many evaluations for the eLJ seeds and about 30% fewer for the UMA seeds, and the UMA seeds then reached
14 of the 15.) The seeds are taken in a random order (seeded by ``opt_seed``), so that with ``stop_p`` they stop as
the random starts do: before each seed group the Good-Turing bound over the seeds polished so far
(``minima.missing_mass(seeds=True)``) is compared with ``stop_p``, and once below it the remaining seeds are skipped.
The random starts' own bound leaves out of f1 the minima a seed also reached (``missing_mass``'s ``credit_seeds``).
(Simulated on the eLJ-prior seeds above, 50 orders: stopped after 1,000-2,000 of the 13,505, with all 15 minima
within 2 kT found.) In a file of distinct minima, such as another run's ``_minima.pt``, most seeds are singletons, the
bound stays high, and the file is polished whole. Outputs are committed after every finished group, the group's rows as the next file of
``<run>_parts/`` (``load_stream_outputs`` reads a run's committed rows), and merged into ``<run>.pt`` at the end; a
resumed run skips the starts already in its output and redraws the rest (rows in flight at a stop are relaxed
again).

With ``stop_p`` (needs ``minima``, and one molecule, space group and Z' in the search), after every finished group
the Good-Turing estimate of the chance that the next random start finds a minimum not yet found within
``stop_band_kT`` of the lowest (``minima.missing_mass``, its 90% upper bound) is compared with ``stop_p``; below it the
run ends at once: the rows in flight and the emitted rows not yet polished are dropped, by the same estimate unlikely
to hold a new minimum (finishing them took about 30% of a MIPCAS eLJ run, 2026-10-30), and their count is recorded
(``stopped.dropped``). A resumed run draws them again. The estimates are recorded in the effort file. A stop request
(``stop``) still drains: no new starts, the slots in flight finish.

The endpoint mode (``minima.polish: 'none'``; example ``configs/crystal_searches/minima_stream/mipcas_elj_balls.yaml``)
drops the polish and every Hessian. The last stage must be bfgs with ``fmax`` (kT / A): it stops a row when every
component of its force in the FD identity metric's Angstrom-like coordinates is below ``fmax``, and with
``energy_noise`` (kT) it accepts a step within the energy's noise on the slope test (``_bfgs_step``). The row is
emitted at its accepted point, where the force was taken. An endpoint whose bfgs stage ended on its own (force test
or giving up; not cascaded or at the step cap, which are kept with status 2 and are no minimum) is then matched as its
minimum (``minima.finish_endpoints``). One that matches no known minimum takes one gradient and Hessian (unless
``minima.check`` is false: then it is added as it is): positive
semi-definite with a small Newton decrement, it is a new minimum; otherwise (a saddle, which the force test cannot tell
from a minimum, or a row that gave up short of one) its descent is finished by ``minima.bfgs_polish`` (status 6, a
saddle kept on the row). Repeats take none. Minima are identified by a ball of ``minima.merge_A`` in that metric, captured
during the last stage by a ball of ``capture_A`` (``minima.MinimaLibrary(ball=True)``, factors
``minima.metric_factor``), and counted by the same stop rule. Groups are small (``ENDPOINT_POLISH_CHUNK`` by default),
so the library fills as the endpoints arrive; seeds start in the last stage, before any random start, and their own
bound is checked as each group finishes. (MIPCAS eLJ, 2026-11-06, 1,000 starts, the polish run only as a reference:
85% of fixed-bfgs endpoints within 0.1 A of their polished minimum, against 30% under the decrement test; descents and
no polish 178k evaluations, against 193k for descents and polish; ball capture at 0.1-0.3 A saved 11-14% of the
descents' evaluations, 0.13-0.15% of captures to another minimum. These ran at fmax 0.05 in the loss's raw units,
0.0073 kT / A, and with the rotation block rg times the plain rotation-vector step, not yet the geodesic angle.)
(The endpoint run of 2,025 starts without that check: 58 of its 153 'minima' within 10 kT were saddles, and its
stop needed 2,025 starts against the polished run's 1,642. Its endpoints replayed through the check: no saddle left
within 10 kT, 136 minima as the polished run, 31 saddles descended, 7,660 evaluations for the checks and descents,
and the stop's bound below 0.01 at 1,200 starts; every polished-run minimum within 5 kT found, plus 9 true minima
0.3-1.7 A from its nearest.)
Z' = 1 only: the config check refuses fmax and the mode for any other Z'. While seeds are queued or in flight the
random starts' stop rule waits, so no seed is dropped with the rows in flight.

With ``trajectories`` (``TRAJECTORY_DEFAULTS``: ``every``, ``band_kT``, ``net_A``) the stream records descent
states: every ``every`` steps (default every step), each evaluated state of a stage without compression evaluated as
the last stage is (target, cutoff, supercell size: the minima's currency), with its E/kT and the gradient of E/kT,
and the finish step's saddle descents (``minima.finish_endpoints``) add their accepted steps. Nothing is thinned or cut
while recording. A finished start's states join the next part file of ``<run>_traj_parts/``; at the end they merge
into ``<run>_traj.pt`` (``_merge_trajectories``; a start keeps the states of the attempt its output row names), and
with ``basin_set`` the states within ``band_kT`` of their condition's lowest minimum, thinned to a ``net_A`` net
within each descent group, are written as a band set in ``<run>_band/`` (``write_band``): the low-energy states a prior
is built from, each tagged with the minimum its descent ended at.

Termination: a start is in a slot for at most the sum of its stages' max_num_steps - 1 steps (rounded up to
check_every), the starts (seeds and ``num_samples`` random ones per condition) are finite, each call for a start draws
a block, retires a condition or returns one (``next_start``), and the polish is bounded, so the loop ends; ``stop_p``
and ``quota`` can only end it sooner.
"""
import gc
import json
import math
import os
import time

import torch
from typing import Optional

from mxtaltools.common.utils import is_cuda_oom
from mxtaltools.crystal_search.crystal_opt_utils import canonicalize_aunit, wrap_centroid
from mxtaltools.crystal_search.run_state import atomic_json_dump, atomic_torch_save, committed_outputs
from mxtaltools.dataset_utils.utils import collate_data_list

STREAM_DEFAULTS = dict(slots=None, check_every=5, polish_chunk=None, first_polish_chunk=None, seeds=None, stop_p=None,
                       stop_band_kT=5.0, connected_starts=True, quota=None, quota_band_kT=10.0, window=None,
                       polish_defer=None, basin_set=False, trajectories=None)
TRAJECTORY_DEFAULTS = dict(every=1, band_kT=15.0, net_A=0.1)  # cfg:stream.trajectories (module docstring)
ENDPOINT_POLISH_CHUNK = 25  # polish_chunk's default without a polish: a group is cheap, and the library (capture,
# the stop rule) should fill as the endpoints arrive
STAGE_KEYS = {'optim_target', 'enforce_reduced', 'compression_factor', 'cutoff', 'init_lr', 'convergence_eps',
              'optimizer_func', 'anneal_lr', 'grad_norm_clip', 'show_tqdm', 'max_num_steps', 'target_packing_coeff',
              'centroid_boundary', 'early_stop', 'early_stop_kT', 'supercell_size', 'convergence',
              'fmax', 'energy_noise', 'exp6_kwargs'}
ETAS, STEP_SIZES = (0.5, 1.2), (1e-6, 50.0)  # torch.optim.Rprop defaults (init_opt uses them)
EMA_ALPHA, CONV_WINDOW = 0.1, 50  # check_convergence's smoothing and window
REGROW_STEPS = 200  # clean steps before a halved evaluation chunk is doubled again
ANGLE_RANGE = (0.2 * math.pi, 0.8 * math.pi)  # clean_cell_parameters' bound on each cell angle (angle_pad 0.6)
FLAT_VF = 0.01  # volume / (a b c) below which a row's cell counts as flat and the row is dropped before a step
MAX_REDRAWS = 20  # redraws of a start whose contact network is not 3-periodic; after them the last draw is kept
REDRAW_BLOCK = 100000  # a redraw's block index offset per attempt (get_initial_state seeds by block index)
BFGS_MIN_UPDATES = 3  # accepted BFGS updates before a row's decrement can end its stage (B starts as a guess)
BFGS_SHRINK = 0.25  # a rejected trial's step is shortened by this factor for the next trial
BFGS_HZ_DELTA = 0.1  # delta of the approximate Wolfe acceptance (Hager and Zhang 2005's default)
POLISH_DEFER = 8  # newton polish iterations per group before an unconverged row awaits the next group (default; on
# qm9rc eLJ, 2026-10-31, half the polish's sequential calls for the same minima and polish evaluations)


def check_stream_config(config):
    """The ``stream`` block with STREAM_DEFAULTS filled in (``slots`` defaults to ``batch_size``, ``polish_chunk`` to
    1,000: the polish's wall time is its sequential depth, so larger groups cost less per row -- 400 MIPCAS rows
    polished in one call took 33 s against 74 s in four calls of 100, 2026-10-28 -- but the library, and so capture
    and the cascade, waits for the first group: at 4 x 500 slots a 2,000-start run captured nothing, 2026-10-30), or
    None without it. Raises
    ValueError on an unknown key, a campaign (``coord_dir``), a start method other than 'random' or 'reasonable',
    ``stop_p`` outside (0, 1) or without the ``minima`` block, a ``quota`` that is not a positive count, without the
    ``minima`` block or with ``stop_p``, a ``window`` that is not a positive count, a ``seeds`` file that does not
    exist or ``seeds`` without the ``minima`` block, or a stage it
    does not reproduce: an optimizer other than rprop (bfgs is allowed on the last stage, with the ``minima`` block, no
    compression and ``convergence_eps`` > 0), an rprop stage without ``init_lr``, a cutoff not above the minima
    block's ``lj_envelope``, ``early_stop`` on a stage whose target is not the last stage's, clamp mode,
    ``enforce_reduced``, ``fd_refold``, ``target_packing_coeff``, ``keep_lowest_fraction``, ``convergence: grad``,
    or any other stage key."""
    block = getattr(config, 'stream', None)
    if block is None:
        return None
    block = dict(block if isinstance(block, dict) else vars(block))
    unknown = sorted(set(block) - set(STREAM_DEFAULTS))
    if unknown:
        raise ValueError(f"cfg:stream: unknown key(s) {unknown}; known {sorted(STREAM_DEFAULTS)}")
    s = {**STREAM_DEFAULTS, **block}
    s['slots'] = int(s['slots'] or config.batch_size)
    minima_ = getattr(config, 'minima', None)
    minima_ = {} if minima_ is None else dict(minima_ if isinstance(minima_, dict) else vars(minima_))
    endpoint = minima_.get('polish') == 'none'
    s['polish_chunk'] = int(s['polish_chunk'] or (ENDPOINT_POLISH_CHUNK if endpoint else 1000))
    s['first_polish_chunk'] = int(s['first_polish_chunk'] or s['polish_chunk'])
    s['check_every'] = int(s['check_every'])
    if s['slots'] < 1 or s['check_every'] < 1 or s['polish_chunk'] < 1 or s['first_polish_chunk'] < 1:
        raise ValueError(f"cfg:stream: slots, check_every, polish_chunk and first_polish_chunk must be positive, "
                         f"got {s}")
    if s['stop_p'] is not None:
        s['stop_p'], s['stop_band_kT'] = float(s['stop_p']), float(s['stop_band_kT'])
        if not 0 < s['stop_p'] < 1 or not s['stop_band_kT'] > 0:
            raise ValueError(f"cfg:stream: stop_p must be in (0, 1) and stop_band_kT positive, got {s}")
        if getattr(config, 'minima', None) is None:
            raise ValueError("cfg:stream.stop_p counts minima: it needs the cfg:minima block")
    if s['quota'] is not None:
        s['quota'], s['quota_band_kT'] = int(s['quota']), float(s['quota_band_kT'])
        if s['quota'] < 1 or not s['quota_band_kT'] > 0:
            raise ValueError(f"cfg:stream: quota must be a positive count and quota_band_kT positive, got {s}")
        if getattr(config, 'minima', None) is None:
            raise ValueError("cfg:stream.quota counts minima: it needs the cfg:minima block")
        if s['stop_p'] is not None:
            raise ValueError("cfg:stream: quota and stop_p are two stop rules; set one")
    s['basin_set'] = bool(s['basin_set'])
    if s['basin_set'] and getattr(config, 'minima', None) is None:
        raise ValueError("cfg:stream.basin_set writes the run's minima: it needs the cfg:minima block")
    if s['polish_defer'] is not None:
        s['polish_defer'] = int(s['polish_defer'])
        if s['polish_defer'] < 1:
            raise ValueError(f"cfg:stream.polish_defer must be a positive count of iterations, got {s['polish_defer']}")
    if s['window'] is not None:
        s['window'] = int(s['window'])
        if s['window'] < 1:
            raise ValueError(f"cfg:stream.window must be a positive count of conditions, got {s['window']}")
    if s['seeds'] is not None:
        if not os.path.exists(str(s['seeds'])):
            raise ValueError(f"cfg:stream.seeds: no file {s['seeds']!r}")
        if getattr(config, 'minima', None) is None:
            raise ValueError("cfg:stream.seeds are polished: they need the cfg:minima block")
    if s['trajectories'] is not None:
        t_ = s['trajectories']
        t_ = dict(t_ if isinstance(t_, dict) else vars(t_))
        bad = sorted(set(t_) - set(TRAJECTORY_DEFAULTS))
        if bad:
            raise ValueError(f"cfg:stream.trajectories: unknown key(s) {bad}; known {sorted(TRAJECTORY_DEFAULTS)}")
        t_ = {**TRAJECTORY_DEFAULTS, **t_}
        t_ = dict(every=int(t_['every']), band_kT=float(t_['band_kT']), net_A=float(t_['net_A']))
        if t_['every'] < 1 or not t_['band_kT'] > 0 or not t_['net_A'] > 0:
            raise ValueError(f"cfg:stream.trajectories: every >= 1, band_kT > 0 and net_A > 0, got {t_}")
        if not minima_:
            raise ValueError("cfg:stream.trajectories keeps states by E/kT: it needs the cfg:minima block")
        s['trajectories'] = t_
    if getattr(config, 'coord_dir', None):
        raise ValueError("cfg:stream does not run in a campaign (cfg:coord_dir) yet")
    if config.init_sample_method not in ('random', 'reasonable'):
        raise ValueError(f"cfg:stream draws its own starts: init_sample_method 'random' or 'reasonable', "
                         f"got {config.init_sample_method!r}")
    stages = [st if isinstance(st, dict) else vars(st) for st in config.opt]
    for i, st in enumerate(stages):
        bad = sorted(set(st) - STAGE_KEYS)
        if bad:
            raise ValueError(f"cfg:stream: cfg:opt[{i}] key(s) {bad} are not reproduced by the stream")
        opt = str(st.get('optimizer_func', '')).lower()
        if opt == 'bfgs':
            if i != len(stages) - 1:
                raise ValueError(f"cfg:stream: cfg:opt[{i}]: only the last stage may be bfgs")
            if getattr(config, 'minima', None) is None:
                raise ValueError("cfg:stream: a bfgs stage measures its decrement in kT: it needs the cfg:minima block")
            if st.get('compression_factor'):
                raise ValueError(f"cfg:stream: cfg:opt[{i}]: a bfgs stage takes no compression_factor")
            if st.get('fmax') is not None:
                if not float(st['fmax']) > 0:
                    raise ValueError(f"cfg:stream: cfg:opt[{i}].fmax must be positive (kT / A), got {st['fmax']!r}")
            elif not float(st.get('convergence_eps', 1e-4)) > 0:
                raise ValueError(f"cfg:stream: cfg:opt[{i}]: a bfgs stage needs convergence_eps > 0 (kT) or fmax")
            if st.get('energy_noise') is not None and not float(st['energy_noise']) >= 0:
                raise ValueError(f"cfg:stream: cfg:opt[{i}].energy_noise must be >= 0 (kT), got {st['energy_noise']!r}")
        elif opt != 'rprop':
            raise ValueError(f"cfg:stream: cfg:opt[{i}].optimizer_func must be rprop (or bfgs on the last stage)")
        elif st.get('fmax') is not None or st.get('energy_noise') is not None:
            raise ValueError(f"cfg:stream: cfg:opt[{i}]: fmax and energy_noise are bfgs stage keys")
        elif st.get('init_lr') is None:
            raise ValueError(f"cfg:stream: cfg:opt[{i}]: an rprop stage needs init_lr")
        if st.get('centroid_boundary', 'clamp') != 'wrap':
            raise ValueError(f"cfg:stream: cfg:opt[{i}].centroid_boundary must be 'wrap'")
        if st.get('enforce_reduced') or st.get('target_packing_coeff') is not None:
            raise ValueError(f"cfg:stream: cfg:opt[{i}] enforce_reduced / target_packing_coeff are not supported")
        if st.get('convergence', 'params') != 'params':
            raise ValueError(f"cfg:stream: cfg:opt[{i}].convergence must be 'params' (per row, no quorum)")
    minima = getattr(config, 'minima', None)
    if minima is not None:
        from mxtaltools.crystal_search.run_search import MINIMA_DEFAULTS
        env = {**MINIMA_DEFAULTS, **dict(minima if isinstance(minima, dict) else vars(minima))}['lj_envelope']
        if env is not None and any(float(st.get('cutoff') or 10) <= float(env) for st in stages):
            raise ValueError(f"cfg:stream: every stage's cutoff must exceed cfg:minima.lj_envelope ({env} A), "
                             "which every stage is evaluated with")
    if (endpoint or any(st.get('fmax') is not None for st in stages)) and \
            any(int(z) != 1 for z in (getattr(config, 'zp_to_search', None) or [1])):
        raise ValueError("cfg:stream: fmax and minima.polish 'none' measure in the FD identity metric: Z' = 1 only")
    if endpoint and (str(stages[-1].get('optimizer_func', '')).lower() != 'bfgs' or stages[-1].get('fmax') is None):
        raise ValueError("cfg:minima.polish 'none' takes each last-stage endpoint as its minimum: the last stage must "
                         "be bfgs with fmax, which converges it")
    last_target = str(stages[-1]['optim_target']).lower()
    for i, st in enumerate(stages):
        if str(st['optim_target']).lower() != last_target and st.get('early_stop'):
            raise ValueError(f"cfg:stream: cfg:opt[{i}].early_stop compares the stage's loss with finished energies "
                             f"of the last stage's target ({last_target}); its target is {st['optim_target']!r}")
    return s


class _Slots:
    """Per-slot state, on ``device`` (parameters, Rprop) and the CPU (counters, records)."""

    def __init__(self, n, d, device):
        self.row = [None] * n
        self.start = torch.full((n,), -1, dtype=torch.long)
        self.stage = torch.zeros(n, dtype=torch.long)
        self.nstep = torch.zeros(n, dtype=torch.long)
        self.steps_in = torch.zeros(n, 8, dtype=torch.long)  # steps per stage, for the output record
        self.X = torch.zeros(n, d, device=device)
        self.step_size = torch.zeros(n, d, device=device)
        self.prev = torch.zeros(n, d, device=device)
        self.best_loss = torch.full((n,), float('inf'))
        self.best_x = torch.zeros(n, d)
        self.last_loss = torch.full((n,), float('inf'))
        self.casc_k = torch.zeros(n, dtype=torch.long)
        self.ema_num = torch.zeros(n, d)
        self.ema_den = torch.zeros(n)
        self.smooth = torch.zeros(n, CONV_WINDOW, d)  # ring of the last smoothed parameters
        self.cap_id = torch.full((n,), -1, dtype=torch.long)
        # bfgs stage, per row (CPU, float64): accepted point, its loss and gradient, inverse-Hessian estimate, trust
        self.bx = torch.zeros(n, d, dtype=torch.float64)
        self.bf = torch.zeros(n, dtype=torch.float64)
        self.bg = torch.zeros(n, d, dtype=torch.float64)
        self.B = torch.eye(d, dtype=torch.float64).repeat(n, 1, 1)
        self.btrust = torch.ones(n, dtype=torch.float64)
        self.btries = torch.zeros(n, dtype=torch.long)  # rejected trials since the last accepted one
        self.bhave = torch.zeros(n, dtype=torch.bool)  # an accepted point exists
        self.bupd = torch.zeros(n, dtype=torch.bool)  # B has had an update (the first one is scaled)
        self.breset = torch.zeros(n, dtype=torch.bool)  # B was reset after a run of rejections
        self.bnupd = torch.zeros(n, dtype=torch.long)  # BFGS updates since B was last set
        self.balpha = torch.ones(n, dtype=torch.float64)  # fraction of the capped step the next trial takes
        self.bdone = torch.zeros(n, dtype=torch.bool)  # converged, or given up: leaves at the next check
        self.bconv = torch.zeros(n, dtype=torch.bool)  # fmax: the force test passed at the accepted point
        self.rg = torch.ones(n, dtype=torch.float64)  # the row's molecule radius of gyration (A): the fmax metric
        self.tbuf = [[] for _ in range(n)]  # trajectories: (stage, step, params [d], E/kT, gradient [d]) of this start

    def occupied(self):
        return [i for i, r in enumerate(self.row) if r is not None]

    def begin_stage(self, i, x, lr):
        self.X[i] = x.to(self.X)
        self.step_size[i] = lr
        self.prev[i] = 0
        self.nstep[i] = 0
        self.best_loss[i] = float('inf')
        self.last_loss[i] = float('inf')
        self.casc_k[i] = 0
        self.ema_num[i] = 0
        self.ema_den[i] = 0
        self.smooth[i] = 0
        self.B[i] = torch.eye(self.B.shape[-1], dtype=torch.float64)
        self.btrust[i] = 1.0
        self.btries[i] = 0
        self.bhave[i] = self.bupd[i] = self.breset[i] = self.bdone[i] = self.bconv[i] = False
        self.bnupd[i] = 0
        self.balpha[i] = 1.0


def _basin_records(config, stages, mcfg, scfg, counts):
    """(energy, search, identity) records of a stream run for a basin or band set's header."""
    import hashlib
    from mxtaltools.crystal_search import minima as mn
    from mxtaltools.crystal_search.coordinator import energy_model_id
    key = str(stages[-1]['optim_target']).lower()
    if key in mn.MLIP_TARGETS:
        energy = dict(target=key, model_id=energy_model_id(stages[-1], config), units='kJ/mol', per='molecule')
    elif key == 'exp6':  # crystal_exp6_energy: kJ/mol per molecule, sharp cutoff; the parameter set names the model
        kw = dict(stages[-1].get('exp6_kwargs') or {})
        energy = dict(target=key, model_id=f"exp6:{kw.get('params', 'fit')}:{kw.get('charges', 'mmff')}",
                      units='kJ/mol', per='molecule', exp6_kwargs=kw)
    else:
        energy = dict(target=key, model_id=f'{key}:lj_coeff=1', units=f'raw {key}' if key != 'elj' else 'raw eLJ',
                      per='asymmetric_unit')
    energy['analyze'] = dict(cutoff=float(stages[-1].get('cutoff') or 10),
                             supercell_size=int(stages[-1].get('supercell_size', 10)), repulsion=1.0,
                             lj_envelope_A=None if key == 'exp6' else mcfg['lj_envelope'], std_orientation=True)
    cfg_text = json.dumps(vars(config) if hasattr(config, '__dict__') else dict(config), sort_keys=True, default=str)
    search = dict(run=config.run_name, out_dir=str(config.out_dir), seeds=scfg['seeds'],
                  config_sha1=hashlib.sha1(cfg_text.encode()).hexdigest()[:16],
                  stop=dict(quota=scfg['quota'], quota_band_kT=scfg['quota_band_kT'], stop_p=scfg['stop_p'],
                            stop_band_kT=scfg['stop_band_kT']), counts=counts)
    if mcfg['polish'] == 'none':
        identity = dict(key="(identifier, space group, Z', handedness signs)", mode='endpoint balls',
                        merge_A=float(mcfg['merge_A']), capture_A=float(mcfg['capture_A']), fd_merge_A=mn.FD_MERGE_A,
                        fd_merge_kT=mn.FD_MERGE_KT)
    else:
        identity = dict(key="(identifier, space group, Z', handedness signs)", merge_d2=float(mcfg['merge_d2']),
                        capture_d2=float(mcfg['capture_d2']), fd_merge_A=mn.FD_MERGE_A, fd_merge_kT=mn.FD_MERGE_KT)
    return energy, search, identity


def _set_aside(path):
    """Move an existing folder at ``path`` aside to ``<path>_superseded_<k>``."""
    if os.path.exists(path):
        k = 0
        while os.path.exists(f'{path}_superseded_{k}'):
            k += 1
        os.rename(path, f'{path}_superseded_{k}')


def _write_basins(table, path, config, stages, mcfg, scfg, counts) -> dict:
    """Write a stream run's minima (``minima.minimum_rows``) as a basin set at ``path``
    (``basin_set.write_basin_set``), first moving an existing folder there aside to ``<path>_superseded_<k>``; returns
    a record for the effort file (the path and counts, or why nothing was written: Z' > 1 and lattice types that tie
    cell lengths are outside the format)."""
    from mxtaltools.crystal_search.basin_set import write_basin_set
    key = str(stages[-1]['optim_target']).lower()
    energy, search, identity = _basin_records(config, stages, mcfg, scfg, counts)
    _set_aside(path)
    try:
        meta = write_basin_set(table, path, kT=float(mcfg['kT']), energy_attr=key, energy=energy, search=search,
                               identity=identity)
    except NotImplementedError as e:
        print(f"{config.run_name}: no basin set written ({e})")
        return dict(path=None, reason=str(e))
    counts_ = (meta.get('provenance') or {}).get('counts') if isinstance(meta, dict) else None
    print(f"{config.run_name}: basin set {path} ({counts_})")
    return dict(path=path, counts=counts_)


def _merge_trajectories(traj_dir, path, opt_outs, keys, tcfg, kT) -> dict:
    """cfg:stream.trajectories at the end of a run: the kept states of the starts in ``opt_outs``, from the merged
    file an earlier invocation of this run left at ``path`` (the base) and the part files, merged into ``path``, the
    parts removed. Each record carries its start's attempt token (process, emission counter; ``emit``), and a start
    keeps the records of the attempt its output row names (``traj_attempt``), one attempt whole: a resumed run that
    relaxed a start again drops the earlier attempt's states, wherever they were saved. Returns the effort file's
    record.

    The file is a dict: ``format`` 'stream_trajectories/1'; ``keys`` the conditions (identifier, space group, Z');
    ``kT``; ``settings`` (cfg:stream.trajectories); and per state ``start_index``, ``condition`` (into ``keys``),
    ``handedness``, ``stage``, ``step``, ``params`` (the evaluated full cell parameters, cleaned, centre unwrapped,
    float64; a finish-step saddle descent's steps are stage = the number of stages, in the identity description),
    ``f_kT`` (the stage's E/kT there, under the minima block's envelope), ``grad_kT`` (its gradient with respect to the
    parameters it was evaluated at: a stage's own description, before the hard cell clean, whose clip and hardtanh pass
    no gradient, so a length or angle the clean held at its bound reads 0), ``attempt`` (the start's attempt token) and
    ``minimum_id`` (the minimum the start ended at, -1 if none)."""
    sources = []  # one list of records per source, in order
    if os.path.exists(path):
        b = torch.load(path, weights_only=False)
        hb = b['handedness']
        sources.append([dict(start=int(b['start_index'][q]), c=int(b['condition'][q]), hand=hb[q],
                             stage=int(b['stage'][q]), step=int(b['step'][q]), x=b['params'][q],
                             f=float(b['f_kT'][q]), g=b['grad_kT'][q], att=tuple(b['attempt'][q].tolist()))
                        for q in range(len(b['f_kT']))])
    names = sorted(f_ for f_ in os.listdir(traj_dir) if f_.startswith('part_') and f_.endswith('.pt')) \
        if os.path.isdir(traj_dir) else []
    for f_ in names:
        sources.append(torch.load(os.path.join(traj_dir, f_), weights_only=False))
    finished = {int(r.start_index): r for r in opt_outs if 'start_index' in r.keys()}
    want = {s: tuple(r.traj_attempt.reshape(-1).tolist()) for s, r in finished.items() if 'traj_attempt' in r.keys()}
    sel = [r for src in sources for r in src if r['start'] in want and tuple(r['att']) == want[r['start']]]
    d = int(sel[0]['x'].numel()) if sel else 12
    hands = [r['hand'].reshape(-1) for r in sel]
    same = len({tuple(h.shape) for h in hands}) <= 1

    def mid(r):
        o = finished[r['start']]
        return int(o.minimum_id) if 'minimum_id' in o.keys() else -1

    out = dict(format='stream_trajectories/1', keys=[tuple(k_) for k_ in keys], kT=float(kT), settings=dict(tcfg),
               start_index=torch.tensor([r['start'] for r in sel], dtype=torch.long),
               condition=torch.tensor([r['c'] for r in sel], dtype=torch.long),
               handedness=torch.stack(hands) if hands and same else hands,
               stage=torch.tensor([r['stage'] for r in sel], dtype=torch.long),
               step=torch.tensor([r['step'] for r in sel], dtype=torch.long),
               params=torch.stack([r['x'] for r in sel]) if sel else torch.zeros(0, d, dtype=torch.float64),
               f_kT=torch.tensor([r['f'] for r in sel], dtype=torch.float64),
               attempt=torch.tensor([list(r['att']) for r in sel], dtype=torch.long).reshape(-1, 2),
               grad_kT=torch.stack([r['g'] for r in sel]) if sel else torch.zeros(0, d, dtype=torch.float64),
               minimum_id=torch.tensor([mid(r) for r in sel], dtype=torch.long))
    atomic_torch_save(out, path)
    for f_ in names:
        os.remove(os.path.join(traj_dir, f_))
    if os.path.isdir(traj_dir) and not os.listdir(traj_dir):
        os.rmdir(traj_dir)
    return dict(path=path, states=len(sel), starts=len({r['start'] for r in sel}))


#: per-row analysis outputs a search row carries that a band row does not (MIPCAS: the RDF is 88 KB and the fingerprint
#: 8 KB of a 97 KB row; cloned onto ~100k band rows they held 14 GB, 2026-11-09)
BAND_TEMPLATE_DROP = ('rdf', 'fingerprint')


def _bare_template(row):
    """A clone of ``row`` without the attributes of ``BAND_TEMPLATE_DROP``."""
    r = row.clone()
    for k_ in BAND_TEMPLATE_DROP:
        if k_ in r.keys():
            delattr(r, k_)
    return r


def molecule_turns(template, tol: float = 0.05) -> list:
    """The proper 180 degree turns about the principal axes (``crystal_fd.io_mxt.FRAME_TURNS``, as sign flips of the
    aligned frame) that map ``template``'s molecule, aligned to the standard axes at handedness +1, onto itself: every
    atom onto an atom of its element within ``tol`` A, one to one. Acridine (C2v): its C2 axis is the middle principal
    axis, so ``[(-1, 1, -1)]``. A molecule without such a symmetry: ``[]``."""
    from mxtaltools.crystal_building.utils import align_mol_batch_to_standard_axes
    from mxtaltools.crystal_fd.io_mxt import FRAME_TURNS
    b = collate_data_list([template.clone()])
    align_mol_batch_to_standard_axes(b, handedness=None)
    X, z = b.pos.double(), b.z.reshape(-1)
    out = []
    for s_ in FRAME_TURNS:
        d = torch.cdist(X * torch.tensor(s_, dtype=torch.float64), X)
        d[z[:, None] != z[None, :]] = math.inf
        best = d.argmin(dim=1)
        if float(d.min(dim=1).values.max()) < tol and len(set(best.tolist())) == len(best):
            out.append(tuple(s_))
    return out


def write_band(traj: dict, templates: dict, path: str, *, library, kT: float, key: str, band_kT: float,
               net_A: float, energy: dict, search: dict, identity: dict, device='cpu', predictor=None,
               cutoff: float = 10, supercell_size: int = 10, energy_chunk: int = 256, bands=None,
               exp6_kwargs=None, energy_from_traj: bool = False, count_only: bool = False,
               molecule_images: bool = False, net_out: Optional[dict] = None):
    """A band set at ``path`` (``basin_set.write_basin_set``, kind 'band') from a run's merged trajectories
    (``_merge_trajectories``' dict): the Z' = 1 states within ``band_kT`` of their condition's lowest library minimum
    (``library.f``, E/kT under the envelope), first thinned along each recorded segment (a start's stage: a state kept
    each time the path length since the segment's start passes another ``net_A``, in that state's own description),
    then in the identity description thinned in ascending E/kT to a net of radius ``net_A`` A (``minima.ball_net``)
    within each descent group (the minimum the state's descent ended at:
    states of one valley are compared with each other, which keeps the net's cost to the sum over groups of their
    sizes times their kept counts; two groups' states near a shared path can both be kept), each re-analysed on the
    hard cutoff (its energy ``E``). With ``bands`` [(lo, hi, budget), ...] (E/kT above the condition's lowest
    minimum; every hi at most ``band_kT``) the net is replaced by ``minima.banded_farthest_points``: per condition,
    farthest-point picks within each energy band, across descent groups, at most the budgets' sum. ``templates``
    maps a condition (identifier, space group, Z') to a row of its molecule. An existing folder at ``path`` is moved
    aside. ``energy_from_traj`` (MLIP targets only, ``minima.MLIP_TARGETS``): each kept state's ``key`` energy is its
    recorded E/kT times ``kT`` (an MLIP has no envelope, so the recorded energy is the reporting one), and the
    re-analysis computes the cheap terms only, without the predictor: no MLIP evaluation. ``molecule_images``: each
    state of the net is written again at each of its molecule's proper 180 degree turn symmetries
    (``molecule_turns``: acridine's C2), orientation R -> R diag(s), the same atoms and so the same crystal, which the
    FD description (blind to the molecule's own symmetry) holds as a second point; column ``molecule_image`` is the
    turn's index + 1 (0 for the state itself), and the record's ``image_elj_max_diff`` is the largest |eLJ| difference
    between an image and its state (one crystal: float noise). ``count_only``: return after the net, writing nothing
    (the record carries ``net`` and ``images``). ``net_out`` (a dict, with ``count_only``): filled with the net's rows
    as tensors, no crystal built: ``traj_index`` (into ``traj``), ``x`` [n, 12] and ``hand`` (identity description),
    ``f_kT``, ``group`` (the descent's minimum id), ``condition``, ``molecule_image``. Returns (meta or None, the record for the effort file, the
    evaluations of the target spent)."""
    from mxtaltools.crystal_search import minima as mn
    from mxtaltools.crystal_search.basin_set import NoRowWritten, write_basin_set
    if energy_from_traj and str(key).lower() not in mn.MLIP_TARGETS:
        raise ValueError(f"write_band: energy_from_traj is for MLIP targets {mn.MLIP_TARGETS}; {key!r} reports on "
                         f"another cutoff than its descent")
    if bands is not None and any(float(hi) > float(band_kT) for _, hi, _ in bands):
        raise ValueError(f"write_band: a band reaches above band_kT {band_kT}: {bands}")
    keys = [tuple(k_) for k_ in traj['keys']]
    templates = {k_: _bare_template(r) for k_, r in templates.items()}  # every band row is a clone of one
    lows = {}
    for k_, f_ in zip(library.key, library.f):
        lows[tuple(k_[:3])] = min(lows.get(tuple(k_[:3]), math.inf), f_)
    cond = traj['condition']
    lo = torch.tensor([lows.get(keys[int(c)], math.inf) for c in cond.tolist()], dtype=torch.float64)
    zp1 = torch.tensor([int(keys[int(c)][2]) == 1 for c in cond.tolist()], dtype=torch.bool)
    sel = torch.nonzero(zp1 & (traj['f_kT'] <= lo + float(band_kT))).flatten()
    rec = dict(path=None, states_in=int(len(cond)), in_band=int(len(sel)), net_A=float(net_A), band_kT=float(band_kT))
    if not len(sel):
        return None, dict(rec, reason="no Z' = 1 state in the band"), 0
    hand = traj['handedness'] if torch.is_tensor(traj['handedness']) else None
    if hand is None:
        raise NotImplementedError("write_band: conditions of different Z' in one trajectory file")
    # 1. along each recorded segment (a start's stage, in the order recorded) keep a state each time the path length
    #    since the segment's start passes another net_A (the path is at least as long as the displacement, so this
    #    keeps a superset of what a net of the segment would; tensors only)
    sel = sel[torch.argsort(traj['start_index'][sel] * 1000003 + traj['stage'][sel] * 10007 + traj['step'][sel])]
    x = traj['params'][sel].double()
    seg = traj['start_index'][sel] * 64 + traj['stage'][sel]
    rg_c = {c: mn.molecule_rg(templates[keys[c]]) for c in set(cond[sel].tolist())}
    rg_s = torch.tensor([rg_c[int(c)] for c in cond[sel].tolist()], dtype=torch.float64)
    same = torch.zeros(len(sel), dtype=torch.bool)
    same[1:] = seg[1:] == seg[:-1]
    step = torch.zeros(len(sel), dtype=torch.float64)
    j = torch.nonzero(same).flatten()
    for lo_ in range(0, len(j), 65536):
        jj = j[lo_:lo_ + 65536]
        W = mn.metric_factor(x[jj - 1], rg_s[jj - 1])
        step[jj] = torch.einsum('nji,nj->ni', W, mn.min_image(x[jj] - x[jj - 1])).norm(dim=1)
    seg_start = torch.nonzero(~same).flatten()
    owner = torch.cumsum((~same).long(), 0) - 1
    cum = torch.cumsum(step, 0)
    cum = cum - cum[seg_start][owner]
    tick = torch.floor(cum / float(net_A))
    keep = ~same
    keep[1:] |= same[1:] & (tick[1:] > tick[:-1])
    sel = sel[keep]
    rec['path_thinned'] = int(len(sel))
    # 2. the survivors in the identity description, as tensors (crystals built in chunks, then dropped)
    x_id, h_id = [], []
    for lo_ in range(0, len(sel), 2000):
        part = sel[lo_:lo_ + 2000].tolist()
        base = []
        for q in part:
            r = templates[keys[int(cond[q])]].clone()
            r.aunit_handedness = torch.as_tensor(hand[q]).reshape(r.aunit_handedness.shape).to(r.aunit_handedness.dtype)
            base.append(r)
        sub = mn._described(base, traj['params'][part].double(), device, mn.identity_description)
        x_id.append(torch.stack([r.full_cell_parameters().reshape(-1) for r in sub]).double())
        h_id.append(torch.stack([r.aunit_handedness.reshape(-1) for r in sub]).float())
        del base, sub
    x_id, h_id = torch.cat(x_id), torch.cat(h_id)
    # 3. the net, within descent groups, in ascending energy
    f = traj['f_kT'][sel]
    grp = traj['minimum_id'][sel]
    order = torch.argsort(f)
    rg_n = torch.tensor([rg_c[int(cond[sel[i]])] for i in order.tolist()], dtype=torch.float64)
    if bands is None:
        netkeys = [mn.identity_key(keys[int(cond[sel[i]])], h_id[i]) + (int(grp[i]),) for i in order.tolist()]
        net = order[mn.ball_net(x_id[order], netkeys, rg_n, float(net_A))]
    else:   # f above each state's condition's lowest library minimum
        idkeys = [mn.identity_key(keys[int(cond[sel[i]])], h_id[i]) for i in order.tolist()]
        f_rel = (f.double() - lo[sel].double())[order]
        net = order[mn.banded_farthest_points(x_id[order], idkeys, rg_n, f_rel, bands)]
    net = net[torch.argsort(f[net])]
    # the rows to write: the net's states (ri: index into sel; rx, rh: identity description), then their images
    ri, rx, rh = net, x_id[net], h_id[net]
    rimg = torch.zeros(len(net), dtype=torch.long)
    img_src = None
    if molecule_images:
        from mxtaltools.crystal_fd import so3
        turns = {c: molecule_turns(templates[keys[c]]) for c in set(cond[sel[net]].tolist())}
        src, s_rows, k_rows = [], [], []
        for j, i in enumerate(net.tolist()):
            for k_, s_ in enumerate(turns[int(cond[sel[i]])]):
                src.append(j), s_rows.append(s_), k_rows.append(k_ + 1)
        rec['molecule_turns'] = {str(keys[c]): [list(t_) for t_ in ts] for c, ts in turns.items()}
        if src:
            img_src = torch.tensor(src)
            x_im = rx[img_src].clone()
            R_im = so3.rotvec_to_matrix(x_im[:, 9:12].double()) * torch.tensor(s_rows, dtype=torch.float64)[:, None, :]
            x_im[:, 9:12] = so3.matrix_to_rotvec(R_im).to(x_im.dtype)
            xs_, hs_ = [], []
            for lo_ in range(0, len(src), 2000):   # into the identity description, as the states were
                part = img_src[lo_:lo_ + 2000]
                base = []
                for j in part.tolist():
                    r = templates[keys[int(cond[sel[int(net[j])]])]].clone()
                    r.aunit_handedness = rh[j].reshape(r.aunit_handedness.shape).to(r.aunit_handedness.dtype)
                    base.append(r)
                sub = mn._described(base, x_im[lo_:lo_ + 2000].double(), device, mn.identity_description)
                xs_.append(torch.stack([r.full_cell_parameters().reshape(-1) for r in sub]).double())
                hs_.append(torch.stack([r.aunit_handedness.reshape(-1) for r in sub]).float())
                del base, sub
            ri = torch.cat([net, net[img_src]])
            rx, rh = torch.cat([rx, torch.cat(xs_)]), torch.cat([rh, torch.cat(hs_)])
            rimg = torch.cat([rimg, torch.tensor(k_rows, dtype=torch.long)])
    rec['images'] = int((rimg > 0).sum())
    if count_only:
        if net_out is not None:
            net_out.update(traj_index=sel[ri], x=rx.float(), hand=rh.reshape(len(ri), -1)[:, 0].to(torch.int8),
                           f_kT=traj['f_kT'][sel[ri]].float(), group=traj['minimum_id'][sel[ri]].to(torch.int32),
                           condition=cond[sel[ri]].to(torch.int32), molecule_image=rimg.to(torch.int8))
        return None, dict(rec, net=int(len(net))), 0
    # 4. crystals for the rows only
    kept_rows = []
    for j, i in enumerate(ri.tolist()):
        r = templates[keys[int(cond[sel[i]])]].clone()
        r.aunit_handedness = rh[j].reshape(r.aunit_handedness.shape).to(r.aunit_handedness.dtype)
        kept_rows.append(r)
    reps = [dict(x=rx[j], hand=rh[j]) for j in range(len(ri))]
    if energy_from_traj:   # the cheap terms only; the target's energy is the recorded one
        out = mn._reported(kept_rows, reps, 'elj', cutoff, supercell_size, 1.0, None, None, device, energy_chunk)
        for r, i in zip(out, ri.tolist()):
            setattr(r, key, torch.tensor([float(f[i]) * float(kT)], dtype=torch.float32))
        n_evals = 0
    else:
        out = mn._reported(kept_rows, reps, key, cutoff, supercell_size, 1.0, predictor, exp6_kwargs, device,
                           energy_chunk)
        n_evals = len(out)
    del kept_rows
    if img_src is not None:   # an image is its state's crystal: the cheap energy agrees to float noise
        e_ = torch.tensor([float(torch.as_tensor(r.elj).reshape(-1)[0]) for r in out], dtype=torch.float64)
        rec['image_elj_max_diff'] = float((e_[len(net):] - e_[img_src]).abs().max())
    for j, (r, i) in enumerate(zip(out, ri.tolist())):
        r.minimum_id = torch.tensor([j])
        r.minimum_f = torch.tensor([float(f[i])], dtype=torch.float64)
        r.id_params = rx[j].to(torch.float32).reshape(1, -1)
        r.id_handedness = rh[j].reshape(1, -1).to(torch.float32)
        r.polish_status = torch.tensor([-1])
    q = sel[ri]
    extra = {'group_id': (traj['minimum_id'][q], 'the minimum the descent of this state ended at (-1: none)'),
             'start_index': (traj['start_index'][q], "the state's start (negative: a seed)"),
             'stage': (traj['stage'][q], 'the stage the state was evaluated in'),
             'step': (traj['step'][q], 'its step in that stage')}
    if molecule_images:
        extra['molecule_image'] = (rimg, "0: the state; k > 0: its image under the molecule's turn k - 1 "
                                         "(stream_search.molecule_turns), the same crystal")
    search = dict(search, band=dict(band_kT=float(band_kT), net_A=float(net_A), states_in=int(len(cond)),
                                    in_band=rec['in_band'], path_thinned=rec['path_thinned'], net=int(len(net)),
                                    bands=None if bands is None else [list(b_) for b_ in bands],
                                    energy_from_traj=bool(energy_from_traj), images=rec['images']))
    _set_aside(path)
    try:
        meta = write_basin_set(out, path, kT=float(kT), energy_attr=key, energy=energy, search=search,
                               identity=identity, kind='band', extra_columns=extra)
    except (NotImplementedError, NoRowWritten) as e:   # no folder: Z' > 1 / tied lattice, or every row refused
        return None, dict(rec, net=int(len(net)), reason=str(e)), n_evals
    counts_ = (meta.get('provenance') or {}).get('counts') if isinstance(meta, dict) else None
    return meta, dict(rec, path=path, net=int(len(net)), counts=counts_), n_evals


def load_stream_outputs(out_path, progress):
    """(rows, parts, base): a stream run's committed outputs -- the first ``base`` rows of ``out_path`` (the merged
    file, written at the end of a run), then the rows of the ``parts`` part files in ``<run>_parts/``, written one per
    polish group, truncated to the progress file's ``n_out`` -- the number of part files and ``base``. A progress file
    without ``parts`` (written before part files existed) vouches for ``n_out`` rows of ``out_path``; with no progress
    file, every row of ``out_path``; with neither file, nothing. Raises ValueError for a progress file a batch search
    wrote."""
    state = {}
    if os.path.exists(progress):
        with open(progress) as fh:
            state = json.load(fh)
        if state.get('mode') != 'stream':
            raise ValueError(f"{out_path} was written by a batch search; cfg:stream cannot resume it")
    if 'parts' in state:
        base, parts = int(state.get('base', 0)), int(state['parts'])
    else:
        base, parts = (int(state['n_out']) if state.get('n_out') is not None else None), 0
    rows = []
    if os.path.exists(out_path) and base != 0:
        rows = torch.load(out_path, weights_only=False)
        rows = rows if base is None else rows[:base]
    parts_dir = str(out_path)[:-3] + '_parts'
    for k in range(parts):
        rows.extend(torch.load(os.path.join(parts_dir, f'part_{k:06d}.pt'), weights_only=False))
    rows = committed_outputs(rows, state)
    return rows, parts, len(rows) if base is None else base


def _seed_starts(path, samples_to_optim, device, done, chunk: int = 256):
    """Seed starts: each row of the list saved at ``path`` (crystal rows, e.g. another search's output) whose
    molecule identifier, space group and Z' (``minima.row_key``) this search has, with its cell parameters and
    handedness put on this search's copy of that molecule (the first start with that key, oriented as a drawn start
    is), as start index -(j + 1) for row j. Rows already in the output (``done``) are left out. Raises ValueError
    when no row matches."""
    from mxtaltools.crystal_search.minima import row_key
    seeds = torch.load(path, weights_only=False)
    if not isinstance(seeds, list):
        seeds = seeds.batch_to_list() if hasattr(seeds, 'batch_to_list') else [seeds]
    tmpl = {}
    for r in samples_to_optim:
        tmpl.setdefault(row_key(r), r)
    use = [(j, s) for j, s in enumerate(seeds) if row_key(s) in tmpl]
    if not use:
        raise ValueError(f"cfg:stream.seeds: none of the {len(seeds)} rows of {path} has a molecule, space group and "
                         f"Z' of this search ({sorted(tmpl)})")
    out = []
    for c in range(0, len(use), chunk):
        part = use[c:c + chunk]
        b = collate_data_list([tmpl[row_key(s)].clone() for _, s in part]).to(device)
        b.aunit_handedness = torch.stack([s.aunit_handedness.reshape(-1) for _, s in part]).reshape(
            b.aunit_handedness.shape).to(b.aunit_handedness)
        b.set_cell_parameters(torch.stack([s.full_cell_parameters().reshape(-1) for _, s in part]).to(
            device, torch.float32), skip_box_analysis=False)
        b.orient_molecule(mode='standardized', target_handedness=b.aunit_handedness)
        out.extend((-(j + 1), r) for (j, _), r in zip(part, b.cpu().detach().batch_to_list()))
    print(f"cfg:stream.seeds: {len(use)} of {len(seeds)} rows have a molecule, space group and Z' of this search")
    return [(k, r) for k, r in out if k not in done]


def _cell_matrix(lengths, angles):
    """[3, 3] float64, columns a, b, c in Cartesian (a along x, b in the xy plane), from lengths (A) and angles
    (rad)."""
    import numpy as np
    a, b, c = lengths
    ca, cb, cg = np.cos(angles)
    sg = np.sin(angles[2])
    cz = np.sqrt(max(1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg, 0.0)) / sg
    return np.array([[a, b * cg, c * cb], [0.0, b * sg, c * (ca - cb * cg) / sg], [0.0, 0.0, c * cz]])


def drop_contact_clashes(rows, min_contact: float, chunk: int = 64) -> list:
    """The rows (crystal rows) whose closest intermolecular atom pair (``run_search.closest_intermolecular_contact``,
    ``chunk`` rows at a time) is at least ``min_contact`` A, in order; prints the number dropped. The caller counts
    them (``len(rows) - len(kept)``). A group can mix rows with different keys (a deferred row carries the polish's),
    so each chunk is measured on clones holding only the keys its rows share."""
    from mxtaltools.crystal_search.run_search import closest_intermolecular_contact
    keep = []
    for c in range(0, len(rows), chunk):
        part = rows[c:c + chunk]
        shared = set.intersection(*(set(r.keys()) for r in part))
        clones = []
        for r in part:
            r_ = r.clone()
            for k_ in set(r_.keys()) - shared:
                del r_[k_]
            clones.append(r_)
        closest = closest_intermolecular_contact(collate_data_list(clones))
        keep.extend(r for r, d in zip(part, closest.tolist()) if d >= min_contact)
    if len(keep) < len(rows):
        print(f"stream: dropped {len(rows) - len(keep)} of {len(rows)} rows with an intermolecular contact below "
              f"{min_contact} A")
    return keep


def contact_dimension(rows, cutoff: float, max_offsets: int = 200000) -> list:
    """Per crystal row: the dimension (0-3) of the lattice of translations its molecules' contact network reaches,
    or -1 when the network falls into more than one piece.

    The molecules are every unit's copy under the row's symmetry operators (``symmetry_operators``, fractional
    centres ``aunit_centroid``), with their periodic images. Two count as in contact when their centres are closer
    than ``cutoff`` + 2 x ``radius`` (the row's largest atom distance from a molecule's centre): no atom pair can be
    within ``cutoff`` otherwise, so the test over-counts contacts, and a result below 3 means that, under an energy cut
    off at ``cutoff``, no force acts across some gap of the crystal at all -- isolated layers (2), chains (1) or
    molecules (0), or pieces that interpenetrate without touching (-1). Following the contacts out from one molecule
    (breadth first), each contact that closes a loop adds the lattice translation it implies; the dimension is the rank
    of those translations, the dimensionality test used to find layered and chain materials in structure databases.
    A row whose offset grid would exceed ``max_offsets`` (a cell much thinner than the cutoff) is reported as 3."""
    import numpy as np
    out = []
    for r in rows:
        L = r.cell_lengths.reshape(-1).double().numpy()
        A = r.cell_angles.reshape(-1).double().numpy()
        T = _cell_matrix(L, A)
        R = float(cutoff) + 2 * float(r.radius.reshape(-1).max()) + 1e-3
        ops = np.asarray(r.symmetry_operators, dtype=float).reshape(-1, 4, 4)
        cent = r.aunit_centroid.reshape(-1, 3).double().numpy()
        f = np.concatenate([(cent @ op[:3, :3].T) + op[:3, 3] for op in ops]) % 1.0  # [M, 3]
        V = abs(np.linalg.det(T))
        h = np.array([V / np.linalg.norm(np.cross(T[:, (k + 1) % 3], T[:, (k + 2) % 3])) for k in range(3)])
        N = np.ceil(R / h).astype(int) + 1
        if np.prod(2 * N + 1) > max_offsets:
            out.append(3)
            continue
        grid = np.stack(np.meshgrid(*[np.arange(-n, n + 1) for n in N], indexing='ij'), -1).reshape(-1, 3)
        M = len(f)
        diff = f[None, :, None, :] - f[:, None, None, :] + grid[None, None]  # [i, j, n, 3]: f_j + n - f_i
        dist = np.linalg.norm(diff @ T.T, axis=-1)
        i_, j_, k_ = np.nonzero(dist < R)
        self_loop = (i_ == j_) & (np.abs(grid[k_]).sum(1) == 0)
        i_, j_, n_ = i_[~self_loop], j_[~self_loop], grid[k_[~self_loop]]
        pos = {0: np.zeros(3, dtype=np.int64)}
        queue, adj = [0], {}
        for a, b, n in zip(i_.tolist(), j_.tolist(), n_):
            adj.setdefault(a, []).append((b, n))
        while queue:
            a = queue.pop(0)
            for b, n in adj.get(a, []):
                if b not in pos:
                    pos[b] = pos[a] + n
                    queue.append(b)
        if len(pos) < M:
            out.append(-1)
            continue
        loops = np.array([pos[a] + n - pos[b] for a, b, n in zip(i_.tolist(), j_.tolist(), n_)])
        loops = loops[np.abs(loops).sum(1) > 0] if len(loops) else loops
        out.append(int(np.linalg.matrix_rank(loops.astype(float))) if len(loops) else 0)
    return out


def _converged(slots, i, eps):
    """check_convergence's per-row test on slot i's ring of smoothed parameters."""
    n = int(slots.nstep[i])
    if eps <= 0 or n < CONV_WINDOW:
        return False
    order = (torch.arange(CONV_WINDOW) + n) % CONV_WINDOW  # oldest first
    ring = slots.smooth[i, order]
    return float(ring.diff(dim=0).abs().mean()) < eps


def _bfgs_step(slots, ib, f, g, kT, tol, d, fmax=None, noise=None):
    """One bfgs-stage step for the slots ``ib`` [m] (long), whose trial points (``slots.X``) evaluated to loss ``f``
    [m] and gradient ``g`` [m, d]. A slot's first evaluation is its accepted point. Later trials are accepted on the
    Armijo test (c1 1e-4, and a strict decrease): the inverse Hessian estimate B gets the BFGS update (the first one
    preceded by the scaling s^T y / y^T y; skipped when s^T y <= 1e-10 |s| |y|), the trust factor doubles (up to
    ``minima.TRUST_RANGE[1]``) and the step fraction returns to 1; a rejected trial halves the trust (down to
    TRUST_RANGE[0]) and multiplies the step fraction by ``BFGS_SHRINK``, so a retry is a shorter step even where no
    cap binds. A slot with at least ``BFGS_MIN_UPDATES`` updates since B was last set and 0.5 g^T B g / kT < ``tol``
    at its accepted point is done (``slots.bdone``); after ``minima.POLISH_TRIES`` rejections in a row, B is reset to
    the identity, and after a second such run with no accepted trial between, the slot is done. Every other slot gets
    its next trial x + alpha * scale * (-B g): scale the largest <= 1 keeping each block within
    ``minima.POLISH_CAPS`` times its trust, alpha its step fraction.

    With ``fmax`` (kT / A) a slot is done instead when every component of its force in the FD identity metric's
    Angstrom-like coordinates, F = -A^-T g / kT (``minima.metric_factor``, the slot's molecule radius of gyration
    ``slots.rg``), is below ``fmax`` after ``BFGS_MIN_UPDATES`` updates (``slots.bconv``, also for a row
    that gave up this step, when its accepted point passes): the decrement trusts B, which is too small
    along the soft directions of a strongly anisotropic basin, so it ends rows far along the valley floor (MIPCAS
    eLJ, 2026-11-06: 99% of rows passed it, a median 0.36 A from their minimum). Z' = 1 only. With ``noise`` (kT) a
    trial whose E/kT is within ``noise`` of the accepted point's is accepted also on the gradient form of the Armijo
    test, g_t . s <= (1 - 2 delta) |g . s| with delta ``BFGS_HZ_DELTA`` (Hager and Zhang's approximate Wolfe
    conditions, 2005): the gradient stays accurate below the energy's float32 noise floor, where the energy test
    rejects every short step (the rejections shrink the step under the floor, and the row gives up far from its
    minimum)."""
    from mxtaltools.crystal_search.minima import POLISH_CAPS, POLISH_TRIES, TRUST_RANGE, blocks, metric_factor
    F64 = torch.float64
    x_t = slots.X[ib].detach().to('cpu', F64)
    f_t, g_t = f.detach().to('cpu', F64), g.detach().to('cpu', F64)
    first = ~slots.bhave[ib]
    s_ = x_t - slots.bx[ib]
    slope = (slots.bg[ib] * s_).sum(1)
    acc = first | (torch.isfinite(f_t) & (f_t <= slots.bf[ib] + 1e-4 * slope) & (f_t < slots.bf[ib]))
    if noise is not None:  # within the energy's noise, the gradient decides (approximate Wolfe, the Armijo half)
        near = torch.isfinite(f_t) & ((f_t - slots.bf[ib]).abs() <= float(noise) * kT) & (slope < 0)
        acc = acc | (near & torch.isfinite(g_t).all(1) & ((g_t * s_).sum(1) <= (1 - 2 * BFGS_HZ_DELTA) * slope.abs()))
    upd = acc & ~first
    if bool(upd.any()):
        r = ib[upd]
        sv, yv = s_[upd], g_t[upd] - slots.bg[r]
        sy = (sv * yv).sum(1)
        ok = sy > 1e-10 * sv.norm(dim=1) * yv.norm(dim=1)
        if bool(ok.any()):
            ro, so, yo, syo = r[ok], sv[ok], yv[ok], sy[ok]
            Bo = slots.B[ro]
            fresh = ~slots.bupd[ro]
            if bool(fresh.any()):
                gam = syo[fresh] / (yo[fresh] * yo[fresh]).sum(1)
                Bo[fresh] = gam[:, None, None] * torch.eye(d, dtype=F64)
            rho = 1.0 / syo
            L = torch.eye(d, dtype=F64) - rho[:, None, None] * torch.einsum('ni,nj->nij', so, yo)
            slots.B[ro] = L @ Bo @ L.transpose(1, 2) + rho[:, None, None] * torch.einsum('ni,nj->nij', so, so)
            slots.bupd[ro] = True
            slots.bnupd[ro] += 1
        slots.btrust[r] = (slots.btrust[r] * 2).clamp(max=TRUST_RANGE[1])
    ra = ib[acc]
    slots.bx[ra], slots.bf[ra], slots.bg[ra] = x_t[acc], f_t[acc], g_t[acc]
    slots.bhave[ra] = True
    slots.btries[ra] = 0
    slots.breset[ra] = False
    slots.balpha[ra] = 1.0
    rj = ib[~acc]
    slots.btrust[rj] = (slots.btrust[rj] / 2).clamp(min=TRUST_RANGE[0])
    slots.balpha[rj] *= BFGS_SHRINK
    slots.btries[rj] += 1
    run = rj[slots.btries[rj] >= POLISH_TRIES]
    give_up = run[slots.breset[run]]
    again = run[~slots.breset[run]]
    slots.bdone[give_up] = True
    slots.B[again] = torch.eye(d, dtype=F64)
    slots.bupd[again] = False
    slots.bnupd[again] = 0
    slots.breset[again] = True
    slots.btries[again] = 0
    slots.btrust[again] = 1.0
    slots.balpha[again] = 1.0
    gk = slots.bg[ib]
    if fmax is None:
        dec = 0.5 * torch.einsum('ni,nij,nj->n', gk, slots.B[ib], gk) / kT
        slots.bdone[ib[(dec < tol) & (slots.bnupd[ib] >= BFGS_MIN_UPDATES)]] = True
    else:
        if d != 12:
            raise NotImplementedError("bfgs stage fmax: Z' = 1 only")
        W = metric_factor(slots.bx[ib], slots.rg[ib])
        force = torch.linalg.solve(W, gk[..., None])[..., 0].abs().amax(1) / kT  # A^-T g = W^-1 g, in kT / A
        conv = ib[(force < float(fmax)) & (slots.bnupd[ib] >= BFGS_MIN_UPDATES)]  # a row that gave up passes too
        slots.bconv[conv] = True                                                  # if its accepted point does
        slots.bdone[conv] = True
    go = ib[~slots.bdone[ib]]
    if len(go):
        cap = torch.zeros(d, dtype=F64)
        for sl, c in zip(blocks(d), POLISH_CAPS):
            cap[sl] = c
        p = -torch.einsum('nij,nj->ni', slots.B[go], slots.bg[go])
        scale = (slots.btrust[go, None] * cap / p.abs().clamp_min(1e-300)).amin(1).clamp(max=1.0) * slots.balpha[go]
        slots.X[go] = (slots.bx[go] + scale[:, None] * p).to(slots.X)


def stream_search(config, samples_to_optim, device, out_path, progress, num_samples, lease, stop):
    """Run the streaming search (module docstring); returns the output list, also saved at ``out_path``."""
    from mxtaltools.crystal_search.run_search import check_minima_config
    from mxtaltools.crystal_search.utils import get_initial_state
    from mxtaltools.crystal_search import minima as mn

    scfg = check_stream_config(config)
    mcfg = check_minima_config(config)
    stages = [dict(st if isinstance(st, dict) else vars(st)) for st in config.opt]
    n_st = len(stages)
    if n_st > 8:
        raise ValueError("cfg:stream: at most 8 stages")
    key = str(stages[-1]['optim_target']).lower()  # the minima's target: emitted energies, polish, capture, cascade
    if scfg['stop_p'] is not None and len({mn.row_key(r) for r in samples_to_optim}) > 1:
        raise ValueError("cfg:stream.stop_p compares minima with the lowest one, so it needs one molecule, space group "
                         "and Z' per search")
    cutoff = float(stages[-1].get('cutoff') or 10)  # the polish's, and the emitted rows' re-analysis
    supercell = int(stages[-1].get('supercell_size', 10))
    cuts = [(float(st.get('cutoff') or 10), int(st.get('supercell_size', 10)), str(st['optim_target']).lower())
            for st in stages]  # a step's call groups: rows of stages sharing cutoff, supercell size and target
    predictors = {}  # an MLIP target's model, loaded once (utils.parse_opt_config: cfg:mace_predictor_path, ...)
    for st in stages:
        t_ = str(st['optim_target']).lower()
        if t_ in mn.MLIP_TARGETS and t_ not in predictors:
            from mxtaltools.crystal_search.utils import parse_opt_config
            predictors[t_] = parse_opt_config(dict(st), config, device, None)['predictor']
    is_bfgs = [str(st.get('optimizer_func', '')).lower() == 'bfgs' for st in stages]
    # options of the 'exp6' target (MolCrystalAnalysis.compute_exp6_energy, keys without the exp6_ prefix): one set
    # for the whole run, as the stages, the polish and the reported rows must score the same energy
    as_dict = lambda v: dict(v) if isinstance(v, dict) else (dict(vars(v)) if v is not None else {})  # noqa: E731
    exp6_sets = {repr(sorted(as_dict(st.get('exp6_kwargs')).items())) for st in stages
                 if str(st['optim_target']).lower() == 'exp6' or st.get('exp6_kwargs')}
    if len(exp6_sets) > 1:
        raise ValueError(f"cfg:opt: every exp6 stage (and any stage giving exp6_kwargs) must carry the same "
                         f"exp6_kwargs, got {sorted(exp6_sets)}")
    exp6_kw = next((as_dict(st.get('exp6_kwargs')) for st in stages if st.get('exp6_kwargs')), None)
    exp6_an = {f'exp6_{k}': v for k, v in (exp6_kw or {}).items()}  # as analyze takes them
    envelope = {} if mcfg is None or mcfg['lj_envelope'] is None else {'lj_envelope': float(mcfg['lj_envelope'])}
    stage_lr = lambda k: 0.0 if is_bfgs[k] else float(stages[k]['init_lr'])  # noqa: E731  (bfgs has no lr)
    captures = [k == n_st - 1 for k in range(n_st)]  # the last stage only (module docstring)
    endpoint = mcfg is not None and mcfg['polish'] == 'none'  # endpoints are the minima: no polish, no Hessians
    newton = mcfg is not None and not endpoint and         (mcfg['polish'] or ('bfgs' if key in mn.MLIP_TARGETS else 'newton')) == 'newton'
    polish_defer = scfg['polish_defer'] if scfg['polish_defer'] is not None else (POLISH_DEFER if newton else None)
    capture_d2 = None if mcfg is None else (float(mcfg['capture_A']) ** 2 if endpoint else float(mcfg['capture_d2']))
    tcfg = scfg['trajectories']  # cfg:stream.trajectories, or None
    traj_dir = str(out_path)[:-3] + '_traj_parts'
    traj_buf, traj_parts = [], [0]  # finished starts' kept states not yet written; part files written
    attempt = [time.time_ns(), 0]  # (this process, emission counter): the token of a start's attempt
    S = scfg['slots']
    # cfg:min_intermolecular_contact (Angstrom; None: off): an emitted row or seed whose closest intermolecular atom pair
    # is nearer is dropped before the polish, so it never enters the library, the outputs or the cascade's running
    # minimum (run_search.drop_contact_clashes is the batch search's; why there)
    min_contact = getattr(config, 'min_intermolecular_contact', None)

    # resume: the committed outputs (the merged file's first `base` rows, then the part files)
    parts_dir = str(out_path)[:-3] + '_parts'
    opt_outs, n_parts, base = [], [0], [0]
    if config.force_restart_run:
        if os.path.exists(str(out_path)[:-3] + '_traj.pt'):
            os.remove(str(out_path)[:-3] + '_traj.pt')
        for dir_ in (parts_dir, traj_dir):
            for f_ in (sorted(os.listdir(dir_)) if os.path.isdir(dir_) else []):
                if f_.startswith('part_') and f_.endswith('.pt'):  # this run name's own earlier parts
                    os.remove(os.path.join(dir_, f_))
    else:
        opt_outs, n_parts[0], base[0] = load_stream_outputs(out_path, progress)
    saved = [len(opt_outs)]  # rows already in the merged file or a part
    done = {int(r.start_index) for r in opt_outs if 'start_index' in r.keys()}
    library = mn.MinimaLibrary.from_rows(opt_outs, ball=endpoint) if mcfg is not None else None
    if os.path.isdir(traj_dir):  # a resumed run's trajectory parts: the next part continues their numbering
        traj_parts[0] = len([f_ for f_ in os.listdir(traj_dir) if f_.startswith('part_') and f_.endswith('.pt')])
    def final_energy(r):
        """A finished row's energy for the cascade's running minimum: with ``minima``, the enveloped E at the last
        stage's cutoff (``minimum_f`` x kT), as the stages evaluate; else the target compute."""
        if mcfg is not None and 'minimum_f' in r.keys() and math.isfinite(float(r.minimum_f)):
            return float(r.minimum_f) * float(mcfg['kT'])
        return float(getattr(r, key))

    running_min = {}  # per condition (minima.row_key): the lowest finished energy, the cascade's reference
    for r in opt_outs:
        if key in r.keys():
            k_ = mn.row_key(r)
            running_min[k_] = min(running_min.get(k_, math.inf), final_energy(r))
    effort = dict(stage_evals=[0] * n_st, polish_evals=0, final_evals=0, captured=0, cascaded=0, flat_dropped=0,
                  starts_disconnected=0, starts_redrawn=0, starts_kept_disconnected=0, quota_met=0, quota_dropped=0,
                  slot_steps=0, polish_deferred=0, seeds_skipped=0, contact_dropped=0, basin_set=None, wall_s=0.0,
                  time_s=dict(starts=0.0, emit=0.0, finish=0.0),  # the rest of wall_s is the descent
                  missing_mass=[], stopped=None, seed_missing_mass=[], seeds_stopped=None, trajectory_states=0,
                  band_set=None, band_evals=0)
    saturated = [False]  # cfg:stream.stop_p met: no new starts

    def timed(name):
        def wrap(fn):
            def run(*a, **k):
                t = time.time()
                try:
                    return fn(*a, **k)
                finally:
                    if torch.cuda.is_available() and str(device).startswith('cuda'):
                        torch.cuda.synchronize()
                    effort['time_s'][name] += time.time() - t
            return run
        return wrap

    def save(final=False):
        """Commit the outputs: the rows finished since the last save as the next part file (a save costs the new
        rows; rewriting the whole list each group grew with the run, 1.5 ms a row on qm9rc, 2026-10-31), then the
        progress file; with ``final``, the whole list as ``out_path`` and the part files removed."""
        lease.check()
        if tcfg is not None and traj_buf:
            os.makedirs(traj_dir, exist_ok=True)
            atomic_torch_save(list(traj_buf), os.path.join(traj_dir, f'part_{traj_parts[0]:06d}.pt'))
            traj_parts[0] += 1
            traj_buf.clear()
        if final:
            atomic_torch_save(opt_outs, out_path)
            n_old, n_parts[0], base[0], saved[0] = n_parts[0], 0, len(opt_outs), len(opt_outs)
        elif len(opt_outs) > saved[0]:
            os.makedirs(parts_dir, exist_ok=True)
            atomic_torch_save(opt_outs[saved[0]:], os.path.join(parts_dir, f'part_{n_parts[0]:06d}.pt'))
            n_parts[0] += 1
            saved[0] = len(opt_outs)
        atomic_json_dump({'mode': 'stream', 'cursor': len(opt_outs), 'batch_idx': -1, 'num_samples': num_samples,
                          'n_out': len(opt_outs), 'base': base[0], 'parts': n_parts[0]}, progress)
        if final:
            for k in range(n_old):
                f_ = os.path.join(parts_dir, f'part_{k:06d}.pt')
                if os.path.exists(f_):
                    os.remove(f_)
            if os.path.isdir(parts_dir) and not os.listdir(parts_dir):
                os.rmdir(parts_dir)

    cutoff0 = cuts[0][0]  # the first stage's cutoff: the one a start is first evaluated at
    # conditions: one template per (molecule, space group, Z') in a fixed order; start k is start j = k - c N of
    # condition c, N = cfg:num_samples at most per condition, drawn in blocks of M seeded by c * n_sub + the block
    tmpl_of = {}
    for r in samples_to_optim:
        tmpl_of.setdefault(mn.row_key(r), r)
    keys = sorted(tmpl_of, key=lambda k_: tuple(str(v) for v in k_))
    cidx = {k_: c for c, k_ in enumerate(keys)}
    C, N = len(keys), int(config.num_samples)
    M = max(1, min(S, N, scfg['quota'] or N))  # one condition without a quota: blocks of S, seeded by the block
    # index, as a batch search's batches; with a quota, blocks of the quota (a condition rarely needs many more)
    n_sub = -(-N // M)
    queue = [[] for _ in range(C)]  # drawn starts not yet in a slot: (k, row)
    next_sub = [0] * C  # a condition's next block to draw
    inflight = [0] * C  # its rows in slots
    waiting = [0] * C  # its rows awaiting the polish
    band_n = [0] * C  # its library minima within quota_band_kT of its lowest (with a quota)
    closed = [False] * C  # its quota met: no new starts, its rows in flight and unpolished rows dropped
    issuing, next_c = [], [0]  # conditions drawing starts now (at most cfg:stream.window), the next to admit
    window = scfg['window'] or C
    slot_c = [None] * S  # the condition of each slot's row
    cond_minima = [[] for _ in range(C)]  # library ids per condition
    for m_, k_ in enumerate(library.key if library is not None else []):
        if tuple(k_[:3]) in cidx:
            cond_minima[cidx[tuple(k_[:3])]].append(m_)

    def drawn(c, m, b0):
        """m starts of condition c, drawn as get_initial_state draws a batch with index b0, oriented."""
        batch = collate_data_list([tmpl_of[keys[c]].clone() for _ in range(m)]).to(device)
        batch = get_initial_state(config, batch, device, b0)
        batch.orient_molecule(mode='standardized', target_handedness=batch.aunit_handedness)
        return batch.cpu().detach().batch_to_list()

    @timed('starts')
    def draw(c, sb):
        """Block sb of condition c: its starts not already in the output, as (k, row). With ``connected_starts``,
        a start whose contact network at the first stage's cutoff is not 3-periodic (``contact_dimension``) is drawn
        again, at most ``MAX_REDRAWS`` times (seeded by the block and the attempt), then kept as last drawn."""
        lo, hi = sb * M, min((sb + 1) * M, N)
        todo = [j for j in range(lo, hi) if c * N + j not in done]
        if not todo:
            return []
        b0 = c * n_sub + sb
        rows = drawn(c, hi - lo, b0)
        if scfg['connected_starts']:
            bad = [j for j, dim in zip(todo, contact_dimension([rows[j - lo] for j in todo], cutoff0)) if dim != 3]
            effort['starts_disconnected'] += len(bad)
            for attempt in range(1, MAX_REDRAWS + 1):
                if not bad:
                    break
                new = drawn(c, len(bad), b0 + REDRAW_BLOCK * attempt)
                effort['starts_redrawn'] += len(bad)
                for j, r in zip(bad, new):
                    rows[j - lo] = r
                bad = [j for j, dim in zip(bad, contact_dimension(new, cutoff0)) if dim != 3]
            effort['starts_kept_disconnected'] += len(bad)
        return [(c * N + j, rows[j - lo]) for j in todo]

    seed_queue = []  # the endpoint mode's seeds, (k, row) in a random order: they go first, into the last stage

    def need(c):
        """Rows condition c may have outstanding (in slots or awaiting the polish): the minima it still needs for
        its quota, unbounded without one."""
        return math.inf if scfg['quota'] is None else scfg['quota'] - band_n[c]

    def next_start():
        """The next start (k, row), from the drawing conditions with fewer rows outstanding than they still need
        (``need``): the one with the fewest rows in slots, the earliest on a tie. When none may take one, the next
        condition is admitted, in order and at most ``window`` drawing at once; when none can be, the start goes to
        the drawing condition least over its need rather than leave a slot idle; None when no condition is drawing.
        Each pass returns, draws a block, retires a condition whose starts are all drawn, or admits one, and each of
        these happens finitely often. In the endpoint mode the seeds come first, as (k, row, last stage): each pass
        pops one, so they end too."""
        while seed_queue:
            k_, row_ = seed_queue.pop(0)
            c_ = cidx[mn.row_key(row_)]
            if closed[c_]:  # its quota met
                effort['seeds_skipped'] += 1
                continue
            inflight[c_] += 1
            return k_, row_, n_st - 1
        while True:
            ok = [t for t, c_ in enumerate(issuing) if inflight[c_] + waiting[c_] < need(c_)]
            if not ok:
                if len(issuing) < window and next_c[0] < C:
                    if not closed[next_c[0]]:
                        issuing.append(next_c[0])
                    next_c[0] += 1
                    continue
                if not issuing:
                    return None
                c = issuing[min(range(len(issuing)), key=lambda t: (
                    inflight[issuing[t]] + waiting[issuing[t]] - need(issuing[t]), t))]
            else:
                c = issuing[min(ok, key=lambda t: (inflight[issuing[t]], t))]
            if queue[c]:
                inflight[c] += 1
                return queue[c].pop(0)
            if next_sub[c] < n_sub:
                queue[c].extend(draw(c, next_sub[c]))
                next_sub[c] += 1
            else:
                issuing.remove(c)  # every start drawn: its rows in flight finish

    def quota_check(cs):
        """Close each condition of ``cs`` holding ``quota`` minima within ``quota_band_kT`` of its lowest."""
        if scfg['quota'] is None:
            return
        for c in sorted(set(cs)):
            if closed[c] or not cond_minima[c]:
                continue
            fs = [library.f[m_] for m_ in cond_minima[c]]
            band_n[c] = sum(f_ - min(fs) <= scfg['quota_band_kT'] for f_ in fs)
            if band_n[c] >= scfg['quota']:
                closed[c] = True
                effort['quota_met'] += 1
                queue[c].clear()
                if c in issuing:
                    issuing.remove(c)

    d = None
    slots = None
    pending = []  # emitted rows awaiting the polish
    groups_done = [0]  # random-start polish groups finished in this run
    energy_chunk = [16 if key in mn.MLIP_TARGETS else 256]  # finish_minima's rows per energy evaluation (and emit's
    # per re-analysis); halved on out-of-memory. An MLIP call holds far fewer rows (MACE-OFF24, MIPCAS: ~175 MB a row)

    def load(i, k, row, stage=0):
        slot_c[i] = cidx[mn.row_key(row)]
        slots.row[i] = row
        slots.start[i] = k
        slots.stage[i] = stage
        slots.steps_in[i] = 0
        slots.cap_id[i] = -1
        slots.rg[i] = mn.molecule_rg(row) if d == 12 else 1.0
        slots.tbuf[i] = []
        slots.begin_stage(i, row.full_cell_parameters().reshape(-1), stage_lr(stage))

    @timed('emit')
    def analysed(b):
        """The rows of a built, described batch re-analysed (the target's energy, lj and elj), in energy_chunk rows;
        with ``minima`` not analysed here (``finish_minima`` analyses every row it returns)."""
        rows_ = b.cpu().detach().batch_to_list()
        if mcfg is not None:
            return rows_
        out_ = []
        for c in range(0, len(rows_), energy_chunk[0]):
            bc = collate_data_list(rows_[c:c + energy_chunk[0]]).to(device)
            with torch.no_grad():
                bc.analyze(computes=list({'lj', 'elj', key}), cutoff=cutoff, rdf_cutoff=cutoff,
                           supercell_size=supercell, return_cluster=False, repulsion=1.0, surface_padding=0,
                           assign_outputs=True, elementwise=False, atomwise=True, bins=100,
                           predictor=predictors.get(key), **exp6_an)
            out_.extend(bc.cpu().detach().batch_to_list())
        return out_

    def emit_seeds(seeds):
        """Seed rows as emitted rows (no stage steps), described and analysed as ``emit`` does."""
        b = collate_data_list([r for _, r in seeds]).to(device)
        b.aunit_centroid = wrap_centroid(b.aunit_centroid)
        canonicalize_aunit(b)
        out = analysed(b)
        for r, (k, _) in zip(out, seeds):
            r.start_index = torch.tensor([k])
            r.stage_steps = torch.zeros(1, n_st, dtype=torch.long)
            r.capture_min = torch.tensor([-1])
        effort['final_evals'] += len(out)
        return out

    @timed('emit')
    def emit(idx):
        rows = [slots.row[i] for i in idx]
        b = collate_data_list(rows).to(device)
        x_out = slots.best_x[idx].clone()
        if endpoint:  # a bfgs row's accepted point, where the force test was taken (best_x may be a rejected trial)
            for j, i in enumerate(idx):
                if int(slots.stage[i]) == n_st - 1 and bool(slots.bhave[i]):
                    x_out[j] = slots.bx[i].to(x_out.dtype)
        b.set_cell_parameters(x_out.to(device), skip_box_analysis=False)
        b.aunit_centroid = wrap_centroid(b.aunit_centroid)
        canonicalize_aunit(b)
        out = analysed(b)
        for r, i in zip(out, idx):
            r.start_index = torch.tensor([int(slots.start[i])])
            r.stage_steps = slots.steps_in[i, :n_st].clone().reshape(1, n_st)
            if endpoint:  # finish_endpoints considers only a row whose bfgs stage ended on its own (force test or
                # giving up), not one cascaded or at the step cap
                r.stage_finished = torch.tensor([int(slots.stage[i]) == n_st - 1 and bool(slots.bdone[i])])
            if tcfg is not None:
                attempt[1] += 1
                att = (attempt[0], attempt[1])
                r.traj_attempt = torch.tensor([att], dtype=torch.long)  # the finish step's slide records carry it too
            if tcfg is not None and slots.tbuf[i]:
                hand_ = slots.row[i].aunit_handedness.reshape(-1).float()
                traj_buf.extend(dict(start=int(slots.start[i]), c=slot_c[i], hand=hand_, stage=st_, step=n_,
                                     x=x_, f=f_, g=g_, att=att) for st_, n_, x_, f_, g_ in slots.tbuf[i])
                effort['trajectory_states'] += len(slots.tbuf[i])
                slots.tbuf[i] = []
            if mcfg is not None:
                r.capture_min = torch.tensor([int(slots.cap_id[i])])
            slots.row[i] = None
            inflight[slot_c[i]] -= 1
            waiting[slot_c[i]] += 1
        effort['final_evals'] += len(out)
        pending.extend(out)

    def polish(group):
        """finish() a group of emitted rows; the rows it defers await the next group."""
        for r in group:
            waiting[cidx[mn.row_key(r)]] -= 1
        back = finish(group)
        for r in back:
            waiting[cidx[mn.row_key(r)]] += 1
        pending.extend(back)

    def refill():
        """Load the next starts into the empty slots; the number loaded."""
        n_ = 0
        for i in range(S):
            if slots.row[i] is None:
                s_ = next_start()
                if s_ is None:
                    break
                load(i, *s_)
                n_ += 1
        return n_

    @timed('finish')
    def finish(rows, seeds=False):
        """Polish and record a group; returns the rows the polish deferred (``polish_defer``; for seeds not under ``stop_p``)."""
        n_lib0 = len(library) if library is not None else 0
        back = []
        if min_contact is not None and rows:
            n_in = len(rows)
            rows = drop_contact_clashes(rows, float(min_contact))
            effort['contact_dropped'] += n_in - len(rows)
        if mcfg is not None and rows:
            n_lib = len(library)
            while True:  # on a CUDA out-of-memory error: undo this group's adds, halve the energy chunk, redo
                try:
                    if endpoint:
                        done_rows, eff = mn.finish_endpoints(rows, library, key, float(mcfg['kT']), cutoff=cutoff,
                                                             predictor=predictors.get(key), supercell_size=supercell,
                                                             lj_envelope=mcfg['lj_envelope'],
                                                             merge_d2=float(mcfg['merge_A']) ** 2, device=device,
                                                             energy_chunk=energy_chunk[0], exp6_kwargs=exp6_kw,
                                                             max_iter=int(mcfg['max_iter']), tol=float(mcfg['tol']),
                                                             check=bool(mcfg['check']))
                        break
                    done_rows, eff = mn.finish_minima(rows, library, key, float(mcfg['kT']), cutoff=cutoff,
                                                      predictor=predictors.get(key),
                                                      supercell_size=supercell, lj_envelope=mcfg['lj_envelope'],
                                                      max_iter=int(mcfg['max_iter']), tol=float(mcfg['tol']),
                                                      polish=mcfg['polish'],
                                                      merge_d2=float(mcfg['merge_d2']), device=device,
                                                      energy_chunk=energy_chunk[0], exp6_kwargs=exp6_kw,
                                                      capture_d2=float(mcfg['capture_d2']),
                                                      defer_after=None if seeds and scfg['stop_p'] is not None
                                                      else polish_defer)  # the seeds' stop rule counts whole groups
                    break
                except RuntimeError as e:
                    library.truncate(n_lib)
                    if not is_cuda_oom(e) or energy_chunk[0] == 1:
                        raise
                    energy_chunk[0] = max(1, energy_chunk[0] // 2)
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f"{config.run_name}: out of memory in the polish; {energy_chunk[0]} rows per evaluation")
            slides = eff.pop('slides', {})
            if tcfg is not None and slides:
                keep_slides(rows, slides)
            rows, back = done_rows, eff.pop('deferred', [])
            effort['polish_evals'] += mn.polish_evals(eff)
            effort['polish_deferred'] += len(back)
            effort['final_evals'] += len(rows)
        opt_outs.extend(rows)
        for r in rows:
            k_ = mn.row_key(r)
            running_min[k_] = min(running_min.get(k_, math.inf), final_energy(r))
        if library is not None:
            for m_ in range(n_lib0, len(library)):
                if tuple(library.key[m_][:3]) in cidx:
                    cond_minima[cidx[tuple(library.key[m_][:3])]].append(m_)
        quota_check(cidx[mn.row_key(r)] for r in rows if mn.row_key(r) in cidx)
        save()
        if endpoint and seed_queue and scfg['stop_p'] is not None:  # the seeds' own bound, as each group finishes
            mm = mn.missing_mass(opt_outs, library, scfg['stop_band_kT'], seeds=True)
            if mm['n']:
                effort['seed_missing_mass'].append(mm)
            if mm['p_hi'] < scfg['stop_p']:
                effort['seeds_stopped'] = dict(skipped=len(seed_queue), **mm)
                print(f"{config.run_name}: a new minimum within {scfg['stop_band_kT']} kT of the lowest is "
                      f"expected in under {scfg['stop_p']} of seeds ({mm}); {len(seed_queue)} seeds skipped")
                seed_queue.clear()
        seeds_busy = bool(seed_queue) or (slots is not None and any(int(slots.start[i]) < 0 for i in slots.occupied()))
        if scfg['stop_p'] is not None and not seeds and not seeds_busy:  # the seeds' own bound: the seed loop / groups
            mm = mn.missing_mass(opt_outs, library, scfg['stop_band_kT'])
            effort['missing_mass'].append(mm)
            if mm['p_hi'] < scfg['stop_p'] and not saturated[0]:
                saturated[0] = True
                effort['stopped'] = dict(reason='stop_p', wall_s=time.time() - t0, **mm)
                print(f"{config.run_name}: a new minimum within {scfg['stop_band_kT']} kT of the lowest is expected "
                      f"in under {scfg['stop_p']} of starts ({mm}); the rows in flight are dropped")
        return back

    t0 = time.time()
    if not os.path.exists(progress) or config.force_restart_run:
        save()
    if scfg['seeds'] is not None:  # seeds first, straight to the polish: their minima are in the library before any
        seeds = _seed_starts(scfg['seeds'], samples_to_optim, device, done)  # random start reaches it
        order = torch.randperm(len(seeds), generator=torch.Generator().manual_seed(int(config.opt_seed))).tolist()
        seeds = [seeds[i] for i in order]  # a random order: the seeds' missing-mass sample
        quota_check(range(C))  # a resumed run: conditions already at their quota take no seed either
    if scfg['seeds'] is not None and endpoint:  # no polish: seeds start in the last stage, before any random start
        seed_queue.extend(seeds)
        if scfg['stop_p'] is not None:  # a resumed run whose seeds had met their bound skips the rest
            mm = mn.missing_mass(opt_outs, library, scfg['stop_band_kT'], seeds=True)
            if mm['p_hi'] < scfg['stop_p']:
                effort['seeds_stopped'] = dict(skipped=len(seed_queue), **mm)
                seed_queue.clear()
    elif scfg['seeds'] is not None:
        for c in range(0, len(seeds), scfg['polish_chunk']):
            if scfg['stop_p'] is not None:  # checked before the group, so a resumed run skips seeds it had stopped
                mm = mn.missing_mass(opt_outs, library, scfg['stop_band_kT'], seeds=True)
                if mm['n']:
                    effort['seed_missing_mass'].append(mm)
                if mm['p_hi'] < scfg['stop_p']:
                    effort['seeds_stopped'] = dict(skipped=len(seeds) - c, **mm)
                    print(f"{config.run_name}: a new minimum within {scfg['stop_band_kT']} kT of the lowest is "
                          f"expected in under {scfg['stop_p']} of seeds ({mm}); {len(seeds) - c} seeds skipped")
                    break
            group = [s_ for s_ in seeds[c:c + scfg['polish_chunk']] if not closed[cidx[mn.row_key(s_[1])]]]
            effort['seeds_skipped'] += min(scfg['polish_chunk'], len(seeds) - c) - len(group)  # quota already met
            if not group:
                continue
            back = finish(emit_seeds(group), seeds=True)
            for r in back:  # deferred: polished with the random starts' groups (or at the end)
                waiting[cidx[mn.row_key(r)]] += 1
            pending.extend(back)
    quota_check(range(C))  # a resumed run: conditions already at their quota draw nothing
    first = next_start()
    if first is not None:
        d = int(first[1].full_cell_parameters().shape[-1])
        slots = _Slots(S, d, device)
        load(0, *first)
        for i in range(1, S):
            s_ = next_start()
            if s_ is None:
                break
            load(i, *s_)
    gstep, templates, tmpl = 0, None, None
    eval_chunk = {c[2]: S for c in cuts}  # rows per energy evaluation, per target; halved on a CUDA out-of-memory
    clean = 0  # steps since the last out-of-memory error                 error in that target's call (rows independent)
    stopping = False  # a stop request: no new starts; the loop ends when the slots in flight are done
    nz = (d - 6) // 6 if d is not None else 0

    def keep_slides(rows_in, slides):
        """cfg:stream.trajectories: the accepted steps of the saddle descents finish_endpoints ran (``slides``, per
        input row), as states of stage n_st (the finish step) of the row's start and attempt: every accepted step,
        its E/kT and gradient (identity description)."""
        for i, sl in slides.items():
            r = rows_in[i]
            if 'traj_attempt' not in r.keys() or not len(sl['f']):
                continue
            c = cidx[mn.row_key(r)]
            for k_, (x_, f_, g_) in enumerate(zip(sl['x'], sl['f'].tolist(), sl['g'])):
                traj_buf.append(dict(start=int(r.start_index), c=c, hand=sl['hand'].float(), stage=n_st, step=k_,
                                     x=x_.clone(), f=float(f_), g=g_.clone(),
                                     att=tuple(r.traj_attempt.reshape(-1).tolist())))
                effort['trajectory_states'] += 1

    def keep_states(idx, x, loss, grad):
        """cfg:stream.trajectories: record the evaluated states of the slots ``idx`` (parameters ``x``, loss ``loss`` in
        target units, its gradient ``grad`` with respect to the slot's parameters) of a stage without compression
        evaluated as the last stage is (target, cutoff and supercell size, so its E/kT is the minima's currency):
        every one, with E/kT and the gradient of E/kT; no distance check (the band set's net thins them once)."""
        kT_ = float(mcfg['kT'])
        f = loss.detach().double().cpu() / kT_
        x = x.detach().double().cpu()
        g = grad.detach().double().cpu() / kT_
        ok = torch.isfinite(f) & torch.isfinite(x).all(1)
        ok &= torch.tensor([not stages[int(slots.stage[i])].get('compression_factor')
                            and cuts[int(slots.stage[i])] == cuts[-1] for i in idx.tolist()])
        for k_ in torch.nonzero(ok).flatten().tolist():
            i = int(idx[k_])
            slots.tbuf[i].append((int(slots.stage[i]), int(slots.nstep[i]), x[k_].clone(), float(f[k_]),
                                  g[k_].clone()))

    def step_chunk(template, idx, cut):
        """One evaluation of the rows ``idx`` (built on ``template``) at ``cut`` (cutoff, supercell size, target):
        loss [n] (CPU), gradient [n, d], recorded parameters [n, d] (cleaned, centre unwrapped as
        gradient_descent_optimization records)."""
        target = cut[2]
        out_key = 'reduction_en' if target == 'reduce' else target
        computes = [target] if target in mn.MLIP_TARGETS else list({'lj', 'elj', out_key})
        cb = template.clone().detach()
        x = slots.X[idx].clone().requires_grad_(True)
        cb.set_cell_parameters(x, skip_box_analysis=True)
        cb.clean_cell_parameters(mode='hard', canonicalize_orientations=False)
        cb.aunit_centroid = wrap_centroid(x[:, 6:6 + 3 * nz])
        outputs, cluster = cb.analyze(computes=computes, cutoff=cut[0], rdf_cutoff=cut[0], supercell_size=cut[1],
                                      return_cluster=True, repulsion=1, surface_padding=0, std_orientation=True,
                                      margin=0, assign_outputs=True, elementwise=True, atomwise=False, bins=100,
                                      predictor=predictors.get(target), **exp6_an,
                                      **(envelope if target in ('lj', 'qlj', 'elj') else {}))
        loss = outputs[out_key].reshape(-1)
        cf = torch.tensor([float(stages[int(slots.stage[i])].get('compression_factor') or 0) for i in idx],
                          device=loss.device, dtype=loss.dtype)
        if bool((cf != 0).any()):  # compute_auxiliary_loss's pressure term, per row
            gate = torch.sigmoid((0.65 - cluster.packing_coeff.reshape(-1)) / 0.01)
            loss = loss + cluster.scale_lengths_to_aunit().sum(dim=1) * cf * gate
        loss.sum().backward()
        rec = cb.full_cell_parameters().detach().clone()
        rec[:, 6:6 + 3 * nz] = x.detach()[:, 6:6 + 3 * nz]
        return loss.detach().cpu(), x.grad.detach(), rec

    while slots is not None:
        occ = slots.occupied()
        if not occ:
            break
        with torch.no_grad():  # a flat cell (each angle in range, together near zero volume) has a cluster of
            c_ = slots.X[occ, 3:6].clamp(*ANGLE_RANGE).double().cos()  # gigabytes: drop the row before the step
            flat = [i for i, v in zip(occ, (1 - (c_ ** 2).sum(1) + 2 * c_.prod(1)).tolist()) if v < FLAT_VF]
        if flat:
            for i in flat:
                slots.row[i] = None
                inflight[slot_c[i]] -= 1
            effort['flat_dropped'] += len(flat)
            if not stopping and not saturated[0]:
                for i in flat:
                    s_ = next_start()
                    if s_ is not None:
                        load(i, *s_)
            templates = None
            continue
        if templates is None:  # rows grouped by their stage's (cutoff, supercell size), then chunked
            groups = {}
            for i in occ:
                groups.setdefault(cuts[int(slots.stage[i])], []).append(i)
            tmpl = torch.tensor([i for c in groups for i in groups[c]])
            templates = [(collate_data_list([slots.row[i] for i in g_[c:c + eval_chunk[cut[2]]]]).to(device),
                          torch.tensor(g_[c:c + eval_chunk[cut[2]]]), cut) for cut, g_ in groups.items()
                         for c in range(0, len(g_), eval_chunk[cut[2]])]
        effort['slot_steps'] += len(occ)  # occupied slots per step: occupancy = slot_steps / (global_steps x slots)
        parts, failed = [], None
        try:
            for t, i, cut in templates:
                failed, failed_rows = cut[2], (i, cut[0])
                parts.append(step_chunk(t, i, cut))
        except RuntimeError as e:  # nothing has been updated yet: the step is redone in smaller chunks
            if not is_cuda_oom(e) or eval_chunk[failed] == 1:
                raise
            eval_chunk[failed] = max(1, eval_chunk[failed] // 2)
            templates, clean, parts = None, 0, None
            gc.collect()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
            alloc, resv = torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30
            with torch.no_grad():  # the failed chunk's largest periodic cluster, in unit cells: the reach sphere's
                ix, cut0 = failed_rows  # volume over the cell's (as build_cluster's selection, for a cell small
                X_ = slots.X[ix].double().cpu()  # against the reach)
                c_ = X_[:, 3:6].clamp(*ANGLE_RANGE).cos()
                vol = X_[:, :3].prod(1) * (1 - (c_ ** 2).sum(1) + 2 * c_.prod(1)).clamp_min(0).sqrt()
                reach = torch.tensor([float(slots.row[j].radius.reshape(-1).max()) for j in ix.tolist()],
                                     dtype=torch.float64)
                cells = 4 / 3 * math.pi * (float(cut0) + 2 * reach) ** 3 / vol.clamp_min(1e-12)
                k = int(cells.argmax())
            print(f"{config.run_name}: out of memory; evaluating {eval_chunk[failed]} {failed} rows at a time (this "
                  f"process: {alloc:.2f} GiB allocated, {resv:.2f} GiB reserved; device: {free / 2**30:.2f} of "
                  f"{total / 2**30:.2f} GiB free; the chunk's largest cluster about {float(cells[k]):.0f} cells: "
                  f"lengths {[round(float(v), 2) for v in X_[k, :3]]} A, volume {float(vol[k]):.1f} A^3)")
            continue
        lc, g, rec = (torch.cat([p_[k] for p_ in parts]) for k in range(3))
        del parts
        clean += 1
        if clean >= REGROW_STEPS and any(v < S for v in eval_chunk.values()):  # a passing peak (e.g. after a
            eval_chunk = {t_: min(S, 2 * v) for t_, v in eval_chunk.items()}    # polish) must not halve the rest
            templates, clean = None, 0
        with torch.no_grad():
            rec_c = rec.cpu()
            better = lc < slots.best_loss[tmpl]
            slots.best_loss[tmpl] = torch.where(better, lc, slots.best_loss[tmpl])
            slots.best_x[tmpl[better]] = rec_c[better]
            slots.last_loss[tmpl] = lc
            slots.ema_num[tmpl] = (1 - EMA_ALPHA) * slots.ema_num[tmpl] + rec_c
            slots.ema_den[tmpl] = (1 - EMA_ALPHA) * slots.ema_den[tmpl] + 1
            ring_pos = slots.nstep[tmpl] % CONV_WINDOW
            slots.smooth[tmpl, ring_pos] = slots.ema_num[tmpl] / slots.ema_den[tmpl, None]
            if tcfg is not None:
                due = slots.nstep[tmpl] % tcfg['every'] == 0
                if bool(due.any()):
                    keep_states(tmpl[due], rec_c[due], lc[due], g[due.to(g.device)])
            bf_rows = torch.tensor([is_bfgs[int(st_)] for st_ in slots.stage[tmpl].tolist()], dtype=torch.bool)
            if bool(bf_rows.any()):
                _bfgs_step(slots, tmpl[bf_rows], lc[bf_rows], g[bf_rows.to(g.device)], float(mcfg['kT']),
                           float(stages[-1].get('convergence_eps', 1e-4)), d, fmax=stages[-1].get('fmax'),
                           noise=stages[-1].get('energy_noise'))
            rp, rpd = tmpl[~bf_rows], (~bf_rows).to(g.device)
            gr = g[rpd]
            sgn = gr * slots.prev[rp]
            ss = slots.step_size[rp]
            ss = torch.where(sgn > 0, ss * ETAS[1], torch.where(sgn < 0, ss * ETAS[0], ss)).clamp(*STEP_SIZES)
            gr = torch.where(sgn < 0, torch.zeros_like(gr), gr)
            slots.X[rp] -= gr.sign() * ss
            slots.step_size[rp], slots.prev[rp] = ss, gr
            slots.nstep[tmpl] += 1
            slots.steps_in[tmpl, slots.stage[tmpl]] += 1
            for s_, c_ in enumerate(torch.bincount(slots.stage[tmpl], minlength=n_st).tolist()):
                effort['stage_evals'][s_] += c_
        gstep += 1
        if gstep % scfg['check_every']:
            continue

        # stage ends, cascade, capture; then advance, emit and refill
        advance, out = [], []
        for i in tmpl.tolist():
            st = stages[int(slots.stage[i])]
            if int(slots.nstep[i]) >= int(st.get('max_num_steps', 500)) - 1 or \
                    (bool(slots.bdone[i]) if is_bfgs[int(slots.stage[i])] else
                     _converged(slots, i, float(st.get('convergence_eps', 1e-3)))):
                (out if int(slots.stage[i]) == n_st - 1 else advance).append(i)
                continue
            casc = [(int(a), float(m)) for a, m in (st.get('early_stop') or [])]
            kT = float(st.get('early_stop_kT', 1.0))
            ref = running_min.get(keys[slot_c[i]])  # this condition's lowest finished energy
            while ref is not None and int(slots.casc_k[i]) < len(casc) and \
                    int(slots.nstep[i]) > casc[int(slots.casc_k[i])][0]:
                now = float(slots.bf[i]) if is_bfgs[int(slots.stage[i])] and bool(slots.bhave[i]) else \
                    float(slots.last_loss[i])  # a bfgs row: its accepted point, not a rejected trial
                if now > ref + casc[int(slots.casc_k[i])][1] * kT:
                    out.append(i)
                    effort['cascaded'] += 1
                    break
                slots.casc_k[i] += 1
        if library is not None and len(library) and gstep % int(mcfg['capture_every']) == 0:
            gone = set(out) | set(advance)
            live = [k for k, i in enumerate(tmpl.tolist()) if i not in gone and captures[int(slots.stage[i])]]
            if live:
                sub = collate_data_list([slots.row[tmpl[k]] for k in live]).to(device)
                sub.set_cell_parameters(rec[live], skip_box_analysis=False)
                sub.aunit_centroid = wrap_centroid(sub.aunit_centroid)
                hid, hd2 = library.capture_query(sub, mn.batch_keys(sub))
                del sub
                for k, m, v in zip(live, hid.tolist(), hd2.tolist()):
                    if v < capture_d2:
                        i = int(tmpl[k])
                        slots.cap_id[i] = m
                        out.append(i)
                        effort['captured'] += 1
        for i in advance:  # next stage, in place, from this stage's best state
            slots.stage[i] += 1
            slots.begin_stage(i, slots.best_x[i], stage_lr(int(slots.stage[i])))
        if advance and len(set(cuts)) > 1:
            templates = None  # an advanced row may now belong to another cutoff group
        if out:
            emit(sorted(out))
            if not stopping and stop.reason() is not None:  # drain: no new starts, the slots in flight finish
                stopping = True
                print(f"{config.run_name}: stop requested ({stop.reason()}); finishing the rows in flight")
            if not stopping and not saturated[0]:
                for i in sorted(out):
                    s_ = next_start()
                    if s_ is not None:
                        load(i, *s_)
            templates = None
        while not saturated[0]:  # the first random-start group may be smaller: the library starts filling sooner
            chunk = scfg['polish_chunk'] if groups_done[0] else scfg['first_polish_chunk']
            if len(pending) < chunk:
                break
            group = pending[:chunk]
            del pending[:chunk]
            polish(group)
            groups_done[0] += 1
        if any(closed):  # a condition at its quota: its rows in slots and awaiting the polish are not finished
            gone = [i for i in slots.occupied() if closed[slot_c[i]]]
            keep = [r for r in pending if not closed[cidx[mn.row_key(r)]]]
            effort['quota_dropped'] += len(gone) + len(pending) - len(keep)
            for r in pending:
                if closed[cidx[mn.row_key(r)]]:
                    waiting[cidx[mn.row_key(r)]] -= 1
            pending[:] = keep
            for i in gone:
                slots.row[i] = None
                inflight[slot_c[i]] -= 1
            if gone:
                templates = None
        if not stopping and not saturated[0] and refill():  # slots a polish group freed: a condition's rows are
            templates = None  # no longer awaiting it, or a condition met its quota
        if saturated[0]:  # stop_p met: end now; rows in flight and emitted rows not yet polished are not finished
            effort['stopped']['dropped'] = len(slots.occupied()) + len(pending)
            pending.clear()
            break
    while pending:  # a deferred row returns with more of its max_iter used, so this ends
        group = pending[:]
        pending.clear()
        polish(group)
    save(final=True)
    if tcfg is not None:
        effort['trajectories'] = _merge_trajectories(traj_dir, str(out_path)[:-3] + '_traj.pt', opt_outs, keys, tcfg,
                                                     float(mcfg['kT']))
    effort.update(wall_s=time.time() - t0, global_steps=gstep, rows=len(opt_outs),
                  occupancy=effort['slot_steps'] / max(gstep * S, 1),
                  fd_merged=library.fd_merged if library is not None else 0)
    if mcfg is not None:
        table = mn.minimum_rows(opt_outs)
        atomic_torch_save(table, str(out_path)[:-3] + '_minima.pt')
        counts = dict(conditions=C, starts_per_condition=N, rows=len(opt_outs), minima=len(table),
                      stage_evals=effort['stage_evals'], polish_evals=effort['polish_evals'])
        if scfg['basin_set'] and table:
            effort['basin_set'] = _write_basins(table, str(out_path)[:-3] + '_basins', config, stages, mcfg, scfg,
                                                counts)
        if scfg['basin_set'] and tcfg is not None and len(library):
            traj = torch.load(str(out_path)[:-3] + '_traj.pt', weights_only=False)
            energy, search, identity = _basin_records(config, stages, mcfg, scfg, counts)
            _, effort['band_set'], effort['band_evals'] = write_band(
                traj, tmpl_of, str(out_path)[:-3] + '_band', library=library, kT=float(mcfg['kT']), key=key,
                band_kT=tcfg['band_kT'], net_A=tcfg['net_A'], energy=energy, search=search, identity=identity,
                device=device, predictor=predictors.get(key), cutoff=cutoff, supercell_size=supercell,
                energy_chunk=energy_chunk[0], exp6_kwargs=exp6_kw)
            print(f"{config.run_name}: band set {effort['band_set']}")
        per = {}
        for r in opt_outs:
            if mn.row_key(r) in cidx and int(r.start_index) >= 0:
                per[cidx[mn.row_key(r)]] = per.get(cidx[mn.row_key(r)], 0) + 1
        cond = []
        for c, k_ in enumerate(keys):
            fs = [library.f[m_] for m_ in cond_minima[c]]
            band = scfg['quota_band_kT'] if scfg['quota'] is not None else scfg['stop_band_kT']
            cond.append(dict(identifier=k_[0], sg=k_[1], z_prime=k_[2], starts_finished=per.get(c, 0),
                             minima=len(fs), band_kT=band,
                             band_minima=sum(f_ - min(fs) <= band for f_ in fs) if fs else 0,
                             lowest_f=min(fs) if fs else None, quota_met=bool(closed[c])))
        atomic_json_dump(cond, str(out_path)[:-3] + '_conditions.json')
    atomic_json_dump(effort, str(out_path)[:-3] + '_stream_effort.json')
    print(f"{config.run_name}: stream effort {json.dumps(effort)}")
    return opt_outs
