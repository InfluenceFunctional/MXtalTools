"""crystal_search.stream_search (the search config's stream block).

Pins: the config check refuses what the stream does not reproduce; the per-row convergence test is
check_convergence's without the quorum; a small two-stage stream on CPU relaxes every start once, through both
stages, with a minima library, and a resumed run finds nothing left to do; slots refill (more starts than slots);
seeds go first, straight to the polish; stop_p ends the random starts, and the seeds' own bound ends the seeds;
_bfgs_step converges on a quadratic, rejects a rise and always ends; a bfgs last stage leaves the polish less to do;
each stage runs at its own cutoff with the envelope; starts at known minima are captured in the last stage, not
in stage 1; a flat cell is dropped before its step; a slab start is drawn again.
CPU, eLJ, the test molecule of the refold tests.
"""
from types import SimpleNamespace

import pytest
import torch

import mxtaltools.crystal_search.run_search as rs
from mxtaltools.common.config_processing import dict2namespace
from mxtaltools.crystal_search import stream_search as ss
from mxtaltools.dataset_utils.utils import collate_data_list

from tests.test_fd_refold import _case, _rows, mol  # noqa: F401  (the fixture and row builders of the refold tests)

STAGE = dict(optim_target='elj', optimizer_func='rprop', centroid_boundary='wrap', init_lr=0.01, max_num_steps=10,
             convergence_eps=0.0, show_tqdm=False)


def _cfg(**over):
    c = dict(batch_size=4, init_sample_method='random', stream={'slots': 4}, opt=[dict(STAGE)])
    c.update(over)
    return SimpleNamespace(**c)


def test_config_check():
    assert ss.check_stream_config(SimpleNamespace(opt=[STAGE])) is None
    ok = ss.check_stream_config(_cfg())
    assert ok['slots'] == 4 and ok['polish_chunk'] == 1000 and ok['check_every'] == 5
    assert ss.check_stream_config(_cfg(stream={}))['slots'] == 4  # slots default to batch_size
    for over in [dict(coord_dir='/x'), dict(init_sample_method='data'), dict(stream={'slotz': 3}),
                 dict(opt=[dict(STAGE, optimizer_func='adam')]), dict(opt=[dict(STAGE, centroid_boundary='clamp')]),
                 dict(opt=[dict(STAGE, enforce_reduced=True)]), dict(opt=[dict(STAGE, convergence='grad')]),
                 dict(opt=[dict(STAGE, keep_lowest_fraction=0.5)]), dict(opt=[dict(STAGE, fd_refold=True)]),
                 dict(opt=[dict(STAGE, optim_target='lj', early_stop=[[2, 10.0]]), dict(STAGE)]),  # cascade units
                 dict(stream={'first_polish_chunk': -1})]:
        with pytest.raises(ValueError):
            ss.check_stream_config(_cfg(**over))
    assert ss.check_stream_config(_cfg(stream={'polish_chunk': 8}))['first_polish_chunk'] == 8  # default: the same
    bfgs = dict(STAGE, optimizer_func='bfgs', convergence_eps=1e-4)
    assert ss.check_stream_config(_cfg(opt=[dict(STAGE), bfgs], minima={'kT': 1.0})) is not None  # last stage only
    for over in [dict(opt=[dict(STAGE), bfgs]),  # no minima block: no kT for its decrement
                 dict(opt=[bfgs, dict(STAGE)], minima={'kT': 1.0}),  # not the last stage
                 dict(opt=[dict(STAGE), dict(bfgs, compression_factor=1.0)], minima={'kT': 1.0}),
                 dict(opt=[dict(STAGE), dict(bfgs, convergence_eps=0.0)], minima={'kT': 1.0}),
                 dict(opt=[{k: v for k, v in STAGE.items() if k != 'init_lr'}]),  # rprop needs its lr
                 dict(opt=[dict(STAGE, cutoff=1.0)], minima={'kT': 1.0})]:  # cutoff inside the 1 A envelope
        with pytest.raises(ValueError):
            ss.check_stream_config(_cfg(**over))


def _quadratic(x, xs, A):
    dx = (x.double() - xs)
    return 0.5 * torch.einsum('ni,ij,nj->n', dx, A, dx), dx @ A


def test_bfgs_step_converges_rejects_and_gives_up():
    """_bfgs_step on a quadratic: converges (done, at the minimum) from a start several caps away; a trial that does
    not decrease the loss leaves the accepted point unchanged and halves the trust; a row that never decreases is done
    after two runs of POLISH_TRIES rejections (the reset in between), so a bfgs row always leaves its stage."""
    from mxtaltools.crystal_search.minima import POLISH_TRIES
    torch.manual_seed(3)
    d = 12
    A = torch.diag(torch.logspace(0, 3, d, dtype=torch.float64))
    xs = torch.rand(2, d, dtype=torch.float64)
    slots = ss._Slots(2, d, 'cpu')
    ib = torch.arange(2)
    for i in range(2):
        slots.begin_stage(i, (xs[i] + 0.3).float(), 0.0)
    for it in range(400):
        f, g = _quadratic(slots.X[ib], xs, A)
        ss._bfgs_step(slots, ib, f, g, kT=1.0, tol=1e-10, d=d)
        if bool(slots.bdone.all()):
            break
    assert bool(slots.bdone.all()) and it < 399 and not bool(slots.breset.any())  # converged, not given up
    assert float((slots.bx - xs).abs().max()) < 1e-3 and bool((slots.bnupd >= ss.BFGS_MIN_UPDATES).all())
    one = ss._Slots(1, d, 'cpu')
    one.begin_stage(0, xs[0].float() + 0.3, 0.0)
    f, g = _quadratic(one.X[:1], xs[:1], A)
    ss._bfgs_step(one, torch.arange(1), f, g, kT=1.0, tol=1e-10, d=d)  # the first evaluation: accepted
    x_acc, t0 = one.bx.clone(), float(one.btrust[0])
    step1 = (one.X[0].double() - x_acc[0]).norm()
    ss._bfgs_step(one, torch.arange(1), f + 1.0, g, kT=1.0, tol=1e-10, d=d)  # a trial that rose
    assert torch.equal(one.bx, x_acc) and float(one.btrust[0]) == t0 / 2 and int(one.btries[0]) == 1
    step2 = (one.X[0].double() - x_acc[0]).norm()  # the retry is a shorter step, even where no cap binds
    assert 0 < float(step2) <= ss.BFGS_SHRINK * float(step1) * (1 + 1e-5)
    for _ in range(2 * POLISH_TRIES):
        if bool(one.bdone[0]):
            break
        ss._bfgs_step(one, torch.arange(1), f + 1.0, g, kT=1.0, tol=1e-10, d=d)
    assert bool(one.bdone[0]) and bool(one.breset[0])


def test_example_config_passes_the_checks():
    """configs/crystal_searches/minima_stream/mipcas_elj.yaml, the example of a streaming search with minima, and
    qm9rc_conditional.yaml beside it, of a conditional one (its cascade margins wider than its quota band)."""
    from pathlib import Path
    from mxtaltools.common.config_processing import load_yaml
    path = Path(rs.__file__).resolve().parents[2] / 'configs' / 'crystal_searches' / 'minima_stream' / 'mipcas_elj.yaml'
    cfg = dict2namespace(load_yaml(str(path)))
    s = ss.check_stream_config(cfg)
    assert s['slots'] == 250 and s['stop_p'] == 0.01 and s['stop_band_kT'] == 5.0
    m = rs.check_minima_config(cfg)
    assert m['capture_d2'] == 9.0 and m['kT'] > 0
    cfg = dict2namespace(load_yaml(str(path.with_name('qm9rc_conditional.yaml'))))  # the conditional example
    s = ss.check_stream_config(cfg)
    assert s['quota'] == 25 and s['quota_band_kT'] == 10.0 and s['window'] is None and s['polish_chunk'] == 100
    margins = [m_ for _, m_ in cfg.opt[1]['early_stop']]
    assert min(margins) * cfg.opt[1]['early_stop_kT'] / cfg.minima.kT > s['quota_band_kT']  # cascade wider than band


def test_per_row_convergence_matches_check_convergence():
    from mxtaltools.crystal_search.crystal_opt_utils import check_convergence
    torch.manual_seed(0)
    n, d, T = 3, 12, 80
    traj = torch.zeros(T, n, d)
    traj[:, 1] = torch.linspace(0, 1, T)[:, None]  # row 1 keeps moving
    traj[:, 2] = 0.001 * torch.randn(T, d)  # row 2 jitters slightly
    slots = ss._Slots(n, d, 'cpu')
    for t in range(T):
        x = traj[t]
        slots.ema_num = (1 - ss.EMA_ALPHA) * slots.ema_num + x
        slots.ema_den = (1 - ss.EMA_ALPHA) * slots.ema_den + 1
        slots.smooth[torch.arange(n), slots.nstep % ss.CONV_WINDOW] = slots.ema_num / slots.ema_den[:, None]
        slots.nstep += 1
    eps = 1e-3
    ref = check_convergence(traj, T, eps, None, None, active=torch.ones(n, dtype=torch.bool))  # quorum not reached
    assert [ss._converged(slots, i, eps) for i in range(n)] == ref.tolist() == [True, False, True]
    assert not ss._converged(slots, 0, 0.0)  # eps <= 0: never


def _placeholders(mol, n):
    _, p, h = _case('normal', n=n, seed=5)
    return _rows(mol, 2, p, h).batch_to_list()


def _run_cfg(tmp_path, n, force=True):
    return dict2namespace({
        'device': 'cpu', 'target_path': None, 'out_dir': str(tmp_path), 'run_name': 'streamtest',
        'force_restart_run': force, 'batch_size': 3, 'grow_batch_size': False, 'save_trajs': False,
        'num_samples': n, 'init_sample_method': 'random', 'init_reduced': True, 'init_target_cp': 'std',
        'opt_seed': 0, 'mol_seed': 0, 'dataset_path': None,
        'stream': {'slots': 3, 'check_every': 2, 'polish_chunk': 2},
        'minima': {'kT': 6.86, 'max_iter': 20},
        'opt': [dict(STAGE, compression_factor=1.0, max_num_steps=8),
                dict(STAGE, max_num_steps=6, early_stop=[[2, 1000.0]], early_stop_kT=6.86)]})


def test_stream_runs_every_start_once_and_resumes(mol, tmp_path, monkeypatch):
    n = 7  # more starts than slots: slots refill
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    out = rs.crystal_search(_run_cfg(tmp_path, n))
    assert sorted(int(r.start_index) for r in out) == list(range(n))
    for r in out:
        st = r.stage_steps.reshape(-1).tolist()
        assert st[0] >= 7 and st[1] >= 1  # stage 1 to its cap (convergence off), then stage 2
        assert 'minimum_id' in r.keys() and r.hessian.shape == (1, 12, 12)
    again = rs.crystal_search(_run_cfg(tmp_path, n, force=False))  # resume: nothing left
    assert len(again) == n
    assert sorted(int(r.start_index) for r in again) == list(range(n))


def test_seeds_go_first_straight_to_the_polish(mol, tmp_path, monkeypatch):
    """A first run's outputs as the seeds of a second: each seed is placed with its own cell parameters and
    handedness on the search's copy of its molecule, is polished once with a negative start index and no stage step,
    and the run writes one row per minimum with its hits."""
    n = 4
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    first = rs.crystal_search(_run_cfg(tmp_path / 'a', n))
    torch.save(first, tmp_path / 'seeds.pt')
    placed = ss._seed_starts(str(tmp_path / 'seeds.pt'), _placeholders(mol, n), 'cpu', done=set())
    assert [k for k, _ in placed] == [-1, -2, -3, -4]
    other = _placeholders(mol, 1)
    other[0].identifier = 'NOT_THIS_MOLECULE'
    with pytest.raises(ValueError):  # seeds are placed on the search's copy of their own molecule only
        ss._seed_starts(str(tmp_path / 'seeds.pt'), other, 'cpu', done=set())
    for (_, r), s in zip(placed, first):
        assert torch.allclose(r.full_cell_parameters(), s.full_cell_parameters(), atol=1e-5)
        assert torch.equal(r.aunit_handedness.reshape(-1), s.aunit_handedness.reshape(-1))
    cfg = _run_cfg(tmp_path / 'b', n)
    cfg.stream.seeds = str(tmp_path / 'seeds.pt')
    out = rs.crystal_search(cfg)
    assert sorted(int(r.start_index) for r in out) == list(range(-n, n))  # the n seeds and the n random starts
    for r in out:
        st = r.stage_steps.reshape(-1).tolist()
        assert st == [0, 0] if int(r.start_index) < 0 else st[0] >= 7
        assert 'minimum_id' in r.keys()
    table = torch.load(tmp_path / 'b' / 'streamtest_minima.pt', weights_only=False)
    assert sum(int(r.hits) + int(r.seed_hits) for r in table) == sum(1 for r in out if int(r.minimum_id) >= 0)



def test_a_clashing_row_is_dropped_before_the_polish(mol, tmp_path, monkeypatch):
    """cfg:min_intermolecular_contact on the stream: a seed crushed into interpenetrating molecules (an MLIP hole's
    geometry, as MACE-OFF24's on acridine) is dropped before the polish -- not in the outputs, not a minimum, counted
    in the effort file -- and the other seeds are polished as usual."""
    import json
    n = 4
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    first = rs.crystal_search(_run_cfg(tmp_path / 'a', n))
    seeds = [r.clone() for r in first] + [first[0].clone()]  # the last, start index -(n + 1), is crushed
    b = collate_data_list(seeds)
    x = b.full_cell_parameters().clone()
    x[-1, :3] = x[-1, :3] * 0.5
    b.set_cell_parameters(x, skip_box_analysis=False)
    closest = rs.closest_intermolecular_contact(b)
    assert float(closest[-1]) < 1.5 and bool((closest[:-1] >= 1.5).all()), closest
    torch.save(b.batch_to_list(), tmp_path / 'seeds.pt')
    cfg = _run_cfg(tmp_path / 'b', n)
    cfg.stream.seeds = str(tmp_path / 'seeds.pt')
    cfg.min_intermolecular_contact = 1.5
    out = rs.crystal_search(cfg)
    got = {int(r.start_index) for r in out}
    assert set(range(-n, 0)) <= got and -(n + 1) not in got  # every normal seed in, the crushed one out
    with open(tmp_path / 'b' / 'streamtest_stream_effort.json') as fh:
        # this test's descents are 14 steps, so a random start can also be emitted with an unrelaxed clash and dropped
        assert json.load(fh)['contact_dropped'] == 1 + sum(k not in got for k in range(n))
    assert all(float(d) >= 1.5 for d in rs.closest_intermolecular_contact(collate_data_list([r.clone() for r in out
                                                                                              if 'minimum_id' in r.keys()])))


def test_stop_p_skips_the_remaining_seeds(mol, tmp_path, monkeypatch):
    """With stop_p the seeds' own bound (missing_mass over the seeds) is checked before each seed group: once it is
    met the remaining seeds are skipped, the random starts run, and a resumed run skips those seeds too."""
    from mxtaltools.crystal_search import minima as mn
    n = 4
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    torch.save(rs.crystal_search(_run_cfg(tmp_path / 'a', n)), tmp_path / 'seeds.pt')
    real = mn.missing_mass

    def bound(rows, lib, band_kT, seeds=False):  # the seeds' bound is met once any seed is in; the starts' never
        mm = real(rows, lib, band_kT, seeds=seeds)
        return dict(mm, p_hi=0.0 if seeds and mm['n'] else float('inf'))

    monkeypatch.setattr(mn, 'missing_mass', bound)
    cfg = _run_cfg(tmp_path / 'b', n)
    cfg.stream.seeds = str(tmp_path / 'seeds.pt')
    cfg.stream.stop_p = 0.01
    out = rs.crystal_search(cfg)
    assert sum(int(r.start_index) < 0 for r in out) == 2  # one group of polish_chunk = 2 seeds
    assert sorted(int(r.start_index) for r in out if int(r.start_index) >= 0) == list(range(n))
    with open(tmp_path / 'b' / 'streamtest_stream_effort.json') as fh:
        import json
        assert json.load(fh)['seeds_stopped']['skipped'] == 2
    cfg.force_restart_run = False
    assert len(rs.crystal_search(cfg)) == len(out)  # resumed: the skipped seeds stay skipped


def test_a_bfgs_last_stage_hands_the_polish_converged_rows(mol, tmp_path, monkeypatch):
    """The same starts through rprop (40 steps) then rprop, and through rprop then bfgs, the last stage 100 steps at
    most either way: every start is relaxed once, bfgs rows leave their stage converged before the cap, and the polish
    has less left to do after bfgs."""
    import json
    n = 6
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    evals = {}
    for name, last in (('rprop', dict(STAGE, max_num_steps=100)),
                       ('bfgs', dict(STAGE, optimizer_func='bfgs', max_num_steps=100, convergence_eps=1e-4))):
        (tmp_path / name).mkdir()
        cfg = _run_cfg(tmp_path / name, n)
        cfg.opt = [dict(cfg.opt[0], max_num_steps=40), last]
        out = rs.crystal_search(cfg)
        assert sorted(int(r.start_index) for r in out) == list(range(n))
        assert all('minimum_id' in r.keys() for r in out)
        with open(tmp_path / name / 'streamtest_stream_effort.json') as fh:
            evals[name] = json.load(fh)['polish_evals']
        if name == 'bfgs':
            assert any(0 < int(r.stage_steps.reshape(-1)[1]) < 99 for r in out)  # left before the cap
    assert evals['bfgs'] < evals['rprop']


def test_each_stage_at_its_own_cutoff_with_the_envelope(mol, tmp_path, monkeypatch):
    """Every stage's evaluations use that stage's cutoff, and the minima block's lj_envelope in every stage."""
    from mxtaltools.dataset_utils.data_class_methods.crystal_analysis import MolCrystalAnalysis
    n = 3
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    seen = set()
    real = MolCrystalAnalysis.analyze

    def spy(self, *a, **k):
        if k.get('elementwise') and k.get('return_cluster'):  # the stream's step evaluations
            seen.add((float(k['cutoff']), k.get('lj_envelope')))
        return real(self, *a, **k)

    monkeypatch.setattr(MolCrystalAnalysis, 'analyze', spy)
    cfg = _run_cfg(tmp_path, n)
    cfg.opt = [dict(cfg.opt[0], cutoff=6), cfg.opt[1]]
    rs.crystal_search(cfg)
    assert seen == {(6.0, 1.0), (10.0, 1.0)}


def test_capture_is_in_the_last_stage(mol, tmp_path, monkeypatch):
    """Starts placed at minima the seeds put in the library are not captured in stage 1 (no compression, a tiny lr:
    they sit inside the ellipsoids throughout it) but in the last stage, and are reported as those minima."""
    import mxtaltools.crystal_search.utils as su
    n = 3
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    first = rs.crystal_search(_run_cfg(tmp_path / 'a', n))
    torch.save(first, tmp_path / 'seeds.pt')

    def at_minima(config, batch, device, b0):
        src = [first[(b0 * 3 + j) % len(first)] for j in range(batch.num_graphs)]
        batch.aunit_handedness = torch.stack([r.aunit_handedness.reshape(-1) for r in src]).reshape(
            batch.aunit_handedness.shape).to(batch.aunit_handedness)
        batch.set_cell_parameters(torch.stack([r.full_cell_parameters().reshape(-1) for r in src]).to(device),
                                  skip_box_analysis=False)
        return batch

    monkeypatch.setattr(su, 'get_initial_state', at_minima)
    cfg = _run_cfg(tmp_path / 'b', n)
    cfg.stream.seeds = str(tmp_path / 'seeds.pt')
    cfg.minima.capture_every = 2
    cfg.opt = [dict(cfg.opt[0], init_lr=1e-6, compression_factor=0.0), cfg.opt[1]]
    out = rs.crystal_search(cfg)
    starts = [r for r in out if int(r.start_index) >= 0]
    assert len(starts) == n
    for r in starts:
        st = r.stage_steps.reshape(-1).tolist()
        assert int(r.polish_status) == 0 and bool(r.recapture) and st[0] > 0 and st[1] > 0



def test_a_flat_cell_is_dropped_before_its_step(mol, tmp_path, monkeypatch):
    """A start whose angles are each in range but together nearly flat (volume / abc 0.008) is dropped before its
    first evaluation, counted in the effort file, and every other start is relaxed."""
    import json
    import math
    import mxtaltools.crystal_search.utils as su
    n = 4
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    real = su.get_initial_state

    def one_flat(config, batch, device, b0):
        batch = real(config, batch, device, b0)
        if b0 == 0:
            x = batch.full_cell_parameters().clone()
            x[0, 3:6] = torch.tensor([math.radians(v) for v in (52.9, 88.4, 36.0)], device=x.device)
            batch.set_cell_parameters(x, skip_box_analysis=False)
        return batch

    monkeypatch.setattr(su, 'get_initial_state', one_flat)
    out = rs.crystal_search(_run_cfg(tmp_path, n))
    assert sorted(int(r.start_index) for r in out) == [1, 2, 3]
    with open(tmp_path / 'streamtest_stream_effort.json') as fh:
        assert json.load(fh)['flat_dropped'] == 1



def _stretched(mol, n, axis_len):
    """n P-1 rows of the test molecule; row 0 with its b axis stretched to ``axis_len`` A (a slab of layers when
    that is far beyond cutoff + 2 radius)."""
    rows = _placeholders(mol, n)
    b = collate_data_list(rows)
    x = b.full_cell_parameters().clone()
    x[0, 1] = axis_len
    b.set_cell_parameters(x, skip_box_analysis=False)
    return b.batch_to_list()


def test_contact_dimension_flags_isolated_layers(mol):
    """A start whose b axis is far beyond cutoff + 2 radius is a slab (dimension below 3); the same start with a
    normal b, and a cutoff long enough to reach across the stretched one, are 3-periodic."""
    rows = _stretched(mol, 2, 120.0)
    r0 = float(rows[0].radius.reshape(-1).max())
    dims = ss.contact_dimension(rows, 10.0)
    assert dims[0] < 3 and dims[1] == 3
    assert ss.contact_dimension(rows[:1], 130.0 + 2 * r0) == [3]


def test_disconnected_starts_are_drawn_again(mol, tmp_path, monkeypatch):
    """A slab start is drawn again (here the redraw is ordinary) and relaxed; with connected_starts off it is kept."""
    import json
    import mxtaltools.crystal_search.utils as su
    n = 3
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    real = su.get_initial_state

    def slab_first(config, batch, device, b0):
        batch = real(config, batch, device, b0)
        if b0 == 0:  # the block's first draw: start 0 a slab; a redraw (block + REDRAW_BLOCK) is left alone
            x = batch.full_cell_parameters().clone()
            x[0, 1] = 120.0
            batch.set_cell_parameters(x, skip_box_analysis=False)
        return batch

    monkeypatch.setattr(su, 'get_initial_state', slab_first)
    for on in (True, False):
        (tmp_path / str(on)).mkdir()
        cfg = _run_cfg(tmp_path / str(on), n)
        cfg.stream.connected_starts = on
        out = rs.crystal_search(cfg)
        assert sorted(int(r.start_index) for r in out) == list(range(n))
        with open(tmp_path / str(on) / 'streamtest_stream_effort.json') as fh:
            eff = json.load(fh)
        if on:
            assert (eff['starts_disconnected'], eff['starts_redrawn'], eff['starts_kept_disconnected']) == (1, 1, 0)
            assert float(next(r for r in out if int(r.start_index) == 0).cell_lengths.reshape(-1)[1]) < 100
        else:
            assert eff['starts_disconnected'] == 0



def test_each_stage_is_evaluated_under_its_own_target(mol, tmp_path, monkeypatch):
    """Stage 1 under eLJ, the last stage under another energy (qlj): each stage's rows are evaluated with their own
    target (the qlj compute requested only for last-stage rows), and the minima are the last target's."""
    from mxtaltools.dataset_utils.data_class_methods.crystal_analysis import MolCrystalAnalysis
    n = 3
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    seen = []
    real = MolCrystalAnalysis.analyze

    def spy(self, *a, **k):
        if k.get('elementwise') and k.get('return_cluster'):  # the stream's step evaluations
            seen.append('qlj' in k['computes'])
        return real(self, *a, **k)

    monkeypatch.setattr(MolCrystalAnalysis, 'analyze', spy)
    cfg = _run_cfg(tmp_path, n)
    cfg.opt = [cfg.opt[0], dict(cfg.opt[1], optim_target='qlj', early_stop=None)]
    out = rs.crystal_search(cfg)
    assert sorted(int(r.start_index) for r in out) == list(range(n))
    assert True in seen and False in seen  # both targets evaluated
    assert all('minimum_id' in r.keys() for r in out)


def test_an_mlip_last_stage_runs_end_to_end(mol, tmp_path, monkeypatch):
    """eLJ stage 1, then a MACE bfgs stage and the MACE polish (model from cfg:mace_predictor_path): every start is
    relaxed and polished under MACE. Needs MACE_CHECKPOINT; CPU."""
    import os
    path = os.environ.get('MACE_CHECKPOINT')
    if not path:
        pytest.skip('set MACE_CHECKPOINT to a MACE checkpoint to run the MLIP stream test')
    n = 2
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    cfg = _run_cfg(tmp_path, n)
    cfg.mace_predictor_path = path
    cfg.minima = dict2namespace({'kT': 2.494, 'max_iter': 5})
    cfg.opt = [cfg.opt[0], dict(STAGE, optim_target='mace', optimizer_func='bfgs', max_num_steps=6,
                                convergence_eps=2e-3, cutoff=6)]
    out = rs.crystal_search(cfg)
    assert sorted(int(r.start_index) for r in out) == list(range(n))
    assert all('mace' in r.keys() and torch.isfinite(r.minimum_f).all() for r in out)


def test_stop_p_draws_no_new_starts(mol, tmp_path, monkeypatch):
    """Once the missing-mass bound is below stop_p the run ends at once: no start is drawn after, and the rows in
    flight are dropped (counted in the effort file)."""
    from mxtaltools.crystal_search import minima as mn
    n = 12
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    monkeypatch.setattr(mn, 'missing_mass', lambda rows, lib, band_kT: dict(n=len(rows), f1=0, p_hi=0.0))
    cfg = _run_cfg(tmp_path, n)
    cfg.stream.stop_p = 0.01
    cfg.stream.polish_defer = 100  # above max_iter: no deferral, so a group finishes all its rows
    out = rs.crystal_search(cfg)
    assert len(out) == 2  # the first finished group (polish_chunk 2) set the stop; nothing else was finished
    with open(tmp_path / 'streamtest_stream_effort.json') as fh:
        import json
        stopped = json.load(fh)['stopped']
        assert stopped['reason'] == 'stop_p' and stopped['dropped'] >= 1
    cfg.stream.first_polish_chunk = 1  # a smaller first group: the stop is checked after one row
    assert len(rs.crystal_search(cfg)) == 1
    cfg.stream.first_polish_chunk = None
    two_groups = _placeholders(mol, 4)
    for r, sg in zip(two_groups, (1, 2, 1, 2)):
        r.sg_ind = torch.tensor([sg])
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: two_groups)
    with pytest.raises(ValueError, match='one molecule, space group'):  # the band needs one lowest minimum
        rs.crystal_search(cfg)
    with pytest.raises(ValueError):
        cfg.minima = None
        ss.check_stream_config(cfg)


def test_out_of_memory_halves_the_chunk_and_retries(mol, tmp_path, monkeypatch):
    """One CUDA out-of-memory error in a descent step and one in the polish: the stream halves its evaluation chunk
    (or the polish's energy chunk, after undoing the group's library adds) and finishes every start once."""
    from mxtaltools.crystal_search import minima as mn
    from mxtaltools.dataset_utils.data_classes import MolCrystalData
    n = 5
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    real_analyze, real_finish = MolCrystalData.analyze, mn.finish_minima
    calls = dict(step=0, finish=0)

    def analyze(self, *a, **k):
        if k.get('return_cluster') and self.num_graphs > 1 and calls['step'] == 0:
            calls['step'] += 1
            raise RuntimeError('CUDA out of memory. Tried to allocate 2.00 GiB')
        return real_analyze(self, *a, **k)

    def finish(*a, **k):
        calls['finish'] += 1
        if calls['finish'] == 1:
            assert k['energy_chunk'] == 256
            raise RuntimeError('CUDA out of memory. Tried to allocate 2.00 GiB')
        assert k['energy_chunk'] == 128
        return real_finish(*a, **k)

    monkeypatch.setattr(MolCrystalData, 'analyze', analyze)
    monkeypatch.setattr(mn, 'finish_minima', finish)
    out = rs.crystal_search(_run_cfg(tmp_path, n))
    assert calls['step'] == 1 and calls['finish'] >= 2
    assert sorted(int(r.start_index) for r in out) == list(range(n))


def _two_conditions(mol, n):
    """n placeholders of the test molecule as condition 'A' and n as condition 'B' (two identifiers)."""
    rows = _placeholders(mol, 2 * n)
    for r in rows[n:]:
        r.identifier = 'B'
    for r in rows[:n]:
        r.identifier = 'A'
    return rows


def test_conditions_draw_their_own_starts_in_a_window(mol, tmp_path, monkeypatch):
    """Two conditions, cfg:num_samples starts each: start k is start k - c N of condition c (conditions in identifier
    order), every start runs once, and with window 1 condition B draws nothing until A has drawn all its starts. The
    run writes one record per condition."""
    import json
    n = 3
    monkeypatch.setattr(rs, 'init_samples_to_optim',
                        lambda config, target=None, num_samples=None: _two_conditions(mol, n))
    cfg = _run_cfg(tmp_path, n)
    cfg.stream.window = 1
    out = rs.crystal_search(cfg)
    assert sorted(int(r.start_index) for r in out) == list(range(2 * n))
    assert all(str(r.identifier) == ('A' if int(r.start_index) < n else 'B') for r in out)
    with open(tmp_path / 'streamtest_conditions.json') as fh:
        cond = json.load(fh)
    assert [(c['identifier'], c['starts_finished']) for c in cond] == [('A', n), ('B', n)]
    assert all(c['minima'] >= 1 and not c['quota_met'] for c in cond)


def test_the_cascade_reads_each_conditions_own_lowest(mol, tmp_path, monkeypatch):
    """A cascade that retires every row once a reference exists (margin -1e9 kT), twice as many starts per condition
    as slots: A's later rows are retired by A's first ones, but B's first rows, run after A's have finished, are not
    retired by A's energies -- they run the last stage to its cap until B has a finished row."""
    n = 6
    monkeypatch.setattr(rs, 'init_samples_to_optim',
                        lambda config, target=None, num_samples=None: _two_conditions(mol, n))
    cfg = _run_cfg(tmp_path, n)
    cfg.stream.window = 1
    cfg.opt[1]['early_stop'] = [[2, -1e9]]
    out = rs.crystal_search(cfg)
    last = {k: [int(r.stage_steps.reshape(-1)[1]) for r in out if str(r.identifier) == k] for k in 'AB'}
    cap = int(cfg.opt[1]['max_num_steps']) - 1
    assert max(last['A']) >= cap and max(last['B']) >= cap  # each condition's first rows ran uncascaded
    assert min(last['A'] + last['B']) < cap  # and the cascade did retire later rows


def test_a_condition_stops_at_its_quota(mol, tmp_path, monkeypatch):
    """quota 1 with a wide band: a condition closes at its first minimum; its remaining starts are not drawn and its
    rows in flight are dropped (counted), the other condition runs on; the record says which met it."""
    import json
    n = 6
    monkeypatch.setattr(rs, 'init_samples_to_optim',
                        lambda config, target=None, num_samples=None: _two_conditions(mol, n))
    cfg = _run_cfg(tmp_path, n)
    cfg.stream.quota, cfg.stream.quota_band_kT, cfg.stream.polish_chunk = 1, 1e9, 1
    out = rs.crystal_search(cfg)
    with open(tmp_path / 'streamtest_conditions.json') as fh:
        cond = json.load(fh)
    with open(tmp_path / 'streamtest_stream_effort.json') as fh:
        eff = json.load(fh)
    met = [c for c in cond if c['quota_met']]
    assert met and eff['quota_met'] == len(met)
    assert all(c['starts_finished'] < n for c in met)  # stopped short of its budget
    assert len(out) < 2 * n
    with pytest.raises(ValueError):
        ss.check_stream_config(_cfg(stream={'quota': 1}))  # no minima block
    with pytest.raises(ValueError):
        ss.check_stream_config(_cfg(stream={'quota': 1, 'stop_p': 0.1}, minima={'kT': 1.0}))
    with pytest.raises(ValueError):
        ss.check_stream_config(_cfg(stream={'window': 0}))


def test_rows_awaiting_the_polish_do_not_stall_the_run(mol, tmp_path, monkeypatch):
    """A condition takes no more starts than the minima it still needs while its rows await the polish, unless a slot
    would otherwise sit idle; with a polish group larger than the run (nothing is polished until the slots empty),
    each condition still either meets its quota or runs all its starts."""
    import json
    n = 6
    monkeypatch.setattr(rs, 'init_samples_to_optim',
                        lambda config, target=None, num_samples=None: _two_conditions(mol, n))
    cfg = _run_cfg(tmp_path, n)
    cfg.stream.quota, cfg.stream.quota_band_kT, cfg.stream.polish_chunk = 3, 1e9, 1000
    rs.crystal_search(cfg)
    with open(tmp_path / 'streamtest_conditions.json') as fh:
        cond = json.load(fh)
    assert all(c['quota_met'] or c['starts_finished'] == n for c in cond)
    assert all(c['starts_finished'] >= 3 for c in cond)


def test_a_deferred_polish_finishes_every_start(mol, tmp_path, monkeypatch):
    """polish_defer 1: a group's polish stops after one iteration and its unconverged rows await the next group, in
    groups mixing them with new rows; every start still finishes once, with a polish status, some at a minimum, and no
    output carries the deferral state. (Deferral re-describes a row between calls, so its path, and which rows converge
    within max_iter, can differ from an undeferred polish: on this case 1, 4 and 1 of 5 at polish_defer 20, 8, 1.)"""
    import json
    from mxtaltools.crystal_search import minima as mn
    n = 5
    monkeypatch.setattr(rs, 'init_samples_to_optim',
                        lambda config, target=None, num_samples=None: _placeholders(mol, n))
    cfg = _run_cfg(tmp_path, n)
    cfg.stream.polish_defer = 1
    out = rs.crystal_search(cfg)
    assert sorted(int(r.start_index) for r in out) == list(range(n))
    with open(tmp_path / 'streamtest_stream_effort.json') as fh:
        assert json.load(fh)['polish_deferred'] > 0
    assert not any(a in r.keys() for r in out for a in ('polish_iters', 'polish_mu', 'polish_trust'))
    assert all(int(r.polish_status) in mn.POLISH_STATUS for r in out) and any(int(r.minimum_id) >= 0 for r in out)
    with pytest.raises(ValueError):
        ss.check_stream_config(_cfg(stream={'polish_defer': 0}))


def test_committed_outputs_are_the_merged_file_then_the_parts(tmp_path):
    """load_stream_outputs: the merged file's first `base` rows, then the counted part files, truncated to n_out; a
    part beyond the count (written before a crash, its progress not) is not read; a progress file from before part
    files vouches for n_out rows of the merged file; no progress file, the whole merged file; a batch search's
    progress file raises."""
    import json
    out, prog, parts = tmp_path / 'r.pt', tmp_path / 'r_progress.json', tmp_path / 'r_parts'
    parts.mkdir()
    torch.save([0, 1, 2, 3], out)
    torch.save([4, 5], parts / 'part_000000.pt')
    torch.save([6], parts / 'part_000001.pt')
    torch.save([7, 8], parts / 'part_000002.pt')  # orphan: not in the progress file's count

    def state(**k):
        prog.write_text(json.dumps(dict(mode='stream', **k)))
    state(n_out=6, base=3, parts=2)
    assert ss.load_stream_outputs(str(out), str(prog)) == ([0, 1, 2, 4, 5, 6], 2, 3)
    state(n_out=5, base=3, parts=2)
    assert ss.load_stream_outputs(str(out), str(prog))[0] == [0, 1, 2, 4, 5]
    state(n_out=2, base=0, parts=1)
    assert ss.load_stream_outputs(str(out), str(prog)) == ([4, 5], 1, 0)
    state(n_out=3)  # before part files
    assert ss.load_stream_outputs(str(out), str(prog)) == ([0, 1, 2], 0, 3)
    prog.unlink()
    assert ss.load_stream_outputs(str(out), str(prog)) == ([0, 1, 2, 3], 0, 4)
    prog.write_text(json.dumps(dict(mode='batch', n_out=1)))
    with pytest.raises(ValueError):
        ss.load_stream_outputs(str(out), str(prog))


def test_seeds_alone_become_a_basin_set(mol, tmp_path, monkeypatch):
    """An earlier two-condition run's outputs as seeds of a run with no random start (num_samples 0) and basin_set:
    every seed is polished once (negative start indices only), and the minima are written as a basin set whose
    header names the energy, the search and the identity rules, readable by basin_set.read_basin_set; a second
    write moves the first folder aside."""
    import os
    from mxtaltools.crystal_search.basin_set import read_basin_set
    n = 3
    monkeypatch.setattr(rs, 'init_samples_to_optim',
                        lambda config, target=None, num_samples=None: _two_conditions(mol, n))
    (tmp_path / 'a').mkdir()
    first = rs.crystal_search(_run_cfg(tmp_path / 'a', n))
    torch.save(first, tmp_path / 'seeds.pt')
    cfg = _run_cfg(tmp_path, 0)
    cfg.stream.seeds, cfg.stream.basin_set = str(tmp_path / 'seeds.pt'), True
    out = rs.crystal_search(cfg)
    assert sorted(int(r.start_index) for r in out) == list(range(-2 * n, 0))
    table = torch.load(tmp_path / 'streamtest_minima.pt', weights_only=False)
    ds, header = read_basin_set(str(tmp_path / 'streamtest_basins'))
    assert len(ds) + sum(header['counts']['refused'].values()) == len(table) > 0
    assert header['energy']['target'] == 'elj' and header['energy']['per'] == 'asymmetric_unit'
    assert header['search']['kT'] == 6.86 and header['identity']['merge_d2'] == 1.0
    assert {str(i) for i in ds.identifier} <= {'A', 'B'}
    rs.crystal_search(cfg)  # again: the earlier set is moved aside, not overwritten
    assert os.path.isdir(tmp_path / 'streamtest_basins') and os.path.isdir(tmp_path / 'streamtest_basins_superseded_0')
    with pytest.raises(ValueError):
        ss.check_stream_config(_cfg(stream={'basin_set': True}))  # no minima block


def test_seeds_of_a_condition_at_its_quota_are_skipped(mol, tmp_path, monkeypatch):
    """quota 1, seeds one per group: once a condition has its minimum, its remaining seeds are not polished."""
    import json
    n = 4
    monkeypatch.setattr(rs, 'init_samples_to_optim',
                        lambda config, target=None, num_samples=None: _two_conditions(mol, n))
    (tmp_path / 'a').mkdir()
    torch.save(rs.crystal_search(_run_cfg(tmp_path / 'a', n)), tmp_path / 'seeds.pt')
    cfg = _run_cfg(tmp_path, 0)
    cfg.stream.seeds = str(tmp_path / 'seeds.pt')
    cfg.stream.quota, cfg.stream.quota_band_kT, cfg.stream.polish_chunk = 1, 1e9, 1
    out = rs.crystal_search(cfg)
    with open(tmp_path / 'streamtest_stream_effort.json') as fh:
        eff = json.load(fh)
    assert eff['seeds_skipped'] > 0 and len(out) + eff['seeds_skipped'] == 2 * n


def test_exp6_options_reach_every_evaluation(mol, tmp_path, monkeypatch):
    """An exp6 last stage with exp6_kwargs (a fitted parameter file, no charges): every analyze call that scores
    'exp6' -- the stage steps, the polish and the reported rows -- receives those options, and each minimum's energy
    is the file's energy at its parameters. Stages carrying different exp6_kwargs are refused."""
    import json
    from mxtaltools.analysis import exp6_ff as ff
    from mxtaltools.crystal_search import minima as mn
    from mxtaltools.dataset_utils.data_class_methods.crystal_analysis import MolCrystalAnalysis
    spec = dict(format=ff.PARAMETER_FILE_FORMAT, typing='fit', h_shift=0.0,
                types={k: list(v) for k, v in ff.PARAMETER_SETS['fit']['types'].items()})
    spec['types']['C'][3] *= 1.3
    path = str(tmp_path / 'fitted.json')
    with open(path, 'w') as fh:
        json.dump(spec, fh)
    kw = {'params': path, 'charges': None, 'envelope': None}   # a sharp cutoff, named (search_exp6_envelope)
    n = 3
    monkeypatch.setattr(rs, 'init_samples_to_optim', lambda config, target=None, num_samples=None: _placeholders(mol, n))
    seen = []
    real = MolCrystalAnalysis.analyze

    def spy(self, *a, **k):
        if 'exp6' in (k.get('computes') or (a[0] if a else [])):
            seen.append((k.get('exp6_params'), k.get('exp6_charges', 'absent')))
        return real(self, *a, **k)

    monkeypatch.setattr(MolCrystalAnalysis, 'analyze', spy)
    cfg = _run_cfg(tmp_path, n)
    cfg.minima = dict2namespace({'kT': 2.494, 'max_iter': 10, 'tol': 1e-3})
    cfg.opt = [cfg.opt[0], dict(STAGE, optim_target='exp6', max_num_steps=6, exp6_kwargs=kw)]
    out = rs.crystal_search(cfg)
    assert sorted(int(r.start_index) for r in out) == list(range(n))
    assert seen and all(s == (path, None) for s in seen), set(seen)
    rows = [r for r in out if 'minimum_f' in r.keys() and torch.isfinite(r.minimum_f).all()]
    assert rows
    e = mn.StageEnergy(rows, 'exp6', 2.494, exp6_kwargs=kw).f(
        torch.stack([r.full_cell_parameters().reshape(-1) for r in rows]).float(), list(range(len(rows))))
    assert torch.allclose(e, torch.cat([r.minimum_f.reshape(-1) for r in rows]).double(), atol=1e-3)

    bad = _run_cfg(tmp_path, n)
    bad.opt = [dict(bad.opt[0], optim_target="exp6", exp6_kwargs=kw),
               dict(STAGE, optim_target="exp6", exp6_kwargs=dict(kw, params='fit'))]
    with pytest.raises(ValueError):
        rs.crystal_search(bad)


def test_exp6_band_records_name_the_parameter_set():
    """A band or basin set of an exp6 search records kJ/mol per molecule, no LJ envelope, and the parameter set and
    charges (model_id and exp6_kwargs), so a consumer can tell two fitted sets apart."""
    kw = {'params': 'some/dir/tuned.json', 'charges': 'mmff'}
    config = SimpleNamespace(run_name='r', out_dir='o')
    mcfg = dict(lj_envelope=1.0, polish='none', merge_A=0.2, capture_A=0.2)
    scfg = dict(seeds=None, quota=None, quota_band_kT=10.0, stop_p=None, stop_band_kT=5.0)
    energy, _, _ = ss._basin_records(config, [dict(STAGE, optim_target='exp6', exp6_kwargs=kw)], mcfg, scfg, {})
    assert energy['units'] == 'kJ/mol' and energy['per'] == 'molecule'
    assert energy['model_id'] == 'exp6:some/dir/tuned.json:mmff' and energy['exp6_kwargs'] == kw
    assert energy['analyze']['lj_envelope_A'] is None
    elj, _, _ = ss._basin_records(config, [dict(STAGE)], mcfg, scfg, {})
    assert elj['model_id'] == 'elj:lj_coeff=1' and elj['analyze']['lj_envelope_A'] == 1.0
