"""The prior's rows from one task's <run>_slim.pt, by greedy bottom-up net (owner 2026-12-04): every recorded descent
state in the packing window and within --band_kT of its condition's lowest minimum, thinned along each descent at
--net_A, then kept in ascending energy unless within --net_A A (FD identity metric) of a state already kept in the
same descent group (stream_search.write_band with bands=None; the same steps as the band step, with no budget). No
crystal is built and nothing is re-scored: each row's energy is the search's own (E/kT x kT; on the exp6 route the
search and the GFN trainer evaluate the same function, sharp cutoff, same parameter set).

    python net_from_slim.py SLIM.pt OUT_DIR [--net_A 0.2] [--band_kT 10] [--packing 0.55 0.95]

writes OUT_DIR/<run>_net.pt (written atomically; a task whose file exists is skipped), a dict, format 'net_rows/1':
  keys          [(identifier, space group, Z')] per condition (the slim's order)
  condition     int32 [n] into keys
  x             float32 [n, 12] the state in the identity description (crystal_fd canonical form: reduced cell,
                folded pose), handedness ``hand`` int8 [n]
  E             float32 [n] energy in the search's units (exp6: kJ/mol per molecule), f_kT float32 [n] = E / kT
  E_min         float32 [n] the condition's lowest library minimum (same units)
  group         int32 [n] the minimum the state's descent ended at (-1: none)
  start_index, stage, step   int32 [n] where in the search the state was recorded
  molecules     the slim's molecules (identifier, smiles, pos, z: the frame the search used)
  settings, record, energy, search, identity, kT, mxt_commit_search
Coarser nets (larger r, lower band_kT) can be cut from this file later; a finer one needs the slim.
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'pool8_nov09'))
FORMAT = 'net_rows/1'


def main(argv=None):
    from band_from_slim import FORMAT_IN, packing_of, subset, templates_of
    from mxtaltools.crystal_search.stream_search import write_band
    ap = argparse.ArgumentParser()
    ap.add_argument('slim')
    ap.add_argument('out_dir')
    ap.add_argument('--net_A', type=float, default=0.2)
    ap.add_argument('--band_kT', type=float, default=10.0)
    ap.add_argument('--packing', type=float, nargs=2, default=(0.55, 0.95))
    a = ap.parse_args(argv)
    run = os.path.basename(a.slim)[:-len('_slim.pt')]
    out = os.path.join(a.out_dir, f'{run}_net.pt')
    if os.path.exists(out):
        print(f'{run}: done before ({out})')
        return 0
    t0 = time.time()
    slim = torch.load(a.slim, weights_only=False)
    if slim.get('format') != FORMAT_IN:
        raise ValueError(f"{a.slim}: format {slim.get('format')!r}, not {FORMAT_IN}")
    keys = [tuple(k) for k in slim['keys']]
    last = slim['config']['opt'][-1]
    templates = templates_of(slim)
    traj = dict(slim['traj'])
    traj['keys'] = keys
    traj['handedness'] = traj['handedness'].float()
    pc = packing_of(traj, keys, templates)
    keep = (pc >= a.packing[0]) & (pc <= a.packing[1])
    mn_ = slim['minima']
    from types import SimpleNamespace
    library = SimpleNamespace(key=[keys[int(c)] for c in mn_['condition'].tolist()], f=mn_['minimum_f'].tolist())
    lows = {}
    for k, f in zip(library.key, library.f):
        lows[k] = min(lows.get(k, float('inf')), f)
    sub = subset(traj, keep)
    net = {}
    _, rec, _ = write_band(sub, templates, None, library=library, kT=float(slim['kT']), key=str(last['optim_target']),
                           band_kT=a.band_kT, net_A=a.net_A, energy=slim['energy'], search=slim['search'],
                           identity=slim['identity'], count_only=True, net_out=net)
    kT = float(slim['kT'])
    if net:
        idx = net['traj_index']
        cond = net['condition']
        rows = dict(condition=cond, x=net['x'], hand=net['hand'], f_kT=net['f_kT'], E=net['f_kT'] * kT,
                    E_min=torch.tensor([lows[keys[int(c)]] * kT for c in cond.tolist()], dtype=torch.float32),
                    group=net['group'], start_index=sub['start_index'][idx].to(torch.int32),
                    stage=sub['stage'][idx].to(torch.int32), step=sub['step'][idx].to(torch.int32))
    else:
        rows = dict(condition=torch.zeros(0, dtype=torch.int32), x=torch.zeros(0, 12), hand=torch.zeros(0, dtype=torch.int8),
                    f_kT=torch.zeros(0), E=torch.zeros(0), E_min=torch.zeros(0), group=torch.zeros(0, dtype=torch.int32),
                    start_index=torch.zeros(0, dtype=torch.int32), stage=torch.zeros(0, dtype=torch.int32),
                    step=torch.zeros(0, dtype=torch.int32))
    rec = dict(rec, states_all=int(len(traj['f_kT'])), states_in_window=int(keep.sum()), wall_s=round(time.time() - t0, 1))
    res = dict(format=FORMAT, keys=keys, molecules=slim['molecules'], kT=kT, energy=slim['energy'],
               search=slim['search'], identity=slim['identity'], mxt_commit_search=slim.get('mxt_commit'),
               settings=dict(net_A=a.net_A, band_kT=a.band_kT, packing=list(a.packing), slim=os.path.abspath(a.slim)),
               record=rec, **rows)
    os.makedirs(a.out_dir, exist_ok=True)
    torch.save(res, out + '.tmp')
    os.replace(out + '.tmp', out)
    n = len(rows['E'])
    print(f"{run}: {rec['states_all']:,} states, {rec['states_in_window']:,} in the packing window, "
          f"{rec.get('in_band', 0):,} in band, {rec.get('path_thinned', 0):,} path-thinned, net {n:,} "
          f"({n / max(len(keys), 1):.0f} per condition); {rec['wall_s']} s", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
