"""A band set (training prior anchors) from one model's search trajectories: `stream_search.write_band` on
<model>_search_traj.pt, the states within --band_kT of the lowest minimum, thinned along each descent and then by a
ball net of radius --net_A A within each descent group, each at its recorded energy (``energy_from_traj``: no MLIP
evaluation; an MLIP has no envelope, so a state's recorded E/kT times kT is its energy), and each state again as its
image under the molecule's own C2 (``molecule_images``; owner 2026-11-25: augment explicitly; --no_images leaves them
out): the same crystal, a second FD point.

    python band.py MODEL [--data DIR] [--band_kT 10] [--net_A 0.1] [--no_images] [--count] [--device cpu]
                         [--starts N] [--out DIR]

DIR holds the run's outputs (default models.OUT on the cluster; the dev box copy is
D:/crystal_datasets/acridine/campaigns/acr_mlip_nov19); the model's conformer is read from DIR/../.. (models.DATA).
Writes DIR/<MODEL>_band_<band_kT>kT_<net_A>A/ and a .json record beside it; --count prints the record (states in the
band, after the path thinning, in the net) and writes nothing. The template is the search's own: its config
(configs/<MODEL>_search.yaml) on the model's conformer, one row per condition (utils.init_samples_to_optim), and the
minima library is <MODEL>_search_minima.pt.
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('model', choices=list(M.MODELS))
    ap.add_argument('--data', default=M.OUT)
    ap.add_argument('--band_kT', type=float, default=10.0)
    ap.add_argument('--net_A', type=float, default=0.1)
    ap.add_argument('--count', action='store_true')
    ap.add_argument('--no_images', action='store_true')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--starts', type=int, default=None, help='a test: the states of the first N starts only')
    ap.add_argument('--out', default=None, help='the band folder (default DIR/<tag>)')
    a = ap.parse_args(argv)
    from mxtaltools.crystal_search import minima as mn
    from mxtaltools.crystal_search import run_search
    from mxtaltools.crystal_search.run_search import check_minima_config
    from mxtaltools.crystal_search.stream_search import _basin_records, check_stream_config, write_band
    from mxtaltools.crystal_search.utils import init_samples_to_optim

    run = f'{a.model}_search'
    m = M.MODELS[a.model]
    cfg = yaml.safe_load(open(os.path.join(M.HERE, 'configs', run + '.yaml')))
    cfg['mol_path'] = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(a.data))), m['mol'])
    cfg['out_dir'] = a.data
    path_key = 'mace_predictor_path' if m['kind'] == 'mace' else 'uma_predictor_path'
    if not os.path.exists(cfg[path_key]) and m['local']:   # the dev box: the model's local copy (its size names it)
        cfg[path_key] = m['local']
    seeds = cfg['stream']['seeds']
    cfg['stream']['seeds'] = None   # the config check opens the seed file; the band needs only its name (search.seeds)
    config = run_search.dict2namespace(cfg)
    templates = {}
    for r in init_samples_to_optim(config, num_samples=1):
        templates.setdefault(mn.row_key(r), r)
    traj = torch.load(os.path.join(a.data, run + '_traj.pt'), weights_only=False)
    traj['handedness'] = traj['handedness'].float()
    if a.starts is not None:
        first = torch.unique(traj['start_index'])[:a.starts]
        keep = torch.isin(traj['start_index'], first)
        n = len(traj['f_kT'])
        traj = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == (n,) else v) for k, v in traj.items()}
    minima = torch.load(os.path.join(a.data, run + '_minima.pt'), weights_only=False)
    library = SimpleNamespace(key=[mn.row_key(r) for r in minima], f=[float(r.minimum_f) for r in minima])
    scfg, mcfg = check_stream_config(config), check_minima_config(config)
    stages = cfg['opt']
    key = str(stages[-1]['optim_target']).lower()
    energy, search, identity = _basin_records(config, stages, mcfg, scfg, dict(minima=len(minima)))
    search['seeds'] = seeds
    tag = f'{a.model}_band_{a.band_kT:g}kT_{a.net_A:g}A' + ('' if a.no_images else '_c2')
    path = a.out or os.path.join(a.data, tag)
    t0 = time.time()
    _, rec, evals = write_band(traj, templates, path, library=library, kT=float(traj['kT']), key=key,
                               band_kT=a.band_kT, net_A=a.net_A, energy=energy, search=search, identity=identity,
                               device=a.device, predictor=None, cutoff=float(stages[-1].get('cutoff') or 10),
                               supercell_size=int(stages[-1].get('supercell_size', 10)), energy_from_traj=True,
                               count_only=a.count, molecule_images=not a.no_images)
    rec = dict(rec, model=a.model, band_kT=a.band_kT, net_A=a.net_A, mlip_evals=evals, wall_s=round(time.time() - t0, 1))
    print(json.dumps(rec, indent=1, default=str), flush=True)
    if not a.count:
        with open(path + '.json.tmp', 'w') as fh:
            json.dump(rec, fh, indent=1, default=str)
        os.replace(path + '.json.tmp', path + '.json')
    return rec


if __name__ == '__main__':
    main()
