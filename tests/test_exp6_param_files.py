"""Fitted exp-6 parameter sets: register_parameter_set and JSON parameter files (exp6_ff.parameter_set).

1. A file holding the built-in 'fit' values gives the built-in energy, through the module and through analyze.
2. charge_scale multiplies the Coulomb term by its square and leaves the pair terms alone.
3. Changed values change the energy, so the file is the one evaluated.
4. Malformed sets are refused: wrong typing, missing or reordered types, a wrong element, a non-positive A.

CPU only.
"""
import json
from pathlib import Path

import pytest
import torch

from mxtaltools.analysis import exp6_ff as ff
from mxtaltools.dataset_utils.utils import collate_data_list

ACRIDINE = Path(__file__).resolve().parent / 'datasets' / 'mini_acridine.pt'
DROP = ['mace', 'mace_pot', 'mace_gas_pot', 'elj', 'lj', 'exp6', 'reduction_en', 'rdf', 'fingerprint', 'rdf_bins']


@pytest.fixture(scope='module')
def batch():
    if not ACRIDINE.exists():
        pytest.skip(f'{ACRIDINE} not present')
    rows = []
    for c in torch.load(ACRIDINE, weights_only=False):
        if int(c.sg_ind) == 14 and int(c.z_prime) == 1:
            c = c.clone()
            for k in DROP:
                if k in c.keys():
                    delattr(c, k)
            rows.append(c)
    return collate_data_list(rows[:2], max_z_prime=1)


def spec_of(name, **over):
    ps = ff.PARAMETER_SETS[name]
    s = dict(format=ff.PARAMETER_FILE_FORMAT, typing=name, h_shift=ps['h_shift'],
             types={k: list(v) for k, v in ps['types'].items()})
    s.update(over)
    return s


def write(tmp_path, spec, name='p.json'):
    p = tmp_path / name
    p.write_text(json.dumps(spec))
    return str(p)


@pytest.mark.parametrize('base', ['fit', 'w99'])
def test_a_file_of_the_builtin_values_gives_the_builtin_energy(batch, tmp_path, base):
    path = write(tmp_path, spec_of(base), f'{base}.json')
    want = ff.crystal_exp6_energy(batch, base, charges='mmff', form='exp6')
    got = ff.crystal_exp6_energy(batch, path, charges='mmff', form='exp6')
    assert torch.allclose(got, want, rtol=1e-6, atol=1e-5)
    via = batch.analyze(['exp6'], cutoff=10, exp6_params=path, exp6_charges='mmff')['exp6']
    assert torch.allclose(via, want, rtol=1e-5, atol=1e-4)


def test_charge_scale_scales_coulomb_by_its_square(batch):
    ff.register_parameter_set('test_scaled', spec_of('fit', charge_scale=0.5))
    _, base = ff.crystal_exp6_energy(batch, 'fit', charges='mmff', form='exp6', return_terms=True)
    _, half = ff.crystal_exp6_energy(batch, 'test_scaled', charges='mmff', form='exp6', return_terms=True)
    assert torch.allclose(half['coul'], 0.25 * base['coul'], rtol=1e-5, atol=1e-5)
    for k in ('rep', 'disp', 'tail'):
        assert torch.allclose(half[k], base[k], rtol=1e-6, atol=1e-6)


def test_changed_values_change_the_energy(batch, tmp_path):
    s = spec_of('fit')
    s['types']['C'][3] *= 1.2  # more carbon dispersion
    path = write(tmp_path, s, 'more_c6.json')
    a = ff.crystal_exp6_energy(batch, 'fit', charges=None, form='exp6')
    b = ff.crystal_exp6_energy(batch, path, charges=None, form='exp6')
    assert (b < a - 1.0).all()


@pytest.mark.parametrize('change', ['typing', 'missing', 'order', 'element', 'nonpositive'])
def test_malformed_sets_are_refused(change):
    s = spec_of('fit')
    if change == 'typing':
        s['typing'] = 'gaff'
    elif change == 'missing':
        s['types'].pop('HO')
    elif change == 'order':
        s['types'] = dict(reversed(list(s['types'].items())))
    elif change == 'element':
        s['types']['C'][0] = 7
    else:
        s['types']['N'][1] = 0.0
    with pytest.raises(ValueError):
        ff.register_parameter_set(f'bad_{change}', s)


def test_a_file_of_another_format_is_refused(tmp_path):
    path = write(tmp_path, spec_of('fit', format='other/1'), 'other.json')
    with pytest.raises(ValueError):
        ff.parameter_set(path)


def test_builtin_names_cannot_be_replaced():
    with pytest.raises(ValueError):
        ff.register_parameter_set('fit', spec_of('fit'))
