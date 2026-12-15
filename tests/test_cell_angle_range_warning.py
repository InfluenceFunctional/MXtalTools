"""A crystal built with a cell angle outside clean_cell_parameters' bound warns (CellAngleRangeWarning): the clean
would clip the angle and every relaxation or search step would evaluate a sheared crystal (Day benchmark, 2026-12-15:
P1 cells at beta 158 and 5 degrees relaxed into other packings, +21 and +37 kJ/mol). In-range cells and batches do not
warn."""
import math
import warnings

import pytest
import torch

from mxtaltools.dataset_utils.data_class_methods.crystal_ops import (CLEAN_ANGLE_PAD, CellAngleRangeWarning,
                                                                    angles_outside_clean_range)
from mxtaltools.dataset_utils.data_classes import MolCrystalData, MolData
from mxtaltools.dataset_utils.utils import collate_data_list



def _crystal(angles_deg):
    mol = MolData(z=torch.tensor([8, 1, 1]), pos=torch.tensor([[0., 0., 0.], [0.96, 0., 0.], [-0.24, 0.93, 0.]]),
                  x=torch.zeros(3, 1), do_mol_analysis=True)
    return MolCrystalData(molecule=mol, sg_ind=1, cell_lengths=torch.tensor([6., 7., 8.]),
                          cell_angles=torch.tensor(angles_deg) * math.pi / 180, aunit_centroid=torch.rand(3),
                          aunit_orientation=torch.tensor([0.1, 0.2, 0.3]), aunit_handedness=torch.ones(1),
                          identifier='probe')


def test_bound_is_the_clean_bound():
    a = torch.tensor([[90., 144.0, 90.], [90., 36.0, 90.], [90., 144.1, 90.], [35.9, 90., 90.]]) * math.pi / 180
    assert angles_outside_clean_range(a).tolist() == [False, False, True, True]
    assert CLEAN_ANGLE_PAD == 0.6


@pytest.mark.parametrize('angles', [[90., 158.2, 90.], [90., 5.1, 90.], [152., 28.4, 126.6]])
def test_out_of_range_cell_warns(angles):
    with pytest.warns(CellAngleRangeWarning, match='probe'):
        _crystal(angles)


def test_in_range_cell_and_batch_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter('error', CellAngleRangeWarning)
        rows = [_crystal([90., 100., 90.]), _crystal([60., 120., 75.])]
        collate_data_list(rows)
