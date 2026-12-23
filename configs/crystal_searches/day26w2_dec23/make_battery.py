"""
day26w2_dec23: the second wave of day26_dec21 (owner, 2026-12-23), the same searches on new training molecules.

This file is day26_dec21/make_battery.py with this wave's folder, run names, seeds and data paths; the design rules,
the search settings and the exp-6 parameter file (day26_dec21/tuned_v2.json) are wave 1's.

    python make_battery.py design.json [--dry_run]
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = 'day26w2_dec23'
_spec = importlib.util.spec_from_file_location('day26_dec21_make_battery', HERE.parent / 'day26_dec21' / 'make_battery.py')
wave1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wave1)

wave1.PARAMS = str(wave1.HERE / 'tuned_v2.json')   # absolute, so it stays wave 1's file
wave1.HERE = HERE
wave1.SEED = 20261223
wave1.SEED_BASE = 5_000_000_000_000                # above wave 1 (3e12 + 169 x 1e10 + 1,040 x 5e6 < 4.7e12)
wave1.DATA = f'/scratch/mk8347/data/crystal_datasets/conditional/{NAME}'
wave1.MOL_PATH = wave1.DATA + '/mols/day26_mols_chunk{k}.pt'
_task_cfg = wave1.task_cfg


def task_cfg(sg, k, **kw):
    cfg = _task_cfg(sg, k, **kw)
    cfg['run_name'] = f'day26w2sg{sg}_c{k}'
    return cfg


wave1.task_cfg = task_cfg

if __name__ == '__main__':
    wave1.main()
