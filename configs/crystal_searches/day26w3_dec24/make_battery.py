"""
day26w3_dec24: the third wave of day26_dec21 (owner, 2026-12-24), the same searches on 52,000 new training molecules with
10 starts each instead of 100.

This file is day26_dec21/make_battery.py with this wave's folder, run names, seeds and data paths; the design rules,
the search settings and the exp-6 parameter file (day26_dec21/tuned_v2.json) are wave 1's. A chunk holds 100 molecules
instead of 25, so a 10-start task is not mostly start-up time (mols_template.sbatch passes the same chunk size).

    python make_battery.py design.json [--dry_run]
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = 'day26w3_dec24'
_spec = importlib.util.spec_from_file_location('day26_dec21_make_battery', HERE.parent / 'day26_dec21' / 'make_battery.py')
wave1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wave1)

wave1.PARAMS = str(wave1.HERE / 'tuned_v2.json')   # absolute, so it stays wave 1's file
wave1.HERE = HERE
wave1.SEED = 20261224
wave1.CHUNK_SIZE = 100
wave1.SEED_BASE = 7_000_000_000_000                # above wave 2 (5e12 + 169 x 1e10 + 1,040 x 5e6 < 6.7e12)
wave1.DATA = f'/scratch/mk8347/data/crystal_datasets/conditional/{NAME}'
wave1.MOL_PATH = wave1.DATA + '/mols/day26_mols_chunk{k}.pt'
_task_cfg = wave1.task_cfg


def task_cfg(sg, k, **kw):
    cfg = _task_cfg(sg, k, **kw)
    cfg['run_name'] = f'day26w3sg{sg}_c{k}'
    return cfg


wave1.task_cfg = task_cfg

if __name__ == '__main__':
    wave1.main()
