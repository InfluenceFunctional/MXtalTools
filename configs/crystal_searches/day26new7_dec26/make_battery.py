"""
day26new7_dec26: day26_dec21's searches on 140,000 new training molecules (candidates: select_mols.py here), one of the
7 main benchmark groups each, 10 starts.

This file is day26_dec21/make_battery.py with this folder's groups, run names, seeds, data paths and chunks of 100
molecules; the design rules, search settings and exp-6 parameter file (day26_dec21/tuned_v2.json) are wave 1's.

    python make_battery.py design.json [--dry_run]
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = 'day26new7_dec26'
_spec = importlib.util.spec_from_file_location('day26_dec21_make_battery', HERE.parent / 'day26_dec21' / 'make_battery.py')
wave1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wave1)

wave1.PARAMS = str(wave1.HERE / 'tuned_v2.json')   # absolute, so it stays wave 1's file
wave1.HERE = HERE
wave1.SEED = 20261226
wave1.CHUNK_SIZE = 100
wave1.GROUPS = (2, 4, 14, 15, 19, 33, 61)          # 78% of the Day benchmark's low-energy structures
wave1.SEED_BASE = 11_000_000_000_000               # above day26main7_dec26 (< 9.62e12)
wave1.DATA = f'/scratch/mk8347/data/crystal_datasets/conditional/{NAME}'
wave1.MOL_PATH = wave1.DATA + '/mols/day26_mols_chunk{k}.pt'
_task_cfg = wave1.task_cfg


def task_cfg(sg, k, **kw):
    cfg = _task_cfg(sg, k, **kw)
    cfg['run_name'] = f'day26n7sg{sg}_c{k}'
    return cfg


wave1.task_cfg = task_cfg

if __name__ == '__main__':
    wave1.main()
