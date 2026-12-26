"""
day26main7_dec26: the molecules of day26 waves 1-3, searched again in the space groups that matter most for the benchmark.

Every molecule chunk file of the three waves (day26_dec21 and day26w2_dec23: 1,040 chunks of 25; day26w3_dec24: 520 of
100) gets one more space group per pass, out of MAIN (7 groups holding 78% of the Day benchmark's low-energy
structures), never one it was searched in before; the groups are dealt evenly (+-1 chunk) within each wave and pass.
STARTS random starts per molecule. Wave 1's chunks hold its held-out molecules too: they are searched along with the
rest and stay held out by the split table when a store is built.

Block b of tasks/ is pass b + 1. Search settings, parameter file and output layout are wave 1's
(day26_dec21/make_battery.py). No molecule is built: the waves' own files are read, so a molecule keeps its geometry.

    python make_battery.py
"""
import csv
import importlib.util
import json
import random
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
NAME = 'day26main7_dec26'
_spec = importlib.util.spec_from_file_location('day26_dec21_make_battery', HERE.parent / 'day26_dec21' / 'make_battery.py')
wave1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wave1)

MAIN = (2, 4, 14, 15, 19, 33, 61)
WAVES = ('day26_dec21', 'day26w2_dec23', 'day26w3_dec24')
PASSES = 2
STARTS = 10
SEED = 20261226
wave1.HERE = HERE
wave1.SEED_BASE = 9_000_000_000_000   # above wave 3 (7e12 + 169 x 1e10 + 520 x 5e6 < 8.7e12)
wave1.CHUNK_STRIDE = 1_250_000        # a task uses 1e4 seeds per molecule, at most 100 molecules
wave1.DATA = f'/scratch/mk8347/data/crystal_datasets/conditional/{NAME}'


def deal(before, rng):
    """One main group per chunk, evenly, none in before[chunk]: the most constrained-by-count group first, then swaps."""
    n = len(before)
    seq = [MAIN[i % len(MAIN)] for i in range(n)]
    rng.shuffle(seq)
    for i in range(n):
        while seq[i] in before[i]:
            j = rng.randrange(n)
            if seq[j] not in before[i] and seq[i] not in before[j]:
                seq[i], seq[j] = seq[j], seq[i]
    return seq


def main():
    rng = random.Random(SEED)
    chunks = []   # (wave, chunk, molecules, mol_path), in wave and chunk order
    before = []   # the groups each chunk was searched in
    for w in WAVES:
        rows = sorted(csv.DictReader(open(HERE.parent / w / 'INDEX.tsv', newline=''), delimiter='\t'), key=lambda r: int(r['chunk']))
        assert len({r['chunk'] for r in rows}) == len(rows), f'{w}: a chunk was searched in more than one group'
        chunks.append([(w, int(r['chunk']), int(r['molecules']), r['mol_path']) for r in rows])
        before.append([{int(r['sg'])} for r in rows])
    out = ['block\ttask\tsg\tchunk\tmolecules\tstarts\trun_name\topt_seed\tmol_path\tconfig\twave\twave_chunk']
    offset = [sum(len(c) for c in chunks[:i]) for i in range(len(chunks))]
    n_all = sum(len(c) for c in chunks)
    seeds = set()
    for p in range(PASSES):
        tasks = []
        for c, b, off in zip(chunks, before, offset):
            groups = deal(b, rng)
            for i, g in enumerate(groups):
                assert g not in b[i]
                b[i].add(g)
                tasks.append((off + i, g, c[i]))
        tasks.sort(key=lambda t: (-t[2][2] * wave1.rate(t[1]), t[0]))
        d = HERE / 'tasks' / f'b{p}'
        d.mkdir(parents=True, exist_ok=True)
        for i, (k, g, (w, wk, n, path)) in enumerate(tasks):
            cfg = wave1.task_cfg(g, p * n_all + k, starts=STARTS, mol_path=path)
            cfg['run_name'] = f'day26m7sg{g}_c{k}'
            wave1.store.same_as_pool8(dict(cfg, num_samples=wave1.store.NUM_SAMPLES))
            assert n * 10_000 < wave1.CHUNK_STRIDE and cfg['opt_seed'] not in seeds
            seeds.add(cfg['opt_seed'])
            (d / f'{i}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8', newline='\n')
            out.append(f"{p}\t{i}\t{g}\t{k}\t{n}\t{n * STARTS}\t{cfg['run_name']}\t{cfg['opt_seed']}\t{path}\ttasks/b{p}/{i}.yaml\t{w}\t{wk}")
        longest = max(t[2][2] * STARTS * wave1.rate(t[1]) for t in tasks)
        (HERE / f'submit_b{p}.sbatch').write_text(wave1.render('submit_template.sbatch', p, len(tasks), longest),
                                                 encoding='utf-8', newline='\n')
        mols, h = Counter(), sum(t[2][2] * STARTS * wave1.rate(t[1]) for t in tasks) / 3600
        for _, g, c in tasks:
            mols[g] += c[2]
        print(f'pass {p + 1}: {len(tasks):,} tasks, {sum(mols.values()):,} molecules, {STARTS * sum(mols.values()):,} starts, '
              f'~{h:,.0f} core-hours; molecules per group {dict(sorted(mols.items()))}')
    assert n_all * PASSES * wave1.CHUNK_STRIDE < wave1.SEED_GROUP
    assert len({r.split('\t')[6] for r in out[1:]}) == len(out) - 1, 'run names collide'
    (HERE / 'INDEX.tsv').write_text('\n'.join(out) + '\n', encoding='utf-8', newline='\n')
    (HERE / 'settings.json').write_text(json.dumps(dict(groups=MAIN, waves=WAVES, passes=PASSES, starts=STARTS, seed=SEED,
                                                        envelope=wave1.ENVELOPE), indent=1) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
