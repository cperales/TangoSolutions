"""Generate unique, logic-solvable Tango puzzles (with random = / x rules) for the LLM pipeline.

Output (all in llm_data/, gitignored):
  puzzles.jsonl  one puzzle per line (see make_puzzle)
  split.json     train/val/test lists of solution ids, split BY SOLUTION BOARD, using the exact
                 same train_test_split calls (and os.listdir order) as train.main_min, so the
                 test solutions are the ones the CNN was evaluated on.

Run from the repo root:  python make_rule_puzzles.py [variants_per_solution]
"""
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np
from sklearn.model_selection import train_test_split

import tango_logic as tl

N = tl.N
OUT_DIR = 'llm_data'


def adjacent_pairs():
    pairs = []
    for r in range(N):
        for c in range(N):
            if c + 1 < N:
                pairs.append(((r, c), (r, c + 1)))
            if r + 1 < N:
                pairs.append(((r, c), (r + 1, c)))
    return pairs


PAIRS = adjacent_pairs()


def make_puzzle(args):
    """One puzzle from bank solution `sol_id`. Returns a dict, or None if logic can't solve it."""
    sol_id, variant, seed = args
    rng = random.Random(seed * 1_000_003 + sol_id * 17 + variant)
    sol = tl.load_bank()[sol_id].reshape(N, N)

    # 1. random disjoint adjacent rules; the type is dictated by the solution
    k = rng.randint(0, 8)
    eq, opp, used = [], [], set()
    for a, b in rng.sample(PAIRS, len(PAIRS)):
        if len(eq) + len(opp) == k:
            break
        if a in used or b in used:
            continue
        used.update((a, b))
        (eq if sol[a] == sol[b] else opp).append((a, b))

    # 2. greedy removal of givens while the solution stays unique
    givens = sol.copy()
    order = list(range(N * N))
    rng.shuffle(order)
    for cell in order:
        r, c = divmod(cell, N)
        keep = givens[r, c]
        givens[r, c] = tl.EMPTY
        if tl.count_solutions(givens, eq, opp, cap=2) != 1:
            givens[r, c] = keep

    # 3. a little variety in difficulty: sometimes give back a few cells
    empties = [(r, c) for r in range(N) for c in range(N) if givens[r, c] == tl.EMPTY]
    for r, c in rng.sample(empties, min(len(empties), rng.randint(0, 3))):
        givens[r, c] = sol[r, c]

    # 4. keep only puzzles that pure deduction can finish (like the real game)
    steps, complete = tl.solve_with_trace(givens, eq, opp, solution=sol)
    if not complete:
        return None
    return {
        'id': f'{sol_id}_{variant}',
        'sol_id': sol_id,
        'givens': givens.tolist(),
        'eq_rules': [[list(a), list(b)] for a, b in eq],
        'opp_rules': [[list(a), list(b)] for a, b in opp],
        'solution': sol.tolist(),
        'n_rules': len(eq) + len(opp),
        'n_empty': int((givens == tl.EMPTY).sum()),
        'max_tech': max((s[0] for s in steps), default=0),
    }


def make_split():
    """Same split as train.main_min, expressed as solution ids (file data/{id}.pickle)."""
    files = os.listdir('data')
    index = np.arange(len(files))
    train_index, test_index = train_test_split(index, test_size=0.25, random_state=42)
    train_index, val_index = train_test_split(train_index, test_size=0.25, random_state=42)
    to_ids = lambda idx: sorted(int(files[i].split('.')[0]) for i in idx)
    return {'train': to_ids(train_index), 'val': to_ids(val_index), 'test': to_ids(test_index)}


if __name__ == '__main__':
    variants = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    os.makedirs(OUT_DIR, exist_ok=True)
    tl.load_bank()
    split = make_split()
    with open(os.path.join(OUT_DIR, 'split.json'), 'w') as f:
        json.dump(split, f)
    print({k: len(v) for k, v in split.items()}, 'solutions per split')

    jobs = [(i, v, 0) for i in range(len(tl.load_bank())) for v in range(variants)]
    t = time.time()
    kept = []
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        for n, p in enumerate(pool.imap(make_puzzle, jobs, chunksize=16), 1):
            if p is not None:
                kept.append(p)
            if n % 2000 == 0:
                print(f'{n}/{len(jobs)} done, {len(kept)} kept, {time.time() - t:.0f}s', flush=True)
    with open(os.path.join(OUT_DIR, 'puzzles.jsonl'), 'w') as f:
        for p in kept:
            f.write(json.dumps(p) + '\n')

    print(f'kept {len(kept)}/{len(jobs)} puzzles ({time.time() - t:.0f}s)')
    for key in ('n_rules', 'max_tech', 'n_empty'):
        vals = np.array([p[key] for p in kept])
        print(key, 'distribution:', dict(zip(*np.unique(vals, return_counts=True))))
