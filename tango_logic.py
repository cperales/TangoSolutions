"""Fast logic helpers for the LLM pipeline.

Conventions: boards are 6x6 int8 arrays (1 = sun, 0 = moon, -1 = empty), cells are
0-based ``(row, col)`` tuples internally and 1-based in every text shown to the model.
Rules are lists of pairs of adjacent cells: ``eq`` (same symbol) and ``opp`` (different).
"""
import os
import pickle
import re
from collections import Counter

import numpy as np

import core  # noqa: F401  (needed so pickled TangoBoard objects can be loaded)
from core import TangoBoard

N = 6
EMPTY = -1
SYM = {1: 'sun', 0: 'moon'}
BANK_PATH = 'solutions_bank.npy'

LINES = []
for _i in range(N):
    LINES.append(('row', _i, [(_i, k) for k in range(N)]))
    LINES.append(('column', _i, [(k, _i) for k in range(N)]))


def cell_name(cell):
    return f"({cell[0] + 1},{cell[1] + 1})"


def norm_rules(rules):
    return [(tuple(a), tuple(b)) for a, b in rules]


# ---------------------------------------------------------------- pickles
class _BoardUnpickler(pickle.Unpickler):
    """Pickles written by `python game.py` reference `__main__.TangoBoard`; map them to core.TangoBoard
    so they load from any script (plain pickle.load only works when __main__ has TangoBoard)."""

    def find_class(self, module, name):
        if name == 'TangoBoard':
            return TangoBoard
        return super().find_class(module, name)


def load_board_pickle(path):
    with open(path, 'rb') as handle:
        return _BoardUnpickler(handle).load()


# ---------------------------------------------------------------- solution bank
_BANK = None


def build_bank(folder='solutions', path=BANK_PATH):
    """Stack every solutions/sol_{i+1}.pickle into an int8 [n, 36] array (row i = sol_{i+1})."""
    n = len(os.listdir(folder))
    bank = np.empty((n, N * N), dtype=np.int8)
    for i in range(n):
        bank[i] = load_board_pickle(os.path.join(folder, f'sol_{i + 1}.pickle')).board.reshape(-1)
    np.save(path, bank)
    return bank


def load_bank(path=BANK_PATH):
    global _BANK
    if _BANK is None:
        _BANK = np.load(path) if os.path.exists(path) else build_bank(path=path)
    return _BANK


def matching(givens, eq=(), opp=()):
    """Indices of bank solutions compatible with the givens (-1 = free) and the rules."""
    bank = load_bank()
    g = np.asarray(givens, dtype=np.int8).reshape(-1)
    idx = np.flatnonzero(g != EMPTY)
    mask = np.all(bank[:, idx] == g[idx], axis=1)
    for a, b in eq:
        mask &= bank[:, a[0] * N + a[1]] == bank[:, b[0] * N + b[1]]
    for a, b in opp:
        mask &= bank[:, a[0] * N + a[1]] != bank[:, b[0] * N + b[1]]
    return np.flatnonzero(mask)


def count_solutions(givens, eq=(), opp=(), cap=None):
    n = len(matching(givens, eq, opp))
    return n if cap is None else min(n, cap)


# ------------------------------------------------------------------ validity
def find_violations(b, eq, opp):
    """Visible rule breaks on a (possibly partial) board, as human-readable strings."""
    out = []
    for name, i, cells in LINES:
        vals = [int(b[x]) for x in cells]
        for v in (1, 0):
            if vals.count(v) > 3:
                out.append(f"{name} {i + 1} has more than 3 {SYM[v]}s")
        for k in range(N - 2):
            if vals[k] != EMPTY and vals[k] == vals[k + 1] == vals[k + 2]:
                out.append(f"{name} {i + 1} has three {SYM[vals[k]]}s in a row")
    for a, c in eq:
        if b[a] != EMPTY and b[c] != EMPTY and b[a] != b[c]:
            out.append(f"{cell_name(a)} and {cell_name(c)} must be equal (=)")
    for a, c in opp:
        if b[a] != EMPTY and b[c] != EMPTY and b[a] == b[c]:
            out.append(f"{cell_name(a)} and {cell_name(c)} must be different (x)")
    return out


def find_violation(b, eq, opp):
    v = find_violations(b, eq, opp)
    return v[0] if v else None


def check_solved(b, eq, opp):
    """Full-board validity through TangoBoard.check() (the single source of truth).

    NOTE: the board is built directly instead of via TangoBoard.fulfill(), because
    fulfill() applies the rules to every fixed cell and would overwrite partner cells,
    hiding rule violations.
    """
    if (b == EMPTY).any():
        return False
    tb = TangoBoard()
    tb.board = np.array(b, dtype=np.int8)
    tb.equal_rules = [list(r) for r in eq]
    tb.opp_rules = [list(r) for r in opp]
    return bool(tb.check())


# --------------------------------------------------------------- deductions
def _s(v):
    return 'S' if v == 1 else 'M'


def line_label(name, i):
    return f"{'R' if name == 'row' else 'C'}{i + 1}"


def simple_deductions(b, eq, opp, work=None):
    """All deductions from techniques 1-4 as (tech, r, c, value, reason).

    If `work` is a list, a compact computational note for each deduction is appended to it (same order),
    used as the oracle's <think> trace.
    """
    out = []

    def add(tech, r, c, v, reason, note):
        out.append((tech, r, c, v, reason))
        if work is not None:
            work.append(note)

    # 1. a rule whose partner cell is known
    for rules, same in ((eq, True), (opp, False)):
        sign = '=' if same else 'x'
        for a, c in rules:
            for src, dst in ((a, c), (c, a)):
                if b[src] != EMPTY and b[dst] == EMPTY:
                    v = int(b[src]) if same else 1 - int(b[src])
                    add(1, dst[0], dst[1], v,
                        f"{cell_name(a)} {sign} {cell_name(c)} and {cell_name(src)} is a "
                        f"{SYM[int(b[src])]}, so {cell_name(dst)} is a {SYM[v]}",
                        f"{cell_name(a)}{sign}{cell_name(c)}, {cell_name(src)} {_s(int(b[src]))} -> {cell_name(dst)} {_s(v)}")
    for name, i, cells in LINES:
        vals = [int(b[x]) for x in cells]
        lab = line_label(name, i)
        counts = f"[{vals.count(1)}S {vals.count(0)}M]"
        # 2. line already has its 3 of a symbol
        for v in (1, 0):
            if vals.count(v) == 3:
                for x, xv in zip(cells, vals):
                    if xv == EMPTY:
                        add(2, x[0], x[1], 1 - v,
                            f"{name} {i + 1} already has 3 {SYM[v]}s, so {cell_name(x)} is a {SYM[1 - v]}",
                            f"{lab} {counts} has 3{_s(v)} -> {cell_name(x)} {_s(1 - v)}")
        # 3. pairs and sandwiches
        for k in range(N - 1):
            if vals[k] != EMPTY and vals[k] == vals[k + 1]:
                v = vals[k]
                for j in (k - 1, k + 2):
                    if 0 <= j < N and vals[j] == EMPTY:
                        add(3, cells[j][0], cells[j][1], 1 - v,
                            f"{cell_name(cells[k])} and {cell_name(cells[k + 1])} are both {SYM[v]}s, "
                            f"so {cell_name(cells[j])} is a {SYM[1 - v]} (no three in a row)",
                            f"{lab} {cell_name(cells[k])}{cell_name(cells[k + 1])} {_s(v)}{_s(v)} -> "
                            f"{cell_name(cells[j])} {_s(1 - v)}")
        for k in range(N - 2):
            if vals[k] != EMPTY and vals[k] == vals[k + 2] and vals[k + 1] == EMPTY:
                v = vals[k]
                add(3, cells[k + 1][0], cells[k + 1][1], 1 - v,
                    f"{cell_name(cells[k])} and {cell_name(cells[k + 2])} are both {SYM[v]}s, "
                    f"so {cell_name(cells[k + 1])} between them is a {SYM[1 - v]}",
                    f"{lab} {cell_name(cells[k])} {_s(v)} _ {cell_name(cells[k + 2])} {_s(v)} -> "
                    f"{cell_name(cells[k + 1])} {_s(1 - v)}")
        # 4. counting with rule pairs that lie fully inside this line and are still empty
        cellset = set(cells)
        inline, touch = [], Counter()
        for kind, rules in (('eq', eq), ('opp', opp)):
            for a, c in rules:
                if a in cellset and c in cellset and b[a] == EMPTY and b[c] == EMPTY:
                    inline.append((kind, a, c))
                    touch[a] += 1
                    touch[c] += 1
        pairs = [(k, a, c) for k, a, c in inline if touch[a] == 1 and touch[c] == 1]
        if not pairs:
            continue
        n_opp = sum(1 for k, _, _ in pairs if k == 'opp')
        eq_cells = [x for k, a, c in pairs if k == 'eq' for x in (a, c)]
        pair_cells = {x for _, a, c in pairs for x in (a, c)}
        free = [x for x, xv in zip(cells, vals) if xv == EMPTY and x not in pair_cells]
        need = {1: 3 - vals.count(1) - n_opp, 0: 3 - vals.count(0) - n_opp}
        pair_txt = ", ".join(f"{cell_name(a)}{'=' if k == 'eq' else 'x'}{cell_name(c)}" for k, a, c in pairs)
        head = f"{lab} {counts}, pairs {pair_txt}"
        if n_opp:
            head += f" (each x adds 1S 1M)"
        head += f", still needs {need[1]}S {need[0]}M"
        for v in (1, 0):
            o = 1 - v
            if need[v] == 0:  # no more v needed: everything else is o
                for x in free + eq_cells:
                    add(4, x[0], x[1], o,
                        f"{name} {i + 1} needs no more {SYM[v]}s once the shown ones and its x pairs "
                        f"are counted, so {cell_name(x)} is a {SYM[o]}",
                        f"{head} -> {cell_name(x)} {_s(o)}")
            elif need[v] == 1 and eq_cells:  # an = pair would add two v
                for x in eq_cells:
                    add(4, x[0], x[1], o,
                        f"{name} {i + 1} needs only one more {SYM[v]}, but an = pair would add two, "
                        f"so {cell_name(x)} is a {SYM[o]}",
                        f"{head}; an = pair cannot be {_s(v)}{_s(v)} -> {cell_name(x)} {_s(o)}")
    return out


def propagate(b, eq, opp, chain=None):
    """Apply techniques 1-4 until a fixpoint. Returns (board, violation_or_None).

    If `chain` is a list, every placement made is appended to it as (r, c, v), in order.
    """
    b = b.copy()
    while True:
        viol = find_violation(b, eq, opp)
        if viol:
            return b, viol
        ds = simple_deductions(b, eq, opp)
        if not ds:
            return b, None
        new = {}
        for _, r, c, v, _ in ds:
            if (r, c) in new and new[(r, c)] != v:
                return b, f"{cell_name((r, c))} would have to be both a sun and a moon"
            new[(r, c)] = v
        for (r, c), v in new.items():
            b[r, c] = v
            if chain is not None:
                chain.append((r, c, v))


def contradiction_deduction(b, eq, opp, work=None, max_chain=6):
    """Technique 5: assume a value; if propagation breaks a rule, the cell takes the other one."""
    for r, c in zip(*np.where(b == EMPTY)):
        r, c = int(r), int(c)
        for v in (1, 0):
            nb = b.copy()
            nb[r, c] = v
            chain = []
            _, viol = propagate(nb, eq, opp, chain)
            if viol:
                if work is not None:
                    # show the forced placements that lie in the broken line (or are named by the violation)
                    m = re.match(r'(row|column) (\d)', viol)
                    k = int(m.group(2)) - 1 if m else None
                    rel = [(x, y, w) for x, y, w in chain
                           if cell_name((x, y)) in viol or (m and (x if m.group(1) == 'row' else y) == k)]
                    chain = rel or chain
                    steps = ", ".join(f"{cell_name((x, y))} {_s(w)}" for x, y, w in chain[:max_chain])
                    more = ", ..." if len(chain) > max_chain else ""
                    work.append(f"{cell_name((r, c))} {_s(v)}" + (f" forces {steps}{more}" if steps else "") +
                                f" -> {viol} -> {cell_name((r, c))} {_s(1 - v)}")
                return (5, r, c, 1 - v,
                        f"If {cell_name((r, c))} were a {SYM[v]} it would lead to a contradiction "
                        f"({viol}), so it is a {SYM[1 - v]}")
    return None


def next_deduction(b, eq, opp):
    """Easiest forced move as (tech, r, c, value, reason), or None if logic is stuck."""
    ds = simple_deductions(b, eq, opp)
    if ds:
        return min(ds, key=lambda d: (d[0], d[1], d[2]))
    return contradiction_deduction(b, eq, opp)


def solve_with_trace(givens, eq, opp, solution=None):
    """Solve by deduction only. Returns (steps, complete); steps = [(tech, r, c, v, reason)]."""
    b = np.array(givens, dtype=np.int8)
    steps = []
    while (b == EMPTY).any():
        d = next_deduction(b, eq, opp)
        if d is None:
            return steps, False
        _, r, c, v, _ = d
        if solution is not None:
            assert solution[r, c] == v, f"deduction {d} contradicts the solution"
        b[r, c] = v
        steps.append(d)
    return steps, True


def oracle_action(state, givens, eq, opp, solution):
    """Correct next action for any state, including ones holding the model's own mistakes.

    Returns ('place', r, c, v, reason) or ('clear', r, c, None, reason), or None if solved/stuck.
    """
    wrong = [(r, c) for r in range(N) for c in range(N)
             if givens[r, c] == EMPTY and state[r, c] != EMPTY and state[r, c] != solution[r, c]]
    if wrong:
        # prefer a wrong cell that is visibly involved in a violation
        viols = find_violations(state, eq, opp)
        r, c = next(((r, c) for r, c in wrong if any(cell_name((r, c)) in v for v in viols)), wrong[0])
        hit = next((v for v in viols if cell_name((r, c)) in v), None)
        if hit is None:
            hit = next((v for v in viols), None)
        why = (f"{cell_name((r, c))} is not forced by the clues ({hit}); removing it" if hit
               else f"{cell_name((r, c))} is not forced by the clues; removing it")
        return ('clear', r, c, None, why)
    d = next_deduction(state, eq, opp)
    if d is None:
        return None
    return ('place', d[1], d[2], d[3], d[4])


TECH_NAMES = {1: 'rules', 2: 'full lines', 3: 'pairs', 4: 'counting', 5: 'try'}


def think_trace(state, eq, opp, action, max_cands=2):
    """Oracle's step-by-step check for `action` (an oracle_action result), as the text of a <think> block.

    It mirrors how next_deduction picks the move: visible problems first, then techniques 1-5 in order
    ('none' for the ones that do not apply), the first candidates of the winning technique, and the move.
    """
    kind, r, c, v, _ = action
    viols = find_violations(state, eq, opp)
    lines = ["problems: " + ("; ".join(viols) if viols else "none")]
    if kind == 'clear':
        lines.append(f"wrong: {cell_name((r, c))} is not forced -> clear {cell_name((r, c))}")
        return "\n".join(lines)
    work = []
    ds = simple_deductions(state, eq, opp, work)
    if ds:
        order = sorted(range(len(ds)), key=lambda k: (ds[k][0], ds[k][1], ds[k][2]))
        tech = ds[order[0]][0]
        assert (ds[order[0]][1], ds[order[0]][2], ds[order[0]][3]) == (r, c, v), 'trace and action disagree'
        notes, cells = [], set()
        for k in order:
            if ds[k][0] != tech or len(notes) >= (1 if tech == 4 else max_cands):
                break
            if (ds[k][1], ds[k][2]) not in cells:
                cells.add((ds[k][1], ds[k][2]))
                notes.append(work[k])
    else:
        tech, notes = 5, []
        d = contradiction_deduction(state, eq, opp, notes)
        assert d is not None and (d[1], d[2], d[3]) == (r, c, v), 'trace and action disagree'
    lines += [f"{TECH_NAMES[t]}: none" for t in range(1, tech)]
    lines.append(f"{TECH_NAMES[tech]}: " + " | ".join(notes))
    lines.append(f"move: {cell_name((r, c))} {_s(v)}")
    return "\n".join(lines)


if __name__ == '__main__':
    import time
    bank = load_bank()
    empty = np.full((N, N), EMPTY, dtype=np.int8)
    print('bank', bank.shape, '| empty-board solutions:', count_solutions(empty))
    # every minimal puzzle in data/ must have exactly one solution, equal to its target
    t = time.time()
    bad = solved = stuck = 0
    n = len(os.listdir('data'))
    for i in range(n):
        pz = load_board_pickle(f'data/{i}.pickle').board
        idx = matching(pz)
        if len(idx) != 1 or not (bank[idx[0]] == bank[i]).all():
            bad += 1
    print(f'data/: {n - bad}/{n} puzzles have a unique solution equal to target ({time.time() - t:.1f}s)')
    t = time.time()
    for i in range(0, n, 50):
        pz = load_board_pickle(f'data/{i}.pickle').board
        steps, complete = solve_with_trace(pz, [], [], solution=bank[i].reshape(N, N))
        solved += complete
        stuck += not complete
    print(f'deduction solver on {solved + stuck} sampled data/ puzzles: solved {solved}, stuck {stuck} ({time.time() - t:.1f}s)')
