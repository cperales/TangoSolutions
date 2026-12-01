"""Build step-level SFT examples (prompt -> reason + one tool call) from oracle solving traces.

  python make_sft_data.py [n_train=12000] [n_val=800]

Writes llm_data/sft_train.jsonl and llm_data/sft_val.jsonl. Each line:
  {"prompt": <chat-template text up to the assistant turn>,
   "completion": <assistant text incl. <tool_call> and <|end_of_text|>>, "meta": {...}}
Training uses prompt/completion directly so the loss covers only the completion.
`example_from_state` is reused by the DAgger stage to label arbitrary (model-reached) states.
"""
import json
import os
import random
import sys
from multiprocessing import Pool

import numpy as np

import tango_logic as tl
from tango_env import (OBS_VERSION, THINK, action_to_call, assistant_message, build_messages, parse_completion,
                       render_observation, render_prompt)

MODEL_ID = 'ibm-granite/granite-4.0-350m'
FIX_FRACTION = 0.10
MAX_TECH = int(os.environ.get('TANGO_MAX_TECH', '0'))  # curriculum: only puzzles solvable with techniques <= this
SUFFIX = (('' if OBS_VERSION == 1 else f'_v{OBS_VERSION}') + ('_t' if THINK else '') +
          (f'_c{MAX_TECH}' if MAX_TECH else ''))  # keeps other files untouched
_TOK = None


def get_tokenizer():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(MODEL_ID)
    return _TOK


def example_from_state(state, puzzle, last_message, meta=None, tok=None):
    """Oracle-labelled example for any board state of `puzzle`. None if solved or logic is stuck."""
    tok = tok or get_tokenizer()
    givens = np.array(puzzle['givens'], dtype=np.int8)
    solution = np.array(puzzle['solution'], dtype=np.int8)
    eq, opp = tl.norm_rules(puzzle['eq_rules']), tl.norm_rules(puzzle['opp_rules'])
    action = tl.oracle_action(state, givens, eq, opp, solution)
    if action is None:
        return None
    call = action_to_call(action)
    messages = build_messages(render_observation(state, givens, eq, opp, last_message))
    prompt = render_prompt(tok, messages)
    think = tl.think_trace(state, eq, opp, action) if THINK else None
    full = tok.apply_chat_template(messages + [assistant_message(action[4], call, think)], tokenize=False)
    assert full.startswith(prompt), 'chat template prefix mismatch'
    completion = full[len(prompt):]
    assert parse_completion(completion)[1] == call
    return {'prompt': prompt, 'completion': completion, 'meta': dict(meta or {}, kind=action[0])}


def trace(puzzle):
    givens = np.array(puzzle['givens'], dtype=np.int8)
    solution = np.array(puzzle['solution'], dtype=np.int8)
    steps, complete = tl.solve_with_trace(givens, tl.norm_rules(puzzle['eq_rules']),
                                          tl.norm_rules(puzzle['opp_rules']), solution)
    assert complete
    return steps


def state_at(puzzle, steps, j):
    b = np.array(puzzle['givens'], dtype=np.int8)
    for _, r, c, v, _ in steps[:j]:
        b[r, c] = v
    return b


def last_message_for(steps, j):
    if j == 0:
        return "New puzzle."
    _, r, c, v, _ = steps[j - 1]
    return f"Placed a {tl.SYM[v]} at {tl.cell_name((r, c))}."


def inject_wrong(state, puzzle, rng):
    """Place a wrong symbol on an empty cell, but only if it creates a visible violation."""
    eq, opp = tl.norm_rules(puzzle['eq_rules']), tl.norm_rules(puzzle['opp_rules'])
    solution = np.array(puzzle['solution'], dtype=np.int8)
    empties = [(int(r), int(c)) for r, c in zip(*np.where(state == tl.EMPTY))]
    rng.shuffle(empties)
    for r, c in empties[:12]:
        bad = state.copy()
        bad[r, c] = 1 - solution[r, c]
        if any(tl.cell_name((r, c)) in v for v in tl.find_violations(bad, eq, opp)):
            return bad, f"Placed a {tl.SYM[int(bad[r, c])]} at {tl.cell_name((r, c))}."
    return None, None


def select(puzzles, traces, n, rng):
    """Sample (puzzle, step, tech) candidates, upweighting rare techniques (weight ~ 1/sqrt(freq)).

    Returns (base, fix_pool). fix_pool is a larger uniform sample from later steps (where a wrong
    placement is likely to create a visible violation); build() takes from it until the quota is met.
    """
    cands = [(pi, j, steps[j][0]) for pi, steps in enumerate(traces) for j in range(len(steps))]
    freq = {}
    for _, _, t in cands:
        freq[t] = freq.get(t, 0) + 1
    w = np.array([1 / np.sqrt(freq[t]) for _, _, t in cands])
    w /= w.sum()
    nprng = np.random.default_rng(rng.randrange(2**32))
    base = [cands[i] for i in nprng.choice(len(cands), size=min(n, len(cands)), replace=False, p=w)]
    late = [c for c in cands if c[1] >= len(traces[c[0]]) // 2]
    pool = [late[i] for i in nprng.permutation(len(late))[:int(n * FIX_FRACTION) * 12]]
    return base, pool


def sample_states(puzzles, n, seed, fix_fraction=FIX_FRACTION):
    """n board states for RL / one-step eval: oracle-trajectory states (rare techniques upweighted) plus
    ~fix_fraction states holding one visibly wrong placement. Each is a dict with the puzzle, the board,
    the last environment message and the technique of the oracle's next move ('fix' for wrong states)."""
    rng = random.Random(seed)
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        traces = pool.map(trace, puzzles, chunksize=64)
    n_fix = int(n * fix_fraction)
    base, fix_pool = select(puzzles, traces, n - n_fix, rng)
    out = [{'puzzle': puzzles[pi], 'board': state_at(puzzles[pi], traces[pi], j),
            'last_message': last_message_for(traces[pi], j), 'tech': tech} for pi, j, tech in base]
    k = 0
    for pi, j, tech in fix_pool:
        if k >= n_fix:
            break
        state, msg = inject_wrong(state_at(puzzles[pi], traces[pi], j), puzzles[pi], rng)
        if state is not None:
            out.append({'puzzle': puzzles[pi], 'board': state, 'last_message': msg, 'tech': 'fix'})
            k += 1
    rng.shuffle(out)
    return out


def build(puzzles, n, seed):
    rng = random.Random(seed)
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        traces = pool.map(trace, puzzles, chunksize=64)
    base, fix_pool = select(puzzles, traces, n, rng)
    out, n_fix, quota = [], 0, int(n * FIX_FRACTION)
    for pi, j, tech in base:
        p, steps = puzzles[pi], traces[pi]
        ex = example_from_state(state_at(p, steps, j), p, last_message_for(steps, j),
                                {'id': p['id'], 'step': j, 'tech': tech, 'n_rules': p['n_rules']})
        if ex:
            out.append(ex)
    for pi, j, tech in fix_pool:
        if n_fix >= quota:
            break
        p, steps = puzzles[pi], traces[pi]
        state, msg = inject_wrong(state_at(p, steps, j), p, rng)
        if state is None:
            continue
        ex = example_from_state(state, p, msg, {'id': p['id'], 'step': j, 'tech': tech, 'n_rules': p['n_rules']})
        if ex:
            out.append(ex)
            n_fix += 1
    rng.shuffle(out)
    print(f'{len(out)} examples ({n_fix} self-correction)')
    return out


if __name__ == '__main__':
    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    n_val = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    puzzles = [json.loads(line) for line in open('llm_data/puzzles.jsonl')]
    split = {k: set(v) for k, v in json.load(open('llm_data/split.json')).items()}
    tl.load_bank()
    for name, n, seed in (('train', n_train, 1), ('val', n_val, 2)):
        subset = [p for p in puzzles if p['sol_id'] in split[name] and (not MAX_TECH or p['max_tech'] <= MAX_TECH)]
        print(f'{name}: {len(subset)} puzzles')
        examples = build(subset, n, seed)
        with open(f'llm_data/sft{SUFFIX}_{name}.jsonl', 'w') as f:
            for ex in examples:
                f.write(json.dumps(ex) + '\n')
        kinds = {}
        for ex in examples:
            key = 'fix' if ex['meta']['kind'] == 'clear' else f"tech{ex['meta']['tech']}"
            kinds[key] = kinds.get(key, 0) + 1
        print(name, 'mix:', dict(sorted(kinds.items())))
    tok = get_tokenizer()
    lens = [len(tok(e['prompt'] + e['completion'], add_special_tokens=False)['input_ids']) for e in examples[:300]]
    print('tokens per example (val sample): mean', np.mean(lens), 'max', max(lens))
    print(examples[0]['prompt'][-420:] + examples[0]['completion'])
