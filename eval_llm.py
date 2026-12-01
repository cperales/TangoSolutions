"""Evaluate an LLM agent (LoRA adapter on Granite) by letting it play held-out Tango puzzles.

  python eval_llm.py --adapter models/llm/granite350m_sft --n 200
  python eval_llm.py --n 100                       # no adapter = zero-shot baseline
  python eval_llm.py --adapter ... --legacy        # the data/ puzzles (no rules, unique), scored
                                                   # by TangoBoard.check() exactly like the CNN's board accuracy
  python eval_llm.py --adapter ... --best-of 4 --temperature 0.7
  python eval_llm.py --adapter ... --one-step 400  # greedy single moves on sampled test states, by technique

Env vars must match how the adapter was trained: TANGO_OBS=2 (v2 observation), TANGO_THINK=1 (thinking).

Solve = final board passes TangoBoard.check() and the givens are untouched. Puzzles come from the
test split of llm_data/split.json (same test solutions as the CNN's train_test_split).
"""
import argparse
import json
import random
from collections import defaultdict

import numpy as np

import tango_logic as tl
from tango_env import BatchedAgentLoop, build_messages, parse_completion, render_observation, render_prompt, score_call


def load_puzzles(split, legacy, n, seed=0, max_tech=0):
    ids = set(json.load(open('llm_data/split.json'))[split])
    if legacy:
        out = []
        for i in sorted(ids):
            data = tl.load_board_pickle(f'data/{i}.pickle').board
            target = tl.load_board_pickle(f'target/{i}.pickle').board
            out.append({'id': f'legacy_{i}', 'sol_id': i, 'givens': data.tolist(), 'solution': target.tolist(),
                        'eq_rules': [], 'opp_rules': [], 'n_rules': 0, 'n_empty': int((data == -1).sum())})
    else:
        out = [p for p in (json.loads(l) for l in open('llm_data/puzzles.jsonl')) if p['sol_id'] in ids and (not max_tech or p['max_tech'] <= max_tech)]
    random.Random(seed).shuffle(out)
    return out[:n]


def summarize(results, label):
    ok = [r for r in results if r['success'] and r['givens_intact']]
    print(f"\n=== {label}: solved {len(ok)}/{len(results)} = {100 * len(ok) / len(results):.1f}% ===")
    if ok:
        print(f"steps per solved puzzle: {np.mean([r['steps'] for r in ok]):.1f} "
              f"(minimum possible ~ number of empty cells: {np.mean([r['n_empty'] for r in ok]):.1f})")
    tot_steps = sum(r['steps'] for r in results)
    print(f"invalid-call rate: {100 * sum(r['invalid'] for r in results) / max(1, tot_steps):.1f}% of {tot_steps} calls | "
          f"clear_cell used {sum(r['clears'] for r in results)} times")
    for key, edges in (('n_rules', None), ('n_empty', [0, 24, 27, 30, 99])):
        groups = defaultdict(list)
        for r in results:
            k = r[key] if edges is None else next(f'{lo}-{hi - 1}' for lo, hi in zip(edges, edges[1:]) if lo <= r[key] < hi)
            groups[k].append(r['success'] and r['givens_intact'])
        print(f"by {key}: " + ", ".join(f"{k}: {100 * np.mean(v):.0f}% (n={len(v)})" for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))))


def state_prompt(tok, st):
    p = st['puzzle']
    givens = np.array(p['givens'], dtype=np.int8)
    obs = render_observation(st['board'], givens, tl.norm_rules(p['eq_rules']), tl.norm_rules(p['opp_rules']),
                             st['last_message'])
    return render_prompt(tok, build_messages(obs))


def state_reward(text, st):
    p = st['puzzle']
    return score_call(parse_completion(text)[1], st['board'], np.array(p['givens'], dtype=np.int8),
                      np.array(p['solution'], dtype=np.int8))


def one_step_eval(model, tok, states, batch_size=8):
    """Greedy single moves. Returns (accuracy, {tech: accuracy}, rewards); correct = reward +1."""
    loop = BatchedAgentLoop(model, tok, temperature=0.0, batch_size=batch_size)
    rewards = []
    for i in range(0, len(states), batch_size):
        chunk = states[i:i + batch_size]
        texts = loop.generate([state_prompt(tok, st) for st in chunk])
        rewards += [state_reward(t, st) for t, st in zip(texts, chunk)]
    by = defaultdict(list)
    for st, r in zip(states, rewards):
        by[st['tech']].append(r == 1.0)
    acc = float(np.mean([r == 1.0 for r in rewards]))
    return acc, {k: float(np.mean(v)) for k, v in sorted(by.items(), key=lambda kv: str(kv[0]))}, rewards


def evaluate_agent(model, tok, puzzles, temperature=0.0, best_of=1, batch_size=32, progress=True):
    loop = BatchedAgentLoop(model, tok, temperature=temperature if best_of > 1 else 0.0, batch_size=batch_size)
    attempts = defaultdict(list)
    for k in range(best_of):
        for env in loop.run(puzzles, progress=progress):
            attempts[env.puzzle['id']].append(env)
    results = []
    for p in puzzles:
        envs = attempts[p['id']]
        winners = [e for e in envs if e.success and e.result()['givens_intact']]
        results.append((winners[0] if winners else envs[0]).result())
    return results, attempts


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', default=None)
    ap.add_argument('--split', default='test')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--legacy', action='store_true')
    ap.add_argument('--max-tech', type=int, default=0, help='only puzzles solvable with techniques <= N (curriculum)')
    ap.add_argument('--best-of', type=int, default=1)
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--show', type=int, default=0, help='print the transcript of the first N failed puzzles')
    ap.add_argument('--one-step', type=int, default=0, help='instead of full games: N greedy single moves')
    a = ap.parse_args()

    from train_llm import load_model
    tl.load_bank()
    model, tok = load_model(adapter=a.adapter, trainable=False)
    if a.adapter:
        model = model.merge_and_unload()  # faster generation than running the unmerged LoRA branch
    model.eval()
    if a.one_step:
        from make_sft_data import sample_states
        puzzles = load_puzzles(a.split, False, 10 ** 9, max_tech=a.max_tech)
        states = sample_states(puzzles, a.one_step, seed=123)
        acc, by_tech, _ = one_step_eval(model, tok, states, a.batch_size)
        print(f"\n=== {a.adapter} | one-step on {len(states)} {a.split} states: {100 * acc:.1f}% correct ===")
        print("by technique: " + ", ".join(f"{k}: {100 * v:.0f}% (n={sum(st['tech'] == k for st in states)})"
                                           for k, v in by_tech.items()))
        raise SystemExit
    puzzles = load_puzzles(a.split, a.legacy, a.n, max_tech=a.max_tech)
    results, attempts = evaluate_agent(model, tok, puzzles, a.temperature, a.best_of, a.batch_size)
    summarize(results, f"{'zero-shot' if not a.adapter else a.adapter} | {'legacy data/' if a.legacy else 'new puzzles'} | "
                       f"{a.split} | greedy" if a.best_of == 1 else f"best-of-{a.best_of} @T={a.temperature}")
    shown = 0
    for p in puzzles:
        env = attempts[p['id']][0]
        if not env.success and shown < a.show:
            shown += 1
            print(f"\n--- failed {p['id']} after {env.steps} steps, last message: {env.last_message}")
            for _, text, _ in env.log[-3:]:
                print((text or '').strip()[:300])
            print(env.observation())
