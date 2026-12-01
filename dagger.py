"""DAgger rounds: let the current model play, label every state it reaches with the oracle, retrain.

  python dagger.py --adapter models/llm/granite350m_sft --out models/llm/granite350m_dagger1 --n-puzzles 600

Fixes the train/test mismatch of plain SFT: the model is trained on the states *it* actually visits
(including after its own mistakes), where the oracle's label is either the forced move or `clear_cell`
on a wrong cell. States where the model's action already matched the oracle are subsampled.
"""
import argparse
import json
import random

import numpy as np

import tango_logic as tl
from make_sft_data import example_from_state
from tango_env import BatchedAgentLoop, action_to_call, parse_completion
from train_llm import load_model, read_jsonl, train


def collect(model, tok, puzzles, temperature, keep_correct, rng, batch_size=32):
    loop = BatchedAgentLoop(model, tok, temperature=temperature, batch_size=batch_size)
    envs = loop.run(puzzles)
    wrong, right = [], []
    for env, p in zip(envs, puzzles):
        for board, completion, last_message in env.log:
            action = tl.oracle_action(board, env.givens, env.eq, env.opp, env.solution)
            if action is None:
                continue
            ex = example_from_state(board, p, last_message, {'id': p['id'], 'src': 'dagger', 'n_rules': p['n_rules']},
                                    tok=tok)
            same = parse_completion(completion or '')[1] == action_to_call(action)
            (right if same else wrong).append(ex)
    rng.shuffle(right)
    kept = wrong + right[:int(keep_correct * len(right))]
    print(f"{sum(e.success for e in envs)}/{len(envs)} solved by the current model; "
          f"{len(wrong)} mistaken states + {len(kept) - len(wrong)}/{len(right)} correct ones kept")
    return kept


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-puzzles', type=int, default=600)
    ap.add_argument('--temperature', type=float, default=0.3)
    ap.add_argument('--keep-correct', type=float, default=0.15)
    ap.add_argument('--replay', type=int, default=3000, help='original SFT examples mixed back in')
    ap.add_argument('--lr', type=float, default=1e-4)
    a = ap.parse_args()
    rng = random.Random(0)

    split = set(json.load(open('llm_data/split.json'))['train'])
    puzzles = [p for p in (json.loads(l) for l in open('llm_data/puzzles.jsonl')) if p['sol_id'] in split]
    rng.shuffle(puzzles)
    puzzles = puzzles[:a.n_puzzles]
    tl.load_bank()

    model, tok = load_model(adapter=a.adapter, trainable=False)
    merged = model.merge_and_unload().eval()  # fast rollouts; training below reloads a fresh trainable copy
    new = collect(merged, tok, puzzles, a.temperature, a.keep_correct, rng)
    del merged, model
    import torch
    torch.cuda.empty_cache()

    data = new + read_jsonl('llm_data/sft_train.jsonl', a.replay)
    rng.shuffle(data)
    model, tok = load_model(adapter=a.adapter, trainable=True)
    train(model, tok, data, read_jsonl('llm_data/sft_val.jsonl', 300), a.out, epochs=1, lr=a.lr, eval_every=100)
