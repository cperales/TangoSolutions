"""GRPO on single Tango moves: the model thinks freely, only the final tool call is rewarded.

  TANGO_OBS=2 TANGO_THINK=1 python grpo.py --adapter models/llm/granite350m_sft_t --out models/llm/grpo_t2
  TANGO_OBS=2 TANGO_THINK=1 python grpo.py --adapter ... --out ... --steps 3 --eval-n 16   # smoke test

Each step samples `--states` board states and `--group` completions per state (temperature `--temperature`).
The reward is tango_env.score_call on the parsed tool call (+1 correct move, -0.5 useless, -1 wrong or
invalid); the <think> text is never scored. Advantage = reward - group mean (Dr. GRPO: no std
normalisation, token-level loss normalisation), plus a k3 KL penalty (`--kl`) to the starting SFT adapter,
kept frozen as a second adapter named 'ref'. Sampling and training both run with dropout off and a single
gradient step per batch, so the update is exactly on-policy (no ratio clipping needed).

Why per-move rewards and not "puzzle solved": the agent solves only a few % of puzzles, so an episode-level
reward would almost always be 0 for every sample in a group (no learning signal). A move is verifiable
against the unique solution, so each turn is its own reward. The full-game solve rate is still what
eval_llm.py reports.

States: `--onpolicy-frac` from the states the current policy reaches when it plays train puzzles
(refreshed every `--onpolicy-every` steps), `--uniform-frac` from oracle-trajectory states with their
natural technique mix, and the rest per technique with weight max(1 - running accuracy, `--min-weight`).
Every `--eval-every` steps: greedy one-step accuracy on held-out states (best -> `<out>`); every
`--solve-every` steps: full games on `--solve-n` val puzzles (best -> `<out>/best_solve`), because one-step
gains did not translate into more solved puzzles in grpo_t1.
History: run grpo_t1 (lr 1e-5, no KL, no uniform share, floor 0.05) peaked at step 100 (82.9% -> 90.8%
one-step) and then oscillated, twice collapsing on technique 2, which it had stopped practising.
"""
import argparse
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import json
import math
import random
import time
from collections import defaultdict, deque

import numpy as np
import torch

import tango_logic as tl
from eval_llm import load_puzzles, one_step_eval, state_prompt, state_reward
from make_sft_data import sample_states
from tango_env import OBS_VERSION, THINK, MAX_NEW_TOKENS, BatchedAgentLoop
from train_llm import collate, load_model


def tech_of(board, puzzle):
    givens = np.array(puzzle['givens'], dtype=np.int8)
    solution = np.array(puzzle['solution'], dtype=np.int8)
    placed = (givens == tl.EMPTY) & (board != tl.EMPTY)
    if (placed & (board != solution)).any():
        return 'fix'
    d = tl.next_deduction(board, tl.norm_rules(puzzle['eq_rules']), tl.norm_rules(puzzle['opp_rules']))
    return d[0] if d else None


class StatePool:
    """Oracle states grouped by technique + a FIFO of on-policy states; difficulty-weighted sampling."""

    def __init__(self, states, rng, onpolicy_frac=0.4, uniform_frac=0.15, min_weight=0.15, maxlen=3000):
        self.all = list(states)
        self.by_tech = defaultdict(list)
        for st in states:
            self.by_tech[st['tech']].append(st)
        self.onpolicy = deque(maxlen=maxlen)
        self.acc = {t: 0.5 for t in self.by_tech}  # running accuracy per technique
        self.rng, self.onpolicy_frac = rng, onpolicy_frac
        self.uniform_frac, self.min_weight = uniform_frac, min_weight

    def update(self, tech, correct_frac, momentum=0.9):
        if tech in self.acc:
            self.acc[tech] = momentum * self.acc[tech] + (1 - momentum) * correct_frac

    def sample(self, n):
        out = []
        techs = list(self.by_tech)
        # floor: a mastered technique keeps being practised (run grpo_t1 forgot technique 2 without it)
        w = [max(1.0 - self.acc[t], self.min_weight) for t in techs]
        for _ in range(n):
            u = self.rng.random()
            if self.onpolicy and u < self.onpolicy_frac:
                out.append(self.rng.choice(self.onpolicy))
            elif u < self.onpolicy_frac + self.uniform_frac:
                out.append(self.rng.choice(self.all))  # natural mix of techniques
            else:
                t = self.rng.choices(techs, weights=w)[0]
                out.append(self.rng.choice(self.by_tech[t]))
        return out


@torch.no_grad()
def sample_group(model, tok, states, group, temperature, max_new_tokens, gen_bs):
    """group completions per state. Returns [(state, completion_ids, text, finished)] in state order."""
    model.eval()
    eos = tok.eos_token_id
    jobs = [st for st in states for _ in range(group)]
    out = []
    for i in range(0, len(jobs), gen_bs):
        chunk = jobs[i:i + gen_bs]
        enc = tok([state_prompt(tok, st) for st in chunk], return_tensors='pt', padding=True,
                  add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                             max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        gen = gen[:, enc['input_ids'].shape[1]:].tolist()
        for st, ids in zip(chunk, gen):
            finished = eos in ids
            ids = ids[:ids.index(eos) + 1] if finished else ids
            out.append((st, ids, tok.decode(ids, skip_special_tokens=True), finished))
    return out


def token_logp(model, ids, mask, pos, labels, K):
    logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                   logits_to_keep=K).logits[:, :-1]
    tgt = labels[:, -(K - 1):]
    sel = tgt != -100
    return -torch.nn.functional.cross_entropy(logits[sel].float(), tgt[sel], reduction='none'), sel.nonzero()[:, 0]


def policy_loss(model, tok, prompts_ids, comps, advs, total_tokens, train_bs, device, kl_coef=0.0):
    """Backward of sum(-A * log p(token) + kl_coef * KL_k3(token)) / total_tokens, in micro-batches.

    The KL is to the frozen 'ref' adapter (the SFT model), estimated per sampled token with
    k3 = exp(ref - logp) - (ref - logp) - 1 (unbiased, always >= 0). Returns the mean KL per token.
    """
    model.train()
    pad = tok.pad_token_id
    kl_sum = 0.0
    for i in range(0, len(comps), train_bs):
        batch = list(zip(prompts_ids[i:i + train_bs], comps[i:i + train_bs]))
        adv = torch.tensor(advs[i:i + train_bs], device=device)
        ids, mask, pos, labels, K = collate(batch, pad, device)
        if kl_coef > 0:
            with torch.no_grad():
                model.set_adapter('ref', inference_mode=True)
                ref_logp, _ = token_logp(model, ids, mask, pos, labels, K)
                model.set_adapter('default')  # makes only the policy adapter trainable again
        logp, rows = token_logp(model, ids, mask, pos, labels, K)
        loss = -(adv[rows] * logp).sum()
        if kl_coef > 0:
            d = ref_logp - logp
            kl = torch.exp(d) - d - 1
            loss = loss + kl_coef * kl.sum()
            kl_sum += kl.detach().sum().item()
        (loss / total_tokens).backward()
        del logp, loss
    return kl_sum / total_tokens


def collect_onpolicy(model, tok, puzzles, pool, gen_bs):
    """Play train puzzles greedily with the current policy; add every visited, unsolved state to the pool."""
    model.eval()
    envs = BatchedAgentLoop(model, tok, temperature=0.0, batch_size=gen_bs).run(puzzles, progress=False)
    added = 0
    for env in envs:
        for board, _, last_message in env.log:
            t = tech_of(board, env.puzzle)
            if t is not None:
                pool.onpolicy.append({'puzzle': env.puzzle, 'board': board, 'last_message': last_message, 'tech': t})
                added += 1
    return sum(e.success for e in envs), added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', required=True, help='SFT adapter to start from')
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--states', type=int, default=4, help='board states per step')
    ap.add_argument('--group', type=int, default=8, help='completions per state')
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--kl', type=float, default=0.04, help='KL penalty to the starting (SFT) adapter; 0 = off')
    ap.add_argument('--onpolicy-frac', type=float, default=0.4)
    ap.add_argument('--uniform-frac', type=float, default=0.15, help='share of states drawn with the natural technique mix')
    ap.add_argument('--min-weight', type=float, default=0.15, help='floor of the per-technique difficulty weight')
    ap.add_argument('--max-new-tokens', type=int, default=MAX_NEW_TOKENS)
    ap.add_argument('--gen-bs', type=int, default=8)
    ap.add_argument('--train-bs', type=int, default=4)
    ap.add_argument('--pool', type=int, default=20000, help='oracle states in the pool')
    ap.add_argument('--onpolicy-every', type=int, default=100, help='steps between on-policy collections (0 = off)')
    ap.add_argument('--onpolicy-puzzles', type=int, default=8)
    ap.add_argument('--eval-every', type=int, default=100)
    ap.add_argument('--eval-n', type=int, default=300, help='held-out (val split) states for one-step eval')
    ap.add_argument('--solve-every', type=int, default=300, help='steps between full-game solve-rate evals (0 = off)')
    ap.add_argument('--solve-n', type=int, default=50, help='val puzzles played greedily in each solve-rate eval')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if not THINK or OBS_VERSION != 2:
        print('WARNING: run with TANGO_OBS=2 TANGO_THINK=1 to match the thinking SFT adapters')
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, 'grpo_log.jsonl'), 'a')

    tl.load_bank()
    train_puzzles = load_puzzles('train', False, 10 ** 9)
    pool = StatePool(sample_states(train_puzzles, a.pool, seed=a.seed + 1), rng, a.onpolicy_frac, a.uniform_frac,
                     a.min_weight)
    eval_states = sample_states(load_puzzles('val', False, 10 ** 9), a.eval_n, seed=7)
    solve_puzzles = load_puzzles('val', False, a.solve_n, seed=11)
    print('pool:', {t: len(v) for t, v in pool.by_tech.items()}, '| eval states:', len(eval_states))

    model, tok = load_model(adapter=a.adapter, trainable=True)
    tok.padding_side = 'left'
    if a.kl > 0:  # frozen copy of the starting adapter as the KL reference
        model.load_adapter(a.adapter, adapter_name='ref', is_trainable=False)
        model.set_adapter('default')
    for m in model.modules():  # identical sampling and training policy -> exact on-policy gradient
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f'trainable params {sum(p.numel() for p in params) / 1e6:.1f}M', flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    device = model.device

    acc0, by0, _ = one_step_eval(model, tok, eval_states, a.gen_bs)
    best = acc0
    print(f'step 0 one-step {100 * acc0:.1f}% ' + json.dumps({str(k): round(v, 3) for k, v in by0.items()}), flush=True)
    logf.write(json.dumps({'step': 0, 'eval': acc0, 'eval_by_tech': {str(k): v for k, v in by0.items()}}) + '\n')
    best_solve = -1.0

    def solve_eval(step):
        nonlocal best_solve
        ts_ = time.time()
        model.eval()
        envs = BatchedAgentLoop(model, tok, temperature=0.0, batch_size=a.gen_bs).run(solve_puzzles, progress=False)
        rate = sum(e.success for e in envs) / len(envs)
        invalid = sum(e.invalid for e in envs) / max(1, sum(e.steps for e in envs))
        clears = sum(e.clears for e in envs) / len(envs)
        print(f'  solve eval: {sum(e.success for e in envs)}/{len(envs)} = {100 * rate:.0f}% solved, invalid {100 * invalid:.1f}%, '
              f'{clears:.1f} clears/puzzle (best {100 * max(best_solve, 0):.0f}%, {time.time() - ts_:.0f}s)', flush=True)
        logf.write(json.dumps({'step': step, 'solve': rate, 'invalid': invalid, 'clears': clears}) + '\n')
        logf.flush()
        if rate > best_solve:
            best_solve = rate
            model.save_pretrained(os.path.join(a.out, 'best_solve'))

    if a.solve_every:
        solve_eval(0)
    t0 = time.time()
    try:
        for step in range(1, a.steps + 1):
            ts = time.time()
            if a.onpolicy_every and step % a.onpolicy_every == 1:
                tp = time.time()
                solved, added = collect_onpolicy(model, tok, rng.sample(train_puzzles, a.onpolicy_puzzles), pool, a.gen_bs)
                print(f'  on-policy: {solved}/{a.onpolicy_puzzles} solved, {added} states added '
                      f'(pool {len(pool.onpolicy)}, {time.time() - tp:.0f}s)', flush=True)
                ts = time.time()
            states = pool.sample(a.states)
            samples = sample_group(model, tok, states, a.group, a.temperature, a.max_new_tokens, a.gen_bs)
            rewards = [state_reward(text, st) if fin else -1.0 for st, _, text, fin in samples]
            tg = time.time() - ts
            prompts_ids, comps, advs, stats, n_signal = [], [], [], defaultdict(list), 0
            for g in range(len(states)):
                rs = rewards[g * a.group:(g + 1) * a.group]
                mean = sum(rs) / len(rs)
                st = states[g]
                stats[st['tech']].append(np.mean([r == 1.0 for r in rs]))
                pool.update(st['tech'], np.mean([r == 1.0 for r in rs]))
                if max(rs) == min(rs):
                    continue  # no signal in this group
                n_signal += 1
                p_ids = tok(state_prompt(tok, st), add_special_tokens=False)['input_ids']
                for (_, ids, _, _), r in zip(samples[g * a.group:(g + 1) * a.group], rs):
                    prompts_ids.append(p_ids)
                    comps.append(ids)
                    advs.append(r - mean)
            if comps:
                total = sum(len(c) for c in comps)
                kl = policy_loss(model, tok, prompts_ids, comps, advs, total, a.train_bs, device, a.kl)
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
                if math.isfinite(gn):
                    opt.step()
                opt.zero_grad(set_to_none=True)
            else:
                gn, kl = 0.0, 0.0
            lens = [len(ids) for _, ids, _, _ in samples]
            rec = {'step': step, 'reward': float(np.mean(rewards)), 'correct': float(np.mean([r == 1.0 for r in rewards])),
                   'truncated': float(np.mean([not f for *_, f in samples])), 'len': float(np.mean(lens)),
                   'groups_with_signal': n_signal,
                   'grad_norm': gn, 'kl': kl, 'gen_s': tg, 'step_s': time.time() - ts,
                   'by_tech': {str(k): float(np.mean(v)) for k, v in stats.items()}}
            logf.write(json.dumps(rec) + '\n')
            logf.flush()
            print(f"step {step}/{a.steps} reward {rec['reward']:+.2f} correct {100 * rec['correct']:.0f}% "
                  f"signal {rec['groups_with_signal']}/{a.states} len {rec['len']:.0f} trunc {100 * rec['truncated']:.0f}% "
                  f"gn {gn:.2f} kl {kl:.4f} | {rec['step_s']:.0f}s (gen {tg:.0f}s) elapsed {(time.time() - t0) / 3600:.2f}h", flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                acc, by, _ = one_step_eval(model, tok, eval_states, a.gen_bs)
                print(f'  eval one-step {100 * acc:.1f}% (best {100 * best:.1f}%) ' +
                      json.dumps({str(k): round(v, 3) for k, v in by.items()}) +
                      ' | running acc ' + json.dumps({str(k): round(v, 2) for k, v in pool.acc.items()}), flush=True)
                logf.write(json.dumps({'step': step, 'eval': acc, 'eval_by_tech': {str(k): v for k, v in by.items()}}) + '\n')
                model.save_pretrained(os.path.join(a.out, 'last'))
                if a.solve_every and step % a.solve_every == 0:
                    solve_eval(step)
                if acc > best:
                    best = acc
                    model.save_pretrained(a.out)
                    print(f'  new best saved to {a.out}', flush=True)
    except KeyboardInterrupt:
        print('interrupted')
        model.save_pretrained(os.path.join(a.out, 'last'))
    if not os.path.exists(os.path.join(a.out, 'adapter_config.json')):
        model.save_pretrained(a.out)
    print(f'done: best one-step {100 * best:.1f}% (start {100 * acc0:.1f}%), adapter in {a.out}')


if __name__ == '__main__':
    main()
