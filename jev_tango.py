"""Tango with a Jev-style decision model (lostargon/Tiny-Jev, Qwen3-0.6B + 1-dim scoring head): no text generation.

Each turn is one Choice question: the state is the board (v2 row/column view, rules, problems, last result) and the
options are every legal move ("(2,3) sun", "(2,3) moon" for empty cells, "clear (4,1)" for the player's cells).
The model scores all options in one forward pass; the agent plays the argmax.

Training target (soft cross-entropy): uniform over every move logic forces now (all technique 1-4 deductions, or all
technique-5 contradictions if there are none); if the board holds wrong placements, uniform over clearing them.

  python jev_tango.py pilot                     # 2.2k train states, 1 epoch, then one-step (400 test states) + 100 test games
  python jev_tango.py pilot --zero-shot-eval    # also score the untouched model first
  python jev_tango.py eval --adapter models/llm/jev_pilot --games 100

The model class is copied from lostargon/Tiny-Jev's modeling_tiny_jev.py (Apache-2.0, pinned commit below) so no
remote code runs. Log lines follow train_llm.py's format, so `python plot_llm.py llm_data/jev_pilot.log --term` works
("token-acc" there is the top-1 move accuracy on validation states).
"""
import os

os.environ.setdefault('TANGO_OBS', '2')  # the observation format must be chosen before tango_env is imported
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import tango_logic as tl  # noqa: E402
from tango_env import EMPTY, N, TangoEnv, render_observation, score_call  # noqa: E402

JEV_ID = 'lostargon/Tiny-Jev'
JEV_REV = '62449fb3272d68fb8c8fe8a33082566643a76d0b'

RULES = ("Tango puzzle, 6x6 grid of suns (S) and moons (M). Every row and every column has exactly 3 suns and 3 moons. "
         "No row or column has three equal symbols in a row. Cells joined by '=' hold the same symbol; cells joined by "
         "'x' hold different symbols. Cells marked '*' are givens and never change. Coordinates are (row,col) from 1. "
         "The board is shown as rows (R) and columns (C) with their sun/moon counts.\n")
QUESTION = ("Which move is forced by the rules right now? Pick a placement that logic forces, "
            "or, if a placed cell is wrong, clear it.")


# ---- model (copied from modeling_tiny_jev.py) -------------------------------------------------------------------
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config  # noqa: E402
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model, Qwen3PreTrainedModel  # noqa: E402


class TinyJevConfig(Qwen3Config):
    model_type = 'tiny_jev'

    def __init__(self, temperature=1.0, opt_token='<opt>', cue=' - correct?', **kwargs):
        super().__init__(**kwargs)
        self.temperature = temperature
        self.opt_token = opt_token
        self.cue = cue


class TinyJevModel(Qwen3PreTrainedModel):
    config_class = TinyJevConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3Model(config)
        self.head = nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask, opt_positions):
        """Raw option logits [B, O] (unmasked; callers mask padded options)."""
        h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        g = torch.gather(h, 1, opt_positions.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        g = F.layer_norm(g.float(), (h.shape[-1],)).to(self.head.weight.dtype)
        return self.head(g).float().squeeze(-1) / self.config.temperature


def load_jev(adapter=None, trainable=False, device='cuda'):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    path = snapshot_download(JEV_ID, revision=JEV_REV)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    model = TinyJevModel.from_pretrained(path, dtype=torch.float32, trust_remote_code=False)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    elif trainable:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, modules_to_save=['head'],
                         target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
        model = get_peft_model(model, cfg)
    if trainable:
        base = model.get_base_model() if hasattr(model, 'get_base_model') else model
        base.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model.to(device), tok


# ---- Tango <-> Choice question ----------------------------------------------------------------------------------
def legal_options(board, givens):
    """[(text, call)] for every legal move: place sun/moon on empty cells, clear the player's own cells."""
    out = []
    for r in range(N):
        for c in range(N):
            if givens[r, c] != EMPTY:
                continue
            name, args = tl.cell_name((r, c)), {'row': r + 1, 'col': c + 1}
            if board[r, c] == EMPTY:
                out.append((f'{name} sun', {'name': 'place_sun', 'arguments': args}))
                out.append((f'{name} moon', {'name': 'place_moon', 'arguments': args}))
            else:
                out.append((f'clear {name}', {'name': 'clear_cell', 'arguments': args}))
    return out


def good_moves(board, puzzle):
    """Calls the oracle accepts now, as a set of (name, r, c): clears of wrong cells, else all forced placements."""
    givens = np.array(puzzle['givens'], dtype=np.int8)
    solution = np.array(puzzle['solution'], dtype=np.int8)
    eq, opp = tl.norm_rules(puzzle['eq_rules']), tl.norm_rules(puzzle['opp_rules'])
    wrong = [(r, c) for r in range(N) for c in range(N)
             if givens[r, c] == EMPTY and board[r, c] != EMPTY and board[r, c] != solution[r, c]]
    if wrong:
        viols = tl.find_violations(board, eq, opp)
        visible = [(r, c) for r, c in wrong if any(tl.cell_name((r, c)) in v for v in viols)]
        return {('clear_cell', r, c) for r, c in (visible or wrong)}
    moves = {(r, c, v) for _, r, c, v, _ in tl.simple_deductions(board, eq, opp)}
    if not moves:  # technique 5: every cell whose one value leads to a contradiction
        for r, c in zip(*np.where(board == EMPTY)):
            for v in (1, 0):
                nb = board.copy()
                nb[r, c] = v
                if tl.propagate(nb, eq, opp)[1]:
                    moves.add((int(r), int(c), 1 - v))
    for r, c, v in moves:
        assert solution[r, c] == v, 'deduction contradicts the solution'
    return {('place_sun' if v == 1 else 'place_moon', r, c) for r, c, v in moves}


def state_text(board, puzzle, last_message):
    givens = np.array(puzzle['givens'], dtype=np.int8)
    return RULES + render_observation(board, givens, tl.norm_rules(puzzle['eq_rules']),
                                      tl.norm_rules(puzzle['opp_rules']), last_message)


def encode(tok, cfg, state, options, max_len=4096):
    """Tiny-Jev's prompt layout; returns (ids, positions of the cue token before each <opt>)."""
    ids_of = lambda t: tok(t, add_special_tokens=False)['input_ids']  # noqa: E731
    opt_id = tok.convert_tokens_to_ids(cfg.opt_token)
    ids = ids_of('<state>\n') + ids_of(state) + ids_of('\n</state>\n<question>\n' + QUESTION + '\n</question>\n<options>\n')
    pos = []
    for o in options:
        t = ids_of(o + cfg.cue)
        ids += t
        pos.append(len(ids) - 1)
        ids += [opt_id] + ids_of('\n')
    ids += ids_of('</options>')
    assert len(ids) <= max_len
    return ids, pos


def make_example(tok, cfg, board, puzzle, last_message, tech=None):
    givens = np.array(puzzle['givens'], dtype=np.int8)
    opts = legal_options(board, givens)
    good = good_moves(board, puzzle)
    target = [1.0 if (call['name'], call['arguments']['row'] - 1, call['arguments']['col'] - 1) in good else 0.0
              for _, call in opts]
    if not any(target):
        return None
    ids, pos = encode(tok, cfg, state_text(board, puzzle, last_message), [o for o, _ in opts])
    s = sum(target)
    return {'ids': ids, 'pos': pos, 'target': [t / s for t in target], 'calls': [c for _, c in opts],
            'board': board, 'puzzle': puzzle, 'tech': tech}



def build_examples(tok, cfg, states):
    out = []
    for st in states:
        ex = make_example(tok, cfg, st['board'], st['puzzle'], st['last_message'], st['tech'])
        if ex:
            out.append(ex)
    return out


def collate(batch, pad_id, device='cuda'):
    L, O = max(len(e['ids']) for e in batch), max(len(e['pos']) for e in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    att = torch.zeros_like(ids)
    pos = torch.zeros((len(batch), O), dtype=torch.long)
    mask = torch.zeros((len(batch), O), dtype=torch.bool)
    tgt = torch.zeros((len(batch), O))
    for i, e in enumerate(batch):
        ids[i, :len(e['ids'])] = torch.tensor(e['ids'])
        att[i, :len(e['ids'])] = 1
        pos[i, :len(e['pos'])] = torch.tensor(e['pos'])
        mask[i, :len(e['pos'])] = True
        tgt[i, :len(e['pos'])] = torch.tensor(e['target'])
    return ids.to(device), att.to(device), pos.to(device), mask.to(device), tgt.to(device)


def masked_logits(model, ids, att, pos, mask):
    return model(ids, att, pos).masked_fill(~mask, -1e4)


def token_chunks(items, length, budget):
    """Split items (in order) into batches whose padded size, n * max length, stays within `budget` tokens."""
    out, cur, longest = [], [], 0
    for x in items:
        L = length(x)
        if cur and (len(cur) + 1) * max(longest, L) > budget:
            out.append(cur)
            cur, longest = [], 0
        cur.append(x)
        longest = max(longest, L)
    return out + ([cur] if cur else [])


EVAL_TOKENS = 2400  # 4 GB card: ~2 long boards per eval batch while training state is resident


# ---- evaluation -----------------------------------------------------------------------------------------------
@torch.no_grad()
def score_examples(model, tok, examples, budget=EVAL_TOKENS):
    """(mean soft-CE loss, top-1 accuracy, per-example reward of the argmax move)."""
    model.eval()
    torch.cuda.empty_cache()
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]['ids']))
    res = {}
    for idx in token_chunks(order, lambda i: len(examples[i]['ids']), budget):
        batch = [examples[i] for i in idx]
        ids, att, pos, mask, tgt = collate(batch, tok.pad_token_id)
        logits = masked_logits(model, ids, att, pos, mask)
        loss = -(tgt * F.log_softmax(logits, -1)).sum(-1)
        top = logits.argmax(-1).tolist()
        for i, e, l, t in zip(idx, batch, loss.tolist(), top):
            p = e['puzzle']
            res[i] = (l, score_call(e['calls'][t], e['board'], np.array(p['givens'], dtype=np.int8),
                                    np.array(p['solution'], dtype=np.int8)))
    losses = [res[i][0] for i in range(len(examples))]
    rewards = [res[i][1] for i in range(len(examples))]
    return float(np.mean(losses)), float(np.mean([r == 1.0 for r in rewards])), rewards


def one_step_report(model, tok, examples, label, log):
    loss, acc, rewards = score_examples(model, tok, examples)
    by = defaultdict(list)
    for e, r in zip(examples, rewards):
        by[e['tech']].append(r == 1.0)
    log(f"=== {label} | one-step on {len(examples)} test states: {100 * acc:.1f}% correct (soft-CE {loss:.3f}) ===")
    log("by technique: " + ", ".join(f"{k}: {100 * np.mean(v):.0f}% (n={len(v)})"
                                     for k, v in sorted(by.items(), key=lambda kv: str(kv[0]))))
    return acc


@torch.no_grad()
def play(model, tok, puzzles, budget=EVAL_TOKENS, log=print):
    """Greedy agent: each turn the argmax option among the legal moves. Same TangoEnv/budget as eval_llm.py."""
    model.eval()
    cfg = (model.get_base_model() if hasattr(model, 'get_base_model') else model).config
    envs = [TangoEnv(p) for p in puzzles]
    t0, turn = time.time(), 0
    while True:
        live = [e for e in envs if not e.done]
        if not live:
            break
        enc = []
        for e in live:
            opts = legal_options(e.board, e.givens)
            ids, pos = encode(tok, cfg, state_text(e.board, e.puzzle, e.last_message), [o for o, _ in opts])
            enc.append((e, {'ids': ids, 'pos': pos, 'target': [0.0] * len(pos), 'calls': [c for _, c in opts]}))
        enc.sort(key=lambda x: len(x[1]['ids']))
        for part in token_chunks(enc, lambda x: len(x[1]['ids']), budget):
            chunk, batch = [x[0] for x in part], [x[1] for x in part]
            ids, att, pos, mask, _ = collate(batch, tok.pad_token_id)
            top = masked_logits(model, ids, att, pos, mask).argmax(-1).tolist()
            for e, b, t in zip(chunk, batch, top):
                e.step(b['calls'][t])
        turn += 1
        if turn % 10 == 0:
            log(f"  turn {turn}: {sum(e.done for e in envs)}/{len(envs)} done, "
                f"{sum(e.success for e in envs)} solved ({time.time() - t0:.0f}s)")
    return [e.result() for e in envs]


# ---- training -------------------------------------------------------------------------------------------------
def train(model, tok, train_ex, val_ex, out, log, epochs=1, lr=2e-4, bs=1, accum=16, eval_every=25):
    params = [p for p in model.parameters() if p.requires_grad]
    log(f"{len(train_ex)} train / {len(val_ex)} val examples, trainable params {sum(p.numel() for p in params) / 1e6:.1f}M, "
        f"mean tokens {np.mean([len(e['ids']) for e in train_ex]):.0f}, mean options {np.mean([len(e['pos']) for e in train_ex]):.0f}")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total = math.ceil(len(train_ex) / (bs * accum)) * epochs
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    rng = random.Random(0)
    step, best, t0 = 0, float('inf'), time.time()
    for ep in range(epochs):
        order = list(range(len(train_ex)))
        rng.shuffle(order)
        batches = [order[i:i + bs] for i in range(0, len(order), bs)]
        loss_sum, n_seen = 0.0, 0
        for bi, b in enumerate(batches):
            model.train()
            ids, att, pos, mask, tgt = collate([train_ex[i] for i in b], tok.pad_token_id)
            logits = masked_logits(model, ids, att, pos, mask)
            loss = -(tgt * F.log_softmax(logits, -1)).sum(-1).mean()
            (loss / accum).backward()
            loss_sum += loss.item()  # .item(), not `+= loss`: accumulating the tensor would keep every graph alive
            n_seen += 1
            del ids, att, pos, mask, tgt, logits, loss  # free the last batch before a possible eval pass
            if (bi + 1) % accum == 0 or bi == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                log(f"ep {ep} step {step}/{total} loss {loss_sum / n_seen:.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"| {time.time() - t0:.0f}s")
                loss_sum, n_seen = 0.0, 0
                if step % eval_every == 0 or step == total:
                    vl, va, _ = score_examples(model, tok, val_ex)
                    log(f"  val loss {vl:.4f} token-acc {va:.4f}")
                    if vl < best:
                        best = vl
                        model.save_pretrained(out)
                        log(f"  saved to {out}")
    log(f"done: best val loss {best:.4f}, {(time.time() - t0) / 3600:.2f} h")


def summarize_games(results, label, log):
    ok = [r for r in results if r['success'] and r['givens_intact']]
    steps = sum(r['steps'] for r in results)
    log(f"=== {label}: solved {len(ok)}/{len(results)} = {100 * len(ok) / len(results):.1f}% ===")
    log(f"clear_cell used {sum(r['clears'] for r in results)} times over {steps} moves")
    for key in ('n_rules',):
        g = defaultdict(list)
        for r in results:
            g[r[key]].append(r['success'] and r['givens_intact'])
        log(f"by {key}: " + ", ".join(f"{k}: {100 * np.mean(v):.0f}% (n={len(v)})" for k, v in sorted(g.items())))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['pilot', 'eval'])
    ap.add_argument('--adapter', default=None)
    ap.add_argument('--out', default='models/llm/jev_pilot')
    ap.add_argument('--n-train', type=int, default=2200)
    ap.add_argument('--n-val', type=int, default=150)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--one-step', type=int, default=400)
    ap.add_argument('--games', type=int, default=100)
    ap.add_argument('--zero-shot-eval', action='store_true')
    a = ap.parse_args()

    def log(msg):
        print(msg, flush=True)

    from eval_llm import load_puzzles
    from make_sft_data import sample_states
    tl.load_bank()
    test_states = sample_states(load_puzzles('test', False, 10 ** 9), a.one_step, seed=123) if a.one_step else []
    model, tok = load_jev(a.adapter if a.mode == 'eval' else None, trainable=(a.mode == 'pilot'))
    cfg = (model.get_base_model() if hasattr(model, 'get_base_model') else model).config
    test_ex = build_examples(tok, cfg, test_states)
    log(f"{len(test_ex)} one-step test examples")

    if a.mode == 'pilot':
        if a.zero_shot_eval:
            with model.disable_adapter():
                one_step_report(model, tok, test_ex, 'Tiny-Jev zero-shot', log)
        tr = sample_states(load_puzzles('train', False, 10 ** 9), a.n_train, seed=1)
        va = sample_states(load_puzzles('val', False, 10 ** 9), a.n_val, seed=2)
        train(model, tok, build_examples(tok, cfg, tr), build_examples(tok, cfg, va), a.out, log,
              epochs=a.epochs, lr=a.lr)
        del model
        torch.cuda.empty_cache()
        model, tok = load_jev(a.out)
        a.adapter = a.out
    if test_ex:
        one_step_report(model, tok, test_ex, a.adapter or 'Tiny-Jev zero-shot', log)
    if a.games:
        res = play(model, tok, load_puzzles('test', False, a.games), log=log)
        summarize_games(res, f"{a.adapter or 'Tiny-Jev zero-shot'} | {a.games} test puzzles | greedy", log)
