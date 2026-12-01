"""Plot LLM training curves from the logs that train_llm.py / grpo.py already write.

  python plot_llm.py llm_data/pilot_v2.log llm_data/pilot_v2_t.log     # SFT runs -> images/llm_sft.png
  python plot_llm.py models/llm/grpo_t1/grpo_log.jsonl                # GRPO run -> images/llm_grpo.png
  python plot_llm.py models/llm/grpo_t1/grpo_log.jsonl --watch 300    # re-render every 5 minutes
  python plot_llm.py llm_data/think_rl.log models/llm/grpo_t1/grpo_log.jsonl --term   # draw in the terminal (ssh)

SFT logs are the stdout of train_llm.py ("ep 0 step 40/137 loss 0.0857 ..." and "val loss ... token-acc ...").
"""
import argparse
import json
import os
import re
import time

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']  # fixed categorical order
TEXT, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def style(ax, title, ylabel=None):
    ax.set_title(title, loc='left', fontsize=11, color=TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#bdbdbd')
    ax.tick_params(colors=MUTED, labelsize=8)


def label_end(ax, x, y, text, color):
    """Direct label at the end of a line (text in text ink, small colored marker carries identity)."""
    ax.plot([x], [y], 'o', color=color, markersize=5)
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8, color=TEXT)


def parse_sft(path):
    steps, loss, vsteps, vloss, vacc = [], [], [], [], []
    last = 0
    for line in open(path, errors='ignore'):
        m = re.search(r'step (\d+)/\d+ loss ([\d.]+)', line)
        if m:
            last = int(m.group(1))
            steps.append(last)
            loss.append(float(m.group(2)))
        m = re.search(r'val loss ([\d.]+) token-acc ([\d.]+)', line)
        if m:
            vsteps.append(last)
            vloss.append(float(m.group(1)))
            vacc.append(float(m.group(2)))
    return steps, loss, vsteps, vloss, vacc


def plot_sft(paths, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for i, path in enumerate(paths[:len(SERIES)]):
        name = os.path.splitext(os.path.basename(path))[0]
        s, l, vs, vl, _ = parse_sft(path)
        c = SERIES[i]
        if s:
            axes[0].plot(s, l, color=c, linewidth=2, label=name)
        if vs:
            axes[1].plot(vs, vl, color=c, linewidth=2, marker='o', markersize=5, label=name)
            label_end(axes[1], vs[-1], vl[-1], f'{name} {vl[-1]:.4f}', c)
    style(axes[0], 'Train loss (completion tokens)', 'cross-entropy')
    style(axes[1], 'Validation loss', 'cross-entropy')
    axes[0].set_yscale('log')
    for ax in axes:
        ax.set_xlabel('optimizer step', color=MUTED, fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc='upper right')
    fig.savefig(out, dpi=130, facecolor='white')
    plt.close(fig)


def rolling(y, k=20):
    y = np.asarray(y, dtype=float)
    if len(y) < 2:
        return y
    k = max(1, min(k, len(y)))
    c = np.cumsum(np.insert(y, 0, 0.0))
    out = np.empty_like(y)
    for i in range(len(y)):
        lo = max(0, i + 1 - k)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def plot_grpo(path, out):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    train = [r for r in recs if 'reward' in r]
    evals = [r for r in recs if 'eval' in r]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    title = os.path.dirname(path) or path
    fig.suptitle(f'GRPO: {title}', x=0.01, ha='left', fontsize=12, color=TEXT)

    ax = axes[0, 0]
    if train:
        x = [r['step'] for r in train]
        ax.plot(x, [r['reward'] for r in train], color=SERIES[0], alpha=0.25, linewidth=1)
        ax.plot(x, rolling([r['reward'] for r in train]), color=SERIES[0], linewidth=2)
        ax.axhline(0, color='#9e9e9e', linewidth=1)
    style(ax, 'Mean reward per step (thin = raw, thick = 20-step mean)', 'reward (-1 to +1)')

    ax = axes[0, 1]
    if train:
        ax.plot(x, rolling([100 * r['correct'] for r in train]), color=SERIES[0], linewidth=2)
        label_end(ax, x[-1], rolling([100 * r['correct'] for r in train])[-1], 'sampled moves correct', SERIES[0])
    style(ax, 'Sampled moves correct, 20-step mean (training states)', '%')

    ax = axes[1, 0]
    if train:
        ax.plot(x, rolling([r['len'] for r in train]), color=SERIES[0], linewidth=2)
        tr = rolling([100 * r['truncated'] for r in train])
        label_end(ax, x[-1], rolling([r['len'] for r in train])[-1],
                  f"{rolling([r['len'] for r in train])[-1]:.0f} tok, {tr[-1]:.0f}% truncated", SERIES[0])
    style(ax, 'Completion length, 20-step mean', 'tokens')

    ax = axes[1, 1]
    if evals:
        ex = [r['step'] for r in evals]
        techs = sorted({k for r in evals for k in r['eval_by_tech']}, key=lambda t: (t == 'fix', t))
        ax.plot(ex, [100 * r['eval'] for r in evals], color=TEXT, linewidth=2.5, marker='o', markersize=6)
        label_end(ax, ex[-1], 100 * evals[-1]['eval'], f"all {100 * evals[-1]['eval']:.1f}%", TEXT)
        for i, t in enumerate(techs):
            ys = [100 * r['eval_by_tech'].get(t, np.nan) for r in evals]
            lab = 'fix' if t == 'fix' else f'tech {t}'
            ax.plot(ex, ys, color=SERIES[i % len(SERIES)], linewidth=2, marker='o', markersize=5, label=lab)
        ax.legend(frameon=False, fontsize=8, ncol=3, loc='lower right')
    style(ax, 'Held-out one-step accuracy (greedy), by technique', '%')
    for a in axes.flat:
        a.set_xlabel('GRPO step', color=MUTED, fontsize=9)
    fig.savefig(out, dpi=130, facecolor='white')
    plt.close(fig)


TERM_COLORS = ['blue', 'orange', 'cyan', 'yellow', 'magenta', 'green']


def term_sft(paths):
    import plotext as plt_
    plt_.clf()
    plt_.theme("clear")
    plt_.subplots(1, 2)
    for col, (title, idx) in enumerate((('Train loss (log scale)', 1), ('Validation loss', 3)), start=1):
        plt_.subplot(1, col)
        plt_.title(title)
        for i, path in enumerate(paths[:len(TERM_COLORS)]):
            d = parse_sft(path)
            x, y = (d[0], d[1]) if idx == 1 else (d[2], d[3])
            if x:
                plt_.plot(x, y, label=os.path.splitext(os.path.basename(path))[0], color=TERM_COLORS[i],
                          marker='braille' if idx == 1 else 'dot')
        if idx == 1:
            plt_.yscale('log')
        plt_.xlabel('optimizer step')
    plt_.plotsize(None, 20)
    plt_.show()
    for path in paths:
        s, l, vs, vl, va = parse_sft(path)
        if s:
            print(f"{path}: step {s[-1]}, train loss {l[-1]:.4f}" +
                  (f", val loss {vl[-1]:.4f} (best {min(vl):.4f}), token-acc {va[-1]:.4f}" if vl else ''))


def term_grpo(path):
    import plotext as plt_
    recs = [json.loads(l) for l in open(path) if l.strip()]
    train = [r for r in recs if 'reward' in r]
    evals = [r for r in recs if 'eval' in r]
    plt_.clf()
    plt_.theme("clear")
    plt_.subplots(2, 2)
    x = [r['step'] for r in train]
    panels = [('Reward, 20-step mean', [r['reward'] for r in train]),
              ('Sampled moves correct %, 20-step mean', [100 * r['correct'] for r in train]),
              ('Completion length (tokens), 20-step mean', [r['len'] for r in train])]
    for k, (title, y) in enumerate(panels):
        plt_.subplot(1 + k // 2, 1 + k % 2)
        plt_.title(title)
        if x:
            plt_.plot(x, list(rolling(y)), color='blue', marker='braille')
    plt_.subplot(2, 2)
    plt_.title('Held-out one-step accuracy %')
    if evals:
        ex = [r['step'] for r in evals]
        plt_.plot(ex, [100 * r['eval'] for r in evals], label='all', color='white', marker='dot')
        techs = sorted({k for r in evals for k in r['eval_by_tech']}, key=lambda t: (t == 'fix', t))
        for i, t in enumerate(techs):
            plt_.plot(ex, [100 * r['eval_by_tech'].get(t, float('nan')) for r in evals],
                      label='fix' if t == 'fix' else f'tech {t}', color=TERM_COLORS[i % len(TERM_COLORS)], marker='dot')
    plt_.plotsize(None, 36)
    plt_.show()
    if train:
        last = train[-1]
        print(f"{path}: step {last['step']}, reward {np.mean([r['reward'] for r in train[-20:]]):+.2f} (20-step mean), "
              f"{last['step_s']:.0f}s/step" +
              (f", KL to SFT {np.mean([r.get('kl', 0) for r in train[-20:]]):.4f}" if 'kl' in last else '') +
              f", grad norm {np.mean([r['grad_norm'] for r in train[-20:]]):.2f}")
    solves = [r for r in recs if 'solve' in r]
    if solves:
        print('solve rate (val games): ' + ', '.join(f"step {r['step']}: {100 * r['solve']:.0f}% "
                                                     f"(invalid {100 * r['invalid']:.0f}%, {r['clears']:.1f} clears)" for r in solves))
    if evals:
        e = evals[-1]
        print(f"eval at step {e['step']}: {100 * e['eval']:.1f}% (start {100 * evals[0]['eval']:.1f}%, "
              f"best {100 * max(r['eval'] for r in evals):.1f}%) | " +
              ", ".join(f"{k}: {100 * v:.0f}%" for k, v in e['eval_by_tech'].items()))


def render_term(paths):
    sft = [p for p in paths if not p.endswith('.jsonl')]
    if sft:
        term_sft(sft)
    for p in paths:
        if p.endswith('.jsonl'):
            if os.path.exists(p):
                term_grpo(p)
            else:
                print(f'{p}: not created yet')


def render(paths):
    os.makedirs('images', exist_ok=True)
    grpo = [p for p in paths if p.endswith('.jsonl')]
    sft = [p for p in paths if not p.endswith('.jsonl')]
    for p in grpo:
        name = os.path.basename(os.path.dirname(p)) or 'grpo'
        out = f'images/llm_grpo_{name}.png'
        plot_grpo(p, out)
        print('wrote', out)
    if sft:
        plot_sft(sft, 'images/llm_sft.png')
        print('wrote images/llm_sft.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--watch', type=int, default=0, help='re-render every N seconds')
    ap.add_argument('--term', action='store_true', help='draw in the terminal with plotext instead of PNG files')
    a = ap.parse_args()
    draw = render_term if a.term else render
    draw(a.paths)
    while a.watch:
        time.sleep(a.watch)
        if a.term:
            print('\033[2J\033[H', end='')
        draw(a.paths)
