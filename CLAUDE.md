# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This project simulates and solves the 6x6 "Tango" binary puzzle, then trains neural networks to complete partially filled boards. Cell values are `1` (sun), `0` (moon) and `-1` (empty). A board is valid when:
- every row and every column has exactly three 1s and three 0s,
- no row or column has three equal values in a row,
- every "equal" rule (two adjacent cells must match) and every "opposite" rule (two adjacent cells must differ) holds.

`TangoBoard.check()` in `core.py` is the single source of truth for validity. Training and evaluation use it too.

## Commands

If you need Python, use the virtual environment created with `uv`:

```bash
source .venv/bin/activate
uv run python ...
```

If you need to install something, use

```bash
source .venv/bin/activate
uv pip install ...
```

There is no build step, linter config or test suite. Each script runs directly and uses paths relative to the repo root, so run it from there.

```bash
python export_solutions.py   # brute-force the empty board, write the first 5 solutions to docs/solutions.json
python game.py               # __main__: reduce each solutions/sol_N.pickle to a minimal puzzle -> data/N.pickle + target/N.pickle
python train.py              # __main__: train (main_min) and evaluate (main_test) the models listed in `models = [...]`
python transformer_claude.py # the transformer_*.py files have a small __main__ shape smoke test
```

Pipeline steps and experiments are chosen by editing or uncommenting blocks in the `__main__` sections of `game.py` and `train.py`. These scripts take no CLI arguments.

Dependencies: `requirements.txt` is UTF-16 encoded and lists numpy, scipy, scikit-learn and matplotlib. It does **not** list `torch`, which `train.py`, `model.py`, `loss.py` and `transformer_*.py` need.

## Architecture

### Solver / data generation (`core.py`, `game.py`)
- `core.TangoBoard` holds the 6x6 `int8` board, a list of `fixed_cells` (cells the solver must not change) and the `equal_rules` / `opp_rules` lists (pairs of adjacent `(row, col)` tuples). `fulfill(board, eq_rules, opp_rules)` loads a board. With `board=None` it falls back to interactive `input()` prompts. Applying a rule writes the partner cell's value and marks it fixed.
- `game.recursive_tango` is a backtracking search over positions 0..35 in row-major order. It skips fixed cells and prunes with `valid_partial`, which also applies the rules as it goes. Solutions are returned as deep copies of the board.
- `find_minimum_board` randomly removes 1, 2, 3, … cells from a solved board and re-solves. It stops at the first removal whose puzzle is no longer unique and returns the **last unique** puzzle, so every `data/` puzzle has exactly one solution. `python game.py` seeds `random` with 0 so the run is reproducible.
- Data layout (all `*.pickle`, gitignored; each file is a pickled `TangoBoard`):
  - `solutions/sol_{1..N}.pickle`: every valid empty-rule board (11,222).
  - `data/{i}.pickle`: the reduced puzzle, with `-1` for empty cells.
  - `target/{i}.pickle`: the matching full solution. The pairing between `data/` and `target/` depends on identical filenames.

### Learning (`train.py`, `model.py`, `loss.py`, `transformer_*.py`)
- Every model takes input `[B, 3, 6, 6]` (one-hot channels: exposed sun, exposed moon, hidden) and outputs sigmoid probabilities of shape `[B, 6, 6]`. Anything new added to `model_dict` in `train.py` must follow this contract.
- Two datasets:
  - `TangoDataset` hides random cells from full solutions in `solutions/`. It has no rules, and `num_initial_values` sets how many cells stay exposed.
  - `MinTangoDataset` reads the minimal-puzzle/target pairs from `data/` and `target/`.
- `main` / `main_min` train with `train_test_split(..., random_state=42)` (25% test, then 25% of the rest for validation). `main_test` re-creates the same split to sweep the number of exposed cells.
- Loss = `0.1 * BCE + 0.9 * BoardLoss`. `BoardLoss` penalises row and column counts that differ from 3, but it thresholds at 0.5 with `torch.where`, so that term contributes no gradient. Its consecutive-cells penalty is off by default (`use_constraints=False`).
- `train_model` keeps the model with the best validation loss and halves the learning rate (recreating Adam) after every 5 non-improving epochs. Ctrl-C stops training early and still returns the best model.
- "Board accuracy" counts a prediction as correct when it passes `TangoBoard.check()`. It does not require an exact match with the target, because several valid completions can exist.
- `EnsembleCNN` = N `TangoCNN` experts mixed by a `MOECNN` gating network (softmax weights `alpha`). `test_model` has an ensemble-specific branch that writes a histogram of expert usage to `images/hist_moe.png`.
- `transformer_chatgpt.py`, `transformer_claude.py` and `transformer_deepseek.py` are alternative transformer architectures, kept side by side for comparison. `TangoTransformer` in `model.py` is the in-house encoder/decoder version.
- Outputs:
  - checkpoints: `models/tango_{model_type}_model.pth` (gitignored)
  - plots: `images/tango_{model_type}_{training_history,predictions}.png`

### Web demo (`docs/`)
A static GitHub Pages site (`index.html`, `game.js`, `style.css`) loads `docs/solutions.json` (a list of 6x6 arrays) and lets you play one random solution. Regenerate the JSON with `export_solutions.py`.

### LLM agent (`tango_logic.py`, `make_rule_puzzles.py`, `tango_env.py`, `make_sft_data.py`, `train_llm.py`, `eval_llm.py`)
Fine-tunes `ibm-granite/granite-4.0-350m` (LoRA) to solve Tango by calling tools (`place_sun`, `place_moon`, `clear_cell`, `check_board`, 1-based coordinates). Dependencies: `requirements-llm.txt`; on a Pascal GPU (GTX 10xx) install torch from the cu126 index. Run everything from the repo root, in this order:

```bash
python tango_logic.py          # self-test: bank has 11,222 boards; deduction solver check
python make_rule_puzzles.py 2  # -> llm_data/puzzles.jsonl (+ split.json); 2 puzzles per solution
python tango_env.py            # self-test: oracle replay solves all, error paths, parser round trip
python make_sft_data.py        # -> llm_data/sft_{train,val}.jsonl
python train_llm.py sft        # -> models/llm/granite350m_sft (LoRA adapter); ~4 h/epoch on a GTX 1050
python eval_llm.py --adapter models/llm/granite350m_sft --n 200   # solve rate in the agent loop
python eval_llm.py --adapter ... --one-step 400                  # greedy single moves on test states, by technique
python grpo.py --adapter <thinking SFT adapter> --out models/llm/grpo_t2   # RL on single moves (needs TANGO_OBS=2 TANGO_THINK=1)
```

- `solutions_bank.npy` stacks all 11,222 `solutions/` boards. `count_solutions()` filters it with numpy masks, which replaces the slow `game.recursive_tango` for uniqueness checks. Row `i` of the bank is `sol_{i+1}`, which is also `target/{i}`.
- **`data/` was regenerated on 2026-11-19.** Before that, `game.find_minimum_board` returned the board from the removal that *broke* uniqueness, so most `data/` puzzles had 2+ solutions. The old set is kept in `data_ambiguous_bak/` + `target_ambiguous_bak/` (gitignored). **Every CNN/transformer result obtained before this date was trained and scored on the ambiguous set and is invalid; retrain before comparing.** The LLM pipeline still generates its own puzzles (with rules) in `llm_data/`. `eval_llm.py --legacy` plays the regenerated `data/` puzzles, scored by `check()` like the CNN's board accuracy. `python tango_logic.py` verifies that all of them are unique.
- `tango_logic.next_deduction` is the explaining oracle (techniques 1-5: rules, line counts, pairs/sandwiches, counting with rule pairs, one-step contradiction). It labels SFT data and DAgger states. Every deduction is asserted against the known solution.
- **Never call `TangoBoard.fulfill()` to build a board you are about to `check()`**: it applies the rules to every fixed cell and overwrites partner cells, hiding rule violations. `tango_logic.check_solved` builds the board directly.
- The agent is Markov: each turn the prompt is rebuilt from the current board, rules and last result (about 320 tokens), and the template's `<tools>` block is dropped in favour of a compact system prompt. Train/eval split is by solution board, using the same `train_test_split` + `os.listdir('data')` order as `train.main_min`, so test solutions match the CNN's.
- Env vars select the format and must match between data generation, training and evaluation: `TANGO_OBS=2` (row+column views, the format used by every adapter since v2) and `TANGO_THINK=1` (thinking). In thinking mode the answer is a `<think>` block (written by `tango_logic.think_trace`: problems, then techniques 1-5 in order with `none` for those that don't apply, the winning candidates, and the move) followed by the tool call. `parse_completion` ignores everything before `</think>`, so only the tool call is scored. SFT files get a `_t` suffix (`llm_data/sft_v2_t_*.jsonl`).
- `grpo.py` is per-move GRPO (Dr. GRPO style: advantage = reward - group mean, token-level normalisation, k3 KL (default 0.04) to the frozen SFT adapter loaded as a second PEFT adapter 'ref', dropout off so sampling = training policy). The reward is `tango_env.score_call` on the tool call only (+1 correct move or fix, -0.5 useless, -1 wrong/invalid/truncated). Episode reward ("solved") is not used because ~2% solve rate gives no signal. States come from oracle trajectories and on-policy play, sampled per technique with weight ~ (1 - running accuracy). It logs to `<out>/grpo_log.jsonl`, saves the best one-step adapter in `<out>`, the best full-puzzle solve rate (50 val puzzles every 300 steps) in `<out>/best_solve` and the latest in `<out>/last` (also on Ctrl-C). Finding so far: GRPO raises one-step accuracy (83% -> 93%) but not the solve rate (8% -> 8%).
- `python plot_llm.py <train_llm log> <out>/grpo_log.jsonl --term` draws the curves in the terminal (plotext 5.3.2); without `--term` it writes PNGs to `images/`.
- Multiprocessing uses Python 3.14's forkserver: scripts that call `make_sft_data.build`/`sample_states` must be files with a `__main__` guard, not stdin.
- Training is fp32 + LoRA (fp16 is only ~20% faster on a GTX 1050), loss on completion tokens only, left-padded batches with `logits_to_keep` to avoid materialising the 100k-vocab logits.
