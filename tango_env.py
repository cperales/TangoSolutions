"""Tango as a tool-calling environment for an LLM agent.

The agent is *Markov*: every turn the prompt is rebuilt from the current board, the rules and the
last environment message (no growing chat history), so prompts stay ~400-600 tokens.

Tools (1-based coordinates): place_sun, place_moon, clear_cell, check_board.
The model answers with a short reason line (or, with TANGO_THINK=1, a <think> block) followed by
ONE Granite-style tool call:
    <tool_call>\n{"name": "place_sun", "arguments": {"row": 1, "col": 2}}\n</tool_call>
"""
import json
import os
import re

import numpy as np

import tango_logic as tl

N = tl.N
EMPTY = tl.EMPTY

_COORD = {"type": "integer", "minimum": 1, "maximum": 6}
TOOLS = [
    {"type": "function", "function": {
        "name": "place_sun", "description": "Put a sun in an empty or placed (non-given) cell.",
        "parameters": {"type": "object", "properties": {"row": {**_COORD, "description": "row 1-6"},
                                                        "col": {**_COORD, "description": "column 1-6"}},
                       "required": ["row", "col"]}}},
    {"type": "function", "function": {
        "name": "place_moon", "description": "Put a moon in an empty or placed (non-given) cell.",
        "parameters": {"type": "object", "properties": {"row": {**_COORD, "description": "row 1-6"},
                                                        "col": {**_COORD, "description": "column 1-6"}},
                       "required": ["row", "col"]}}},
    {"type": "function", "function": {
        "name": "clear_cell", "description": "Remove a placed symbol (givens cannot be removed).",
        "parameters": {"type": "object", "properties": {"row": {**_COORD, "description": "row 1-6"},
                                                        "col": {**_COORD, "description": "column 1-6"}},
                       "required": ["row", "col"]}}},
    {"type": "function", "function": {
        "name": "check_board", "description": "Check whether the board is solved.",
        "parameters": {"type": "object", "properties": {}}}},
]

SYSTEM_PROMPT = (
    "You solve Tango, a 6x6 puzzle with suns (S) and moons (M). Rules: every row and every column "
    "has exactly 3 suns and 3 moons; no row or column has three equal symbols in a row; cells joined "
    "by '=' must hold the same symbol; cells joined by 'x' must hold different symbols. Cells marked "
    "'*' are givens and cannot be changed. Coordinates are (row,col), starting at 1. "
    "Tools: place_sun(row, col), place_moon(row, col), clear_cell(row, col), check_board(). "
    "Each turn, write one short sentence explaining the next forced move, then make exactly one tool call: "
    '<tool_call>{"name": "place_sun", "arguments": {"row": 1, "col": 2}}</tool_call>'
)


# Observation format. 1 = single text grid (original). 2 = explicit row and column views with
# sun/moon counts plus a list of the empty cells (a 350M model cannot reliably read columns/empties
# off a space-aligned grid: v1 moves hit a given or no-op cell ~50% of the time).
OBS_VERSION = int(os.environ.get('TANGO_OBS', '1'))
if OBS_VERSION == 2:
    SYSTEM_PROMPT += (" The board is shown twice, as rows (R) and as columns (C), each with its sun/moon count, "
                      "followed by the list of empty cells. Only choose a cell from that list.")

# Thinking mode (TANGO_THINK=1): the answer is a <think> block with the step-by-step check (written by
# tango_logic.think_trace in the SFT data) followed directly by the tool call. Only the tool call is
# scored, both in eval_llm.py and in the GRPO reward.
THINK = os.environ.get('TANGO_THINK', '0') == '1'
if THINK:
    SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
        "Each turn, write one short sentence explaining the next forced move, then make exactly one tool call: ",
        "Each turn, think inside <think></think>: list the problems, then check rules, full lines, pairs, "
        "counting and finally try a cell, stopping at the first that forces a move. Then make exactly one tool call: ")
MAX_NEW_TOKENS = 320 if THINK else 128


def action_to_call(action):
    """oracle_action result -> {'name', 'arguments'} (1-based)."""
    kind, r, c, v, _ = action
    name = 'clear_cell' if kind == 'clear' else ('place_sun' if v == 1 else 'place_moon')
    return {'name': name, 'arguments': {'row': r + 1, 'col': c + 1}}


def assistant_message(reason, call, think=None):
    """Assistant turn in the format the Granite chat template renders as <tool_call>.

    With `think` (a trace text), the content is the <think> block instead of the reason sentence.
    """
    content = f"<think>\n{think}\n</think>" if think is not None else reason
    return {'role': 'assistant', 'content': content,
            'tool_calls': [{'type': 'function', 'function': call}]}


_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_OPEN_RE = re.compile(r"<tool_call>\s*(\{.*\})", re.DOTALL)


def parse_completion(text):
    """Return (reason, call_or_None). Only the first tool call is used."""
    if '</think>' in text:  # only what follows the thinking counts as the answer
        text = text.split('</think>', 1)[1]
    m = _TOOL_RE.search(text) or _TOOL_OPEN_RE.search(text)
    reason = text.split('<tool_call>')[0].strip()
    if not m:
        return reason, None
    try:
        call = json.loads(m.group(1))
    except json.JSONDecodeError:
        return reason, None
    return reason, call if isinstance(call, dict) else None


def render_board(board, givens):
    lines = ["    " + "  ".join(str(c + 1) for c in range(N))]
    for r in range(N):
        cells = []
        for c in range(N):
            v = int(board[r, c])
            sym = '.' if v == EMPTY else ('S' if v == 1 else 'M')
            cells.append(sym + ('*' if givens[r, c] != EMPTY else ' '))
        lines.append(f"{r + 1}   " + " ".join(cells))
    return "\n".join(lines)


def _line_view(name, idx, cells, board, givens):
    toks, suns, moons = [], 0, 0
    for r, c in cells:
        v = int(board[r, c])
        suns += v == 1
        moons += v == 0
        toks.append(('.' if v == EMPTY else ('S' if v == 1 else 'M')) + ('*' if givens[r, c] != EMPTY else ''))
    return f"{name}{idx + 1}: " + " ".join(toks) + f"  [{suns}S {moons}M]"


def render_observation_v2(board, givens, eq, opp, last_message):
    rules = [f"{tl.cell_name(a)} = {tl.cell_name(b)}" for a, b in eq] + \
            [f"{tl.cell_name(a)} x {tl.cell_name(b)}" for a, b in opp]
    problems = tl.find_violations(board, eq, opp)
    empties = " ".join(tl.cell_name((r, c)) for r in range(N) for c in range(N) if board[r, c] == EMPTY)
    return "\n".join(
        [_line_view('R', i, [(i, k) for k in range(N)], board, givens) for i in range(N)] +
        [_line_view('C', i, [(k, i) for k in range(N)], board, givens) for i in range(N)] +
        ["Rules: " + ("; ".join(rules) if rules else "none"),
         "Empty cells: " + (empties if empties else "none"),
         "Problems: " + ("; ".join(problems) if problems else "none"),
         f"Last result: {last_message}"])


def render_observation(board, givens, eq, opp, last_message):
    if OBS_VERSION == 2:
        return render_observation_v2(board, givens, eq, opp, last_message)
    rules = [f"{tl.cell_name(a)} = {tl.cell_name(b)}" for a, b in eq] + \
            [f"{tl.cell_name(a)} x {tl.cell_name(b)}" for a, b in opp]
    problems = tl.find_violations(board, eq, opp)
    return "\n".join([
        render_board(board, givens),
        "Rules: " + ("; ".join(rules) if rules else "none"),
        f"Empty cells: {int((board == EMPTY).sum())}",
        "Problems: " + ("; ".join(problems) if problems else "none"),
        f"Last result: {last_message}",
    ])


def render_prompt(tokenizer, messages):
    """Chat-template prompt WITHOUT the template's verbose <tools> block (saves ~500 tokens/turn)."""
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def build_messages(observation):
    return [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': observation}]


def score_call(call, state, givens, solution):
    """Per-move reward used by GRPO. Looks only at the parsed tool call, never at the thinking.

    +1  places the solution's symbol on an empty cell, overwrites a wrong placement with the right
        symbol, or clears a wrong placement
    -0.5 a legal but useless action (check_board on an unsolved board, clearing a correct cell)
    -1  wrong symbol, overwriting a correct placement, or an invalid / unparseable call
    """
    if not isinstance(call, dict) or call.get('name') not in ('place_sun', 'place_moon', 'clear_cell', 'check_board'):
        return -1.0
    if call['name'] == 'check_board':
        return -0.5
    args = call.get('arguments') or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return -1.0
    if not isinstance(args, dict):
        return -1.0
    r, c = args.get('row'), args.get('col')
    if not (isinstance(r, int) and isinstance(c, int) and 1 <= r <= N and 1 <= c <= N):
        return -1.0
    r, c = r - 1, c - 1
    if givens[r, c] != EMPTY:
        return -1.0
    cur, sol = int(state[r, c]), int(solution[r, c])
    if call['name'] == 'clear_cell':
        if cur == EMPTY:
            return -1.0
        return 1.0 if cur != sol else -0.5
    v = 1 if call['name'] == 'place_sun' else 0
    if v != sol:
        return -1.0
    return 1.0 if cur != sol else -1.0  # cur == sol: a no-op on an already-correct cell


class TangoEnv:
    def __init__(self, puzzle, max_invalid=3):
        self.puzzle = puzzle
        self.givens = np.array(puzzle['givens'], dtype=np.int8)
        self.solution = np.array(puzzle['solution'], dtype=np.int8)
        self.eq = tl.norm_rules(puzzle['eq_rules'])
        self.opp = tl.norm_rules(puzzle['opp_rules'])
        self.board = self.givens.copy()
        n_empty = int((self.givens == EMPTY).sum())
        self.budget = 2 * n_empty + 10
        self.max_invalid = max_invalid
        self.steps = self.invalid = self.invalid_streak = self.clears = 0
        self.done = self.success = False
        self.last_message = "New puzzle."
        self.log = []  # (board before action, raw completion, last_message shown) for DAgger

    def observation(self):
        return render_observation(self.board, self.givens, self.eq, self.opp, self.last_message)

    def messages(self):
        return build_messages(self.observation())

    def _invalid(self, msg):
        self.invalid += 1
        self.invalid_streak += 1
        self.last_message = f"Invalid action: {msg}"
        if self.invalid_streak >= self.max_invalid:
            self.done = True

    def step(self, call, completion=None):
        """Apply one parsed tool call (dict or None). Returns done."""
        if self.done:
            return True
        self.log.append((self.board.copy(), completion, self.last_message))
        self.steps += 1
        self._apply(call)
        if not self.done and self.steps >= self.budget:
            self.done = True
        return self.done

    def _apply(self, call):
        if not isinstance(call, dict) or 'name' not in call:
            return self._invalid("could not parse a tool call")
        name = call['name']
        args = call.get('arguments') or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return self._invalid("arguments are not valid JSON")
        if name == 'check_board':
            self.invalid_streak = 0
            return self._check()
        if name not in ('place_sun', 'place_moon', 'clear_cell'):
            return self._invalid(f"unknown tool '{name}'")
        r, c = args.get('row'), args.get('col')
        if not (isinstance(r, int) and isinstance(c, int) and 1 <= r <= N and 1 <= c <= N):
            return self._invalid("row and col must be integers from 1 to 6")
        r, c = r - 1, c - 1
        if self.givens[r, c] != EMPTY:
            return self._invalid(f"{tl.cell_name((r, c))} is a given and cannot be changed")
        self.invalid_streak = 0
        if name == 'clear_cell':
            self.clears += 1
            self.board[r, c] = EMPTY
            self.last_message = f"Cleared {tl.cell_name((r, c))}."
            return
        v = 1 if name == 'place_sun' else 0
        self.board[r, c] = v
        self.last_message = f"Placed a {tl.SYM[v]} at {tl.cell_name((r, c))}."
        if tl.check_solved(self.board, self.eq, self.opp):
            self.done = self.success = True
            self.last_message += " Solved!"

    def _check(self):
        n_empty = int((self.board == EMPTY).sum())
        if tl.check_solved(self.board, self.eq, self.opp):
            self.done = self.success = True
            self.last_message = "Solved!"
        elif n_empty:
            self.last_message = f"Not solved yet: {n_empty} empty cells."
        else:
            self.last_message = "The board is full but breaks a rule."

    def result(self):
        return {'id': self.puzzle['id'], 'success': self.success, 'steps': self.steps,
                'invalid': self.invalid, 'clears': self.clears, 'n_rules': self.puzzle['n_rules'],
                'n_empty': self.puzzle['n_empty'],
                'givens_intact': bool((self.board[self.givens != EMPTY] == self.givens[self.givens != EMPTY]).all())}


class BatchedAgentLoop:
    """Plays many TangoEnv in parallel, one batched model.generate call per turn."""

    def __init__(self, model, tokenizer, max_new_tokens=None, temperature=0.0, batch_size=32):
        import torch
        self.torch = torch
        self.model, self.tok = model, tokenizer
        self.max_new_tokens = max_new_tokens or MAX_NEW_TOKENS
        self.temperature, self.batch_size = temperature, batch_size
        self.tok.padding_side = 'left'
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.device = next(model.parameters()).device

    def prompt(self, env):
        return render_prompt(self.tok, env.messages())

    @staticmethod
    def parse(text):
        return parse_completion(text)[1]

    def generate(self, prompts):
        torch = self.torch
        self.model.eval()  # train mode + gradient checkpointing disables the KV cache and breaks generate()
        enc = self.tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(self.device)
        kw = dict(max_new_tokens=self.max_new_tokens, pad_token_id=self.tok.pad_token_id)
        kw.update(dict(do_sample=True, temperature=self.temperature) if self.temperature > 0 else dict(do_sample=False))
        with torch.no_grad():
            out = self.model.generate(**enc, **kw)
        return self.tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)

    def run(self, puzzles, progress=True):
        envs = [TangoEnv(p) for p in puzzles]
        turn = 0
        while True:
            active = [e for e in envs if not e.done]
            if not active:
                break
            turn += 1
            for i in range(0, len(active), self.batch_size):
                chunk = active[i:i + self.batch_size]
                for env, text in zip(chunk, self.generate([self.prompt(e) for e in chunk])):
                    env.step(self.parse(text), completion=text)
            if progress:
                print(f"turn {turn}: {len(active)} active, {sum(e.success for e in envs)}/{len(envs)} solved", flush=True)
        return envs


if __name__ == '__main__':
    import json as _json
    puzzles = [_json.loads(line) for line in open('llm_data/puzzles.jsonl')][:600]

    # 1. replaying the oracle through the env must solve every puzzle
    ok = 0
    for p in puzzles:
        env = TangoEnv(p)
        while not env.done:
            act = tl.oracle_action(env.board, env.givens, env.eq, env.opp, env.solution)
            env.step(action_to_call(act))
        ok += env.success and env.invalid == 0
    print(f'oracle replay: {ok}/{len(puzzles)} solved with no invalid calls')

    # 2. error paths
    env = TangoEnv(puzzles[0])
    gr, gc = map(int, np.argwhere(env.givens != EMPTY)[0])
    for call, label in [(None, 'unparseable'), ({'name': 'jump', 'arguments': {}}, 'unknown tool'),
                        ({'name': 'place_sun', 'arguments': {'row': 9, 'col': 1}}, 'out of range'),
                        ({'name': 'place_sun', 'arguments': {'row': gr + 1, 'col': gc + 1}}, 'overwrite given')]:
        e = TangoEnv(puzzles[0])
        e.step(call)
        print(f'{label:16s} -> invalid={e.invalid} | {e.last_message}')
    e = TangoEnv(puzzles[0])
    for _ in range(3):
        e.step(None)
    print('3 invalid in a row ends episode:', e.done, e.success)

    # 3. parser round trip through Granite's chat template
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('ibm-granite/granite-4.0-350m')
    env = TangoEnv(puzzles[1])
    act = tl.oracle_action(env.board, env.givens, env.eq, env.opp, env.solution)
    call = action_to_call(act)
    think = tl.think_trace(env.board, env.eq, env.opp, act) if THINK else None
    text = tok.apply_chat_template(env.messages() + [assistant_message(act[4], call, think)], tokenize=False)
    completion = text.split('<|start_of_role|>assistant<|end_of_role|>')[-1].replace('<|end_of_text|>', '')
    reason, parsed = parse_completion(completion)
    print('parser round trip:', parsed == call, '|', reason)
    prompt = render_prompt(tok, env.messages())
    print('prompt tokens:', len(tok(prompt, add_special_tokens=False)['input_ids']),
          '| completion tokens:', len(tok(completion, add_special_tokens=False)['input_ids']))
    print(env.observation())
    print(completion)

    # 4. reward: the oracle's move scores +1 in every replayed state
    rewards = []
    for p in puzzles[:200]:
        env = TangoEnv(p)
        while not env.done:
            act = tl.oracle_action(env.board, env.givens, env.eq, env.opp, env.solution)
            rewards.append(score_call(action_to_call(act), env.board, env.givens, env.solution))
            env.step(action_to_call(act))
    print('oracle reward: min', min(rewards), 'mean', np.mean(rewards))
