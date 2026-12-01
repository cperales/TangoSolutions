"""LoRA fine-tuning of Granite on Tango step examples (prompt -> reason + tool call).

  python train_llm.py sft  [--data llm_data/sft_train.jsonl] [--out models/llm/granite350m_sft] ...
  python train_llm.py sanity                      # overfit 64 examples, report speed + memory

Plain fp32 + LoRA + gradient checkpointing (fp16 is only ~20% faster on the GTX 1050 and risks NaNs).
Loss covers the completion tokens only. `train()` is reused by the DAgger rounds (dagger.py).
"""
import argparse
import json
import math
import os
import random
import time

import torch

MODEL_ID = 'ibm-granite/granite-4.0-350m'


def load_model(adapter=None, trainable=True, device='cuda'):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    elif trainable:
        cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules='all-linear', task_type='CAUSAL_LM')
        model = get_peft_model(model, cfg)
    return model, tok


def read_jsonl(path, limit=None):
    out = []
    with open(path) as f:
        for line in f:
            out.append(json.loads(line))
            if limit and len(out) >= limit:
                break
    return out


def encode(tok, examples):
    enc = []
    for ex in examples:
        p = tok(ex['prompt'], add_special_tokens=False)['input_ids']
        c = tok(ex['completion'], add_special_tokens=False)['input_ids']
        enc.append((p, c))
    return enc


def collate(batch, pad_id, device):
    """Left-pad so the completion tokens are the tail of every row (lets us compute logits only there)."""
    L = max(len(p) + len(c) for p, c in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), L), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (p, c) in enumerate(batch):
        n = len(p) + len(c)
        ids[i, L - n:] = torch.tensor(p + c)
        labels[i, L - len(c):] = torch.tensor(c)
        mask[i, L - n:] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    K = max(len(c) for _, c in batch) + 1
    return ids.to(device), mask.to(device), pos.to(device), labels.to(device), K


def forward_loss(model, batch, pad_id, device):
    """Mean CE over completion tokens, plus (sum_loss, n_correct, n_tokens) for logging."""
    ids, mask, pos, labels, K = collate(batch, pad_id, device)
    logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                   logits_to_keep=K).logits[:, :-1]  # logits of the last K positions, minus the final one
    tgt = labels[:, -(K - 1):]
    sel = tgt != -100
    sel_logits, sel_tgt = logits[sel], tgt[sel]
    loss = torch.nn.functional.cross_entropy(sel_logits, sel_tgt)
    return loss, (sel_logits.argmax(-1) == sel_tgt).sum().item(), sel_tgt.numel()


@torch.no_grad()
def evaluate(model, val, pad_id, device, bs=8):
    model.eval()
    tot, correct, ntok = 0.0, 0, 0
    for i in range(0, len(val), bs):
        loss, c, n = forward_loss(model, val[i:i + bs], pad_id, device)
        tot, correct, ntok = tot + loss.item() * n, correct + c, ntok + n
    model.train()
    return tot / ntok, correct / ntok


def train(model, tok, train_ex, val_ex, out_dir, epochs=1, lr=2e-4, bs=4, accum=8, eval_every=50,
          device='cuda', seed=0, log=print):
    random.seed(seed)
    pad_id = tok.pad_token_id
    tr, va = encode(tok, train_ex), encode(tok, val_ex) if val_ex else []
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps_per_epoch = len(tr) // (bs * accum)
    total = max(1, steps_per_epoch * epochs)
    warm = min(20, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) * 0.9 + 0.1)
    best, step, t0, seen = float('inf'), 0, time.time(), 0
    log(f'{len(tr)} train / {len(va)} val examples, {total} optimizer steps, '
        f'{sum(p.numel() for p in params) / 1e6:.1f}M trainable params')
    try:
        for ep in range(epochs):
            random.shuffle(tr)
            for b in range(steps_per_epoch):
                loss_sum = 0.0
                for a in range(accum):
                    batch = tr[(b * accum + a) * bs:(b * accum + a + 1) * bs]
                    loss, _, _ = forward_loss(model, batch, pad_id, device)
                    (loss / accum).backward()
                    loss_sum += loss.item() / accum
                    seen += sum(len(p) + len(c) for p, c in batch)
                if not math.isfinite(loss_sum):
                    raise RuntimeError('non-finite loss')
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0:
                    log(f'ep {ep} step {step}/{total} loss {loss_sum:.4f} lr {sched.get_last_lr()[0]:.2e} '
                        f'{seen / (time.time() - t0):.0f} tok/s elapsed {(time.time() - t0) / 60:.1f}m')
                if va and (step % eval_every == 0 or step == total):
                    vl, vacc = evaluate(model, va, pad_id, device)
                    log(f'  val loss {vl:.4f} token-acc {vacc:.4f}')
                    if vl < best:
                        best = vl
                        model.save_pretrained(out_dir)
    except KeyboardInterrupt:
        log('interrupted: keeping best adapter so far')
    if not va or not os.path.exists(os.path.join(out_dir, 'adapter_config.json')):
        model.save_pretrained(out_dir)
    log(f'adapter saved to {out_dir} (best val loss {best:.4f})')
    return model


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['sft', 'sanity'])
    ap.add_argument('--data', default='llm_data/sft_train.jsonl')
    ap.add_argument('--val', default='llm_data/sft_val.jsonl')
    ap.add_argument('--out', default='models/llm/granite350m_sft')
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--max-examples', type=int, default=None)
    ap.add_argument('--eval-every', type=int, default=100)
    ap.add_argument('--val-n', type=int, default=300, help='val examples used for in-training eval')
    ap.add_argument('--resume', default=None, help='adapter dir to continue from')
    a = ap.parse_args()

    model, tok = load_model(adapter=a.resume)
    if a.mode == 'sanity':
        ex = read_jsonl(a.data, 64)
        print(type(model.base_model.model).__name__)
        train(model, tok, ex, ex[:16], 'models/llm/_sanity', epochs=8, lr=3e-4, bs=4, accum=2, eval_every=4)
        print('peak GPU memory: %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
    else:
        os.makedirs(a.out, exist_ok=True)
        train(model, tok, read_jsonl(a.data, a.max_examples), read_jsonl(a.val, a.val_n), a.out, epochs=a.epochs,
              lr=a.lr, bs=a.bs, accum=a.accum, eval_every=a.eval_every)
