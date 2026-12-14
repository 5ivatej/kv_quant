"""Per-layer attention-logit scale and quantization-induced logit perturbation (CPU-friendly).

For prefixes (first --ctx tokens) of BF16 traces we record, per layer, averaged over heads and the
last --nq query positions:
  * logit_std : std over keys of the scaled pre-softmax logits q.k/sqrt(d)
  * qnorm     : mean ||q|| * scale
  * dlogit    : std over keys of the logit perturbation q.(Q(k)-k)/sqrt(d) for INT3 / INT4 keys
Usage: python logit_scale.py --model Qwen/Qwen3-8B --runs runs/qwen3-8b --out results/logits_qwen3-8b.json
"""
import argparse, json, math, os, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
import kvq
from trace_io import read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--nq", type=int, default=64)
ap.add_argument("--out", required=True)
args = ap.parse_args()
torch.set_num_threads(64)
QF = {"int4": kvq.make_quantizer("int4"), "int3": kvq.make_quantizer("int3")}
REC = []


def attn_fn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    with torch.no_grad():
        B, Hq, L, D = query.shape
        rep = Hq // key.shape[1]
        sc = scaling if scaling is not None else 1 / math.sqrt(D)
        nq = min(L, args.nq)
        q = query[0, :, -nq:, :].float()
        k = key[0].float().repeat_interleave(rep, 0)
        lg = (q @ k.transpose(1, 2)) * sc
        key_pos = torch.arange(L, device=query.device)
        causal = key_pos[None, :] <= key_pos[-nq:, None]
        count = causal.sum(-1)

        def causal_std(x):
            center = x.masked_fill(~causal, 0).sum(-1) / count
            sum_squared = (x - center.unsqueeze(-1)).square().masked_fill(~causal, 0).sum(-1)
            return (sum_squared / (count - 1).clamp_min(1)).sqrt()

        r = dict(logit_std=causal_std(lg).mean().item(), qnorm=(q.norm(dim=-1) * sc).mean().item(),
                 knorm=k.norm(dim=-1).mean().item())
        for m, qf in QF.items():
            dk = qf(key)[0].float().repeat_interleave(rep, 0) - k
            r[f"dlogit_{m}"] = causal_std((q @ dk.transpose(1, 2)) * sc).mean().item()
        REC.append(r)
    return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)


AttentionInterface.register("logit_probe", attn_fn)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="logit_probe").eval()
probs = {json.loads(l)["id"]: json.loads(l) for l in open("data/problems.jsonl")}
recs = list(read_jsonl(os.path.join(args.runs, "bf16.jsonl")))
recs = [r for r in recs if r["n_tokens"] >= args.ctx]
recs.sort(key=lambda r: (r["id"], r["sample"]))
random.Random(0).shuffle(recs)
res = []
for r in recs[:args.n]:
    pids = tok.apply_chat_template([{"role": "user", "content": probs[r["id"]]["prompt"]}], tokenize=True,
                                   add_generation_prompt=True, enable_thinking=True)
    if isinstance(pids, dict):
        pids = pids["input_ids"]
    ids = (list(pids) + r["token_ids"])[:args.ctx]
    REC.clear()
    with torch.no_grad():
        model(torch.tensor([ids]), use_cache=False, logits_to_keep=1)
    res.append(dict(id=r["id"], sample=r["sample"], layers=list(REC)))
    print(f"[logit] {args.model} {r['id']}#{r['sample']} L0 logit_std={REC[0]['logit_std']:.2f} "
          f"dlogit_int3={REC[0]['dlogit_int3']:.3f}", flush=True)
json.dump(res, open(args.out, "w"))
