"""Matched distortion probe: apply every KV quantizer to the SAME BF16 traces.

One teacher-forced forward pass per BF16 trace with exact (BF16) K,V. Inside every attention
layer, at query positions sampled every --stride tokens, and for each quantizer mode we record
(averaged over heads and positions, per layer):
  * kerr / verr : relative Frobenius error ||X - Q(X)|| / ||X|| of keys / values (all cached tokens)
  * kl          : KL(p_bf16 || p_quant) of the attention distribution, same query vectors
  * oerr        : relative error of the attention output ||o - o_q|| / ||o||
  * ent         : BF16 attention entropy (nats) for reference
Usage: python entropy_matched.py --model Qwen/Qwen3-8B --runs runs/qwen3-8b --n 24 --out ...
"""
import argparse, json, math, os, random, collections
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
import kvq

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--runs", required=True)
ap.add_argument("--modes", default="fp8,int4,int3,int2")
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--stride", type=int, default=1024)
ap.add_argument("--out", required=True)
args = ap.parse_args()

MODES = args.modes.split(",")
QF = {m: kvq.make_quantizer(m) for m in MODES}
STATE = dict(pos=None, rec=None)


def rel(a, b):
    return ((a - b).float().norm() / a.float().norm().clamp_min(1e-12)).item()


def attn_fn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    pos = STATE["pos"]
    with torch.no_grad():
        B, Hq, L, D = query.shape
        rep = Hq // key.shape[1]
        sc = scaling if scaling is not None else 1 / math.sqrt(D)
        qs = query[0, :, pos, :].float()                                   # [Hq,P,D]
        mask = torch.arange(L, device=query.device)[None, :] > pos[:, None]
        kb = key[0].float().repeat_interleave(rep, 0)
        vb = value[0].float().repeat_interleave(rep, 0)
        lb = (qs @ kb.transpose(1, 2)) * sc
        lb.masked_fill_(mask, -float("inf"))
        logpb = F.log_softmax(lb, -1); pb = logpb.exp()
        ob = pb @ vb                                                       # [Hq,P,D]
        rec = dict(ent=-(pb * torch.nan_to_num(logpb, neginf=0.0)).sum(-1).mean().item())
        for m, qf in QF.items():
            kq, vq = qf(key), qf(value)
            kr = kq[0].float().repeat_interleave(rep, 0)
            vr = vq[0].float().repeat_interleave(rep, 0)
            lq = (qs @ kr.transpose(1, 2)) * sc
            lq.masked_fill_(mask, -float("inf"))
            logpq = F.log_softmax(lq, -1)
            kl = (pb * torch.nan_to_num(logpb - logpq, nan=0.0, posinf=0.0, neginf=0.0)).sum(-1)
            oq = logpq.exp() @ vr
            oerr = ((ob - oq).norm(dim=-1) / ob.norm(dim=-1).clamp_min(1e-12)).mean().item()
            rec[m] = dict(kerr=rel(key, kq), verr=rel(value, vq), kl=kl.mean().item(), oerr=oerr)
            del kq, vq, kr, vr, lq, logpq, oq
        STATE["rec"].append(rec)
        del kb, vb, lb, logpb, pb, ob
    return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling,
                                  dropout=dropout, **kw)


AttentionInterface.register("kvq_matched", attn_fn)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                             attn_implementation="kvq_matched").cuda().eval()

done = set()
if os.path.exists(args.out):
    for l in open(args.out):
        r = json.loads(l); done.add((r["id"], r["sample"]))
fout = open(args.out, "a")
probs = {json.loads(l)["id"]: json.loads(l) for l in open("data/problems.jsonl")}

recs = [json.loads(l) for l in open(os.path.join(args.runs, "bf16.jsonl"))]
recs.sort(key=lambda r: (r["id"], r["sample"]))
random.Random(0).shuffle(recs)
bins = collections.defaultdict(list)
for r in recs:
    bins[min(r["n_tokens"] // 4096, 7)].append(r)
sel, i = [], 0
while len(sel) < args.n and any(bins.values()):
    b = sorted(bins)[i % len(bins)]; i += 1
    if bins[b]:
        sel.append(bins[b].pop())

for r in sel:
    if (r["id"], r["sample"]) in done:
        continue
    p = probs[r["id"]]
    pids = tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=True,
                                   add_generation_prompt=True, enable_thinking=True)
    if isinstance(pids, dict):
        pids = pids["input_ids"]
    ids = list(pids) + r["token_ids"]
    L = len(ids)
    STATE["pos"] = torch.arange(len(pids) + args.stride - 1, L, args.stride, device="cuda")
    STATE["rec"] = []
    with torch.no_grad():
        model(torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=1)
    out = dict(model=args.model, id=r["id"], sample=r["sample"], n_tokens=r["n_tokens"],
               layers=STATE["rec"])
    fout.write(json.dumps(out) + "\n"); fout.flush()
    summ = " ".join(f"{m}:kl={sum(x[m]['kl'] for x in STATE['rec'])/len(STATE['rec']):.2e}" for m in MODES)
    print(f"[matched] {r['id']}#{r['sample']} L={L} {summ}", flush=True)
    torch.cuda.empty_cache()
