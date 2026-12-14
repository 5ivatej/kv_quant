"""Teacher-forced attention analysis of generated traces.

For each selected trace (prompt + generated tokens) we run one forward pass of the model with the
trace's own KV precision simulated (K,V quantize->dequantize), and at sampled query positions
record, per layer (averaged over heads):
  * attention entropy H(p_quant)  (nats)
  * KL(p_bf16 || p_quant): distortion of the attention distribution caused by K quantization,
    using the *same* query vector.
Usage: python entropy.py --runs runs/qwen3-8b --modes bf16,fp8,int4 --per_mode 60 --out ...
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
ap.add_argument("--modes", default="bf16,fp8,int4")
ap.add_argument("--per_mode", type=int, default=60)
ap.add_argument("--stride", type=int, default=512)
ap.add_argument("--out", required=True)
args = ap.parse_args()

STATE = dict(qfn=None, pos=None, rec=None)


def attn_fn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    qfn = STATE["qfn"]
    kq = qfn(key) if qfn else key
    vq = qfn(value) if qfn else value
    pos = STATE["pos"]
    if pos is not None:
        with torch.no_grad():
            B, Hq, L, D = query.shape
            rep = Hq // key.shape[1]
            qs = query[0, :, pos, :].float()                       # [Hq, P, D]
            sc = scaling if scaling is not None else 1 / math.sqrt(D)
            kr = kq[0].float().repeat_interleave(rep, 0)            # [Hq, L, D]
            kb = key[0].float().repeat_interleave(rep, 0)
            mask = torch.arange(L, device=query.device)[None, :] > pos[:, None]  # [P, L]
            lq = (qs @ kr.transpose(1, 2)) * sc
            lb = (qs @ kb.transpose(1, 2)) * sc
            lq.masked_fill_(mask, -float("inf")); lb.masked_fill_(mask, -float("inf"))
            logpq = F.log_softmax(lq, -1); logpb = F.log_softmax(lb, -1)
            pq = logpq.exp(); pb = logpb.exp()
            ent = -(pq * torch.nan_to_num(logpq, neginf=0.0)).sum(-1)              # [Hq, P]
            kl = (pb * torch.nan_to_num(logpb - logpq, nan=0.0, posinf=0.0, neginf=0.0)).sum(-1)
            STATE["rec"]["ent"].append(ent.mean(0).cpu())
            STATE["rec"]["kl"].append(kl.mean(0).cpu())
            del lq, lb, logpq, logpb, pq, pb
    return sdpa_attention_forward(module, query, kq, vq, attention_mask, scaling=scaling,
                                  dropout=dropout, **kw)


AttentionInterface.register("kvq_probe", attn_fn)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                             attn_implementation="kvq_probe").cuda().eval()

done = set()
if os.path.exists(args.out):
    for l in open(args.out):
        r = json.loads(l); done.add((r["mode"], r["id"], r["sample"]))
fout = open(args.out, "a")
probs = {json.loads(l)["id"]: json.loads(l) for l in open("data/problems.jsonl")}

for mode in args.modes.split(","):
    path = os.path.join(args.runs, f"{mode}.jsonl")
    if not os.path.exists(path):
        continue
    recs = [json.loads(l) for l in open(path)]
    # stratify by length so long traces are represented
    recs.sort(key=lambda r: r["n_tokens"])
    random.Random(0).shuffle(recs)
    bins = collections.defaultdict(list)
    for r in recs:
        bins[min(r["n_tokens"] // 4096, 7)].append(r)
    sel, i = [], 0
    while len(sel) < args.per_mode and any(bins.values()):
        b = list(bins)[i % len(bins)]; i += 1
        if bins[b]:
            sel.append(bins[b].pop())
    STATE["qfn"] = kvq.make_quantizer(mode)
    for r in sel:
        if (mode, r["id"], r["sample"]) in done:
            continue
        p = probs[r["id"]]
        pids = tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=True,
                                       add_generation_prompt=True, enable_thinking=True)
        if isinstance(pids, dict):
            pids = pids["input_ids"]
        ids = list(pids) + r["token_ids"]
        L = len(ids)
        pos = torch.arange(len(pids) + args.stride - 1, L, args.stride, device="cuda")
        STATE["pos"] = pos
        STATE["rec"] = dict(ent=[], kl=[])
        with torch.no_grad():
            model(torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=1)
        ent = torch.stack(STATE["rec"]["ent"])  # [layers, P]
        kl = torch.stack(STATE["rec"]["kl"])
        out = dict(mode=mode, id=r["id"], sample=r["sample"], n_tokens=r["n_tokens"],
                   prompt_len=len(pids), positions=(pos - len(pids)).tolist(),
                   ent=ent.tolist(), kl=kl.tolist())
        fout.write(json.dumps(out) + "\n"); fout.flush()
        print(f"[ent] {mode} {r['id']}#{r['sample']} L={L} meanH={ent.mean():.3f} meanKL={kl.mean():.2e}",
              flush=True)
        torch.cuda.empty_cache()
