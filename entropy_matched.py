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
import argparse, json, math, os, random, collections, hashlib
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
import kvq
from trace_io import read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--revision")
sources = ap.add_mutually_exclusive_group(required=True)
sources.add_argument("--runs", help="One model's archived runs directory")
sources.add_argument("--trace-files", nargs="+", help="Shared input banks; samples --n per file")
ap.add_argument("--data", default="data/problems.jsonl")
ap.add_argument("--modes", default="fp8,int4,int3,int2")
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--stride", type=int, default=1024)
ap.add_argument("--max-generated", type=int)
ap.add_argument("--outlier-calibration", type=int, default=0,
                help="Fit a layer-0 top-four key-channel mask from this many leading prompt+trace tokens")
ap.add_argument("--out", required=True)
args = ap.parse_args()
if min(args.stride, args.n) <= 0 or (args.max_generated is not None and args.max_generated < args.stride):
    ap.error("Require a positive stride and sample count, with --max-generated at least one stride")
if not 0 <= args.outlier_calibration <= args.stride:
    ap.error("--outlier-calibration must be nonnegative and at most --stride")

MODES = args.modes.split(",")
QF = {m: kvq.make_quantizer(m) for m in MODES}
STATE = dict(pos=None, rec=None)


def rel(a, b):
    return ((a - b).float().norm() / a.float().norm().clamp_min(1e-12)).item()


def key_interventions(key):
    """Fit a per-head mask on the leading prefix, then intervene on the local read."""
    energy = key[..., :args.outlier_calibration, :].float().square().mean(dim=-2, keepdim=True)
    outliers = torch.zeros_like(energy, dtype=torch.bool).scatter_(-1, energy.topk(4).indices, True)
    rng = torch.Generator(device=key.device).manual_seed(0)
    control_scores = torch.rand(energy.shape, device=key.device, generator=rng)
    control = torch.zeros_like(outliers).scatter_(-1, control_scores.topk(4).indices, True)
    quantized = kvq.fake_quant_int(key, 3)
    yield "int3_restore_high", torch.where(outliers, key, quantized)
    yield "int3_restore_rest", torch.where(outliers, quantized, key)
    yield "int3_fit_without_high", kvq.fake_quant_int(key, 3, preserve=outliers)
    yield "int3_fit_without_random", kvq.fake_quant_int(key, 3, preserve=control)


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

        def compare(m, kq, vq, channel_test=False):
            kr = kq[0].float().repeat_interleave(rep, 0)
            vr = vq[0].float().repeat_interleave(rep, 0)
            lq = (qs @ kr.transpose(1, 2)) * sc
            lq.masked_fill_(mask, -float("inf"))
            logpq = F.log_softmax(lq, -1)
            kl = (pb * torch.nan_to_num(logpb - logpq, nan=0.0, posinf=0.0, neginf=0.0)).sum(-1)
            oq = logpq.exp() @ vr
            oerr = ((ob - oq).norm(dim=-1) / ob.norm(dim=-1).clamp_min(1e-12)).mean().item()
            rec[m] = dict(kerr=rel(key, kq), verr=rel(value, vq), kl=kl.mean().item(), oerr=oerr)
            if channel_test:
                delta = (lq - lb).masked_fill(mask, 0)
                center = (pb * delta).sum(-1, keepdim=True)
                var = (pb * (delta - center).square()).sum(-1)
                rec[m]["weighted_logit_variance"] = var.mean().item()
                rec[m]["head_kl"] = kl.mean(-1).tolist()

        for m, qf in QF.items():
            compare(m, qf(key), qf(value))
        if args.outlier_calibration and module.layer_idx == 0:
            for name, intervention in key_interventions(key):
                compare(name, intervention, value, channel_test=True)
            compare("int3_keys_only", kvq.fake_quant_int(key, 3), value, channel_test=True)
        STATE["rec"].append(rec)
        del kb, vb, lb, logpb, pb, ob
    return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling,
                                  dropout=dropout, **kw)


AttentionInterface.register("kvq_matched", attn_fn)
tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                             attn_implementation="kvq_matched").cuda().eval()

done = set()
if os.path.exists(args.out):
    for r in read_jsonl(args.out):
        if (r.get("model"), r.get("revision"), r.get("stride"), r.get("max_generated"),
            r.get("modes"), r.get("outlier_calibration", 0)) != (
            args.model, args.revision, args.stride, args.max_generated, MODES, args.outlier_calibration
        ):
            raise ValueError("Use a fresh output file for a changed probe configuration")
        done.add((r["trace_model"], r["id"], r["sample"]))
fout = open(args.out, "a")
probs = {r["id"]: r for r in read_jsonl(args.data)}

# Select the same bank for either checkpoint, regardless of its own outputs.
sel = []
for path in args.trace_files or [os.path.join(args.runs, "bf16.jsonl")]:
    recs = [r for r in read_jsonl(path) if r["n_tokens"] >= args.stride]
    if len(recs) < args.n or any(r["mode"] != "bf16" or r.get("prefix_tokens", 0) for r in recs):
        raise ValueError(f"{path}: need {args.n} eligible full BF16 traces")
    recs.sort(key=lambda r: (r["id"], r["sample"]))
    random.Random(0).shuffle(recs)
    bins = collections.defaultdict(list)
    for r in recs:
        bins[min(r["n_tokens"] // 4096, 7)].append(r)
    taken, i = 0, 0
    occupied = sorted(bins)
    while taken < args.n:
        bucket = bins[occupied[i % len(occupied)]]
        i += 1
        if bucket:
            sel.append(bucket.pop())
            taken += 1

for r in sel:
    trace_key = (r["model"], r["id"], r["sample"])
    if trace_key in done:
        continue
    p = probs[r["id"]]
    pids = tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=True,
                                   add_generation_prompt=True, enable_thinking=True)
    if not isinstance(pids, list):
        pids = list(pids["input_ids"])
    prompt_digest = hashlib.sha256(json.dumps(pids).encode()).hexdigest()
    if (len(pids) != r["prompt_len"] or p["answer"] != r["answer"]
            or r.get("prompt_sha256", prompt_digest) != prompt_digest):
        raise ValueError(f"Prompt manifest differs from the trace source: {trace_key}")
    ids = pids + r["token_ids"][:args.max_generated]
    L = len(ids)
    STATE["pos"] = torch.arange(len(pids) + args.stride - 1, L, args.stride, device="cuda")
    STATE["rec"] = []
    with torch.no_grad():
        model(torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=1)
    out = dict(model=args.model, trace_model=r["model"], revision=args.revision, prompt_sha256=prompt_digest,
               id=r["id"], sample=r["sample"], n_tokens=L-len(pids), stride=args.stride,
               max_generated=args.max_generated, modes=MODES, outlier_calibration=args.outlier_calibration,
               layers=STATE["rec"])
    fout.write(json.dumps(out) + "\n"); fout.flush()
    done.add(trace_key)
    summ = " ".join(f"{m}:kl={sum(x[m]['kl'] for x in STATE['rec'])/len(STATE['rec']):.2e}" for m in MODES)
    print(f"[matched] {r['id']}#{r['sample']} L={L} {summ}", flush=True)
    torch.cuda.empty_cache()
