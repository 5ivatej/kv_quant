"""Generate long-CoT traces under a given KV-cache precision.

Usage: python gen.py --mode {bf16,fp8,int4,int4_g128,...} --model Qwen/Qwen3-8B --out runs/...
Outputs one JSON line per (problem, sample) as soon as it finishes (resumable).
"""
import argparse, json, os, time, hashlib

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # keep engine in-process so patches apply
os.environ.setdefault("VLLM_PLUGINS", "")  # skip broken vllm_omni plugin from base env

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True)
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--out", required=True)
ap.add_argument("--data", default="data/problems.jsonl")
ap.add_argument("--tasks", default="aime24,aime25,gpqa")
ap.add_argument("--n_math", type=int, default=4)
ap.add_argument("--n_mc", type=int, default=2)
ap.add_argument("--max_tokens", type=int, default=32768)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--gpu_mem", type=float, default=0.88)
ap.add_argument("--max_num_seqs", type=int, default=256)
args = ap.parse_args()

import kvq
kvq.patch_vllm(args.mode)

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

probs = [json.loads(l) for l in open(args.data)]
tasks = set(args.tasks.split(","))
probs = [p for p in probs if p["task"] in tasks]
if args.limit:
    probs = probs[: args.limit]

done = set()
if os.path.exists(args.out):
    for l in open(args.out):
        r = json.loads(l)
        done.add((r["id"], r["sample"]))

llm = LLM(
    model=args.model,
    dtype="bfloat16",
    kv_cache_dtype="fp8_e4m3" if args.mode.startswith("fp8") else "auto",
    max_model_len=args.max_tokens + 2048,
    gpu_memory_utilization=args.gpu_mem,
    max_num_seqs=args.max_num_seqs,
    enable_prefix_caching=True,
    seed=0,
)
tok = llm.get_tokenizer()
eng = llm.llm_engine

meta = {}
for p in probs:
    ids = tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=True,
                                  add_generation_prompt=True, enable_thinking=True)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    n = args.n_math if p["type"] == "math" else args.n_mc
    for s in range(n):
        if (p["id"], s) in done:
            continue
        seed = int(hashlib.md5(f"{p['id']}|{s}".encode()).hexdigest()[:8], 16)
        sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
                            max_tokens=args.max_tokens, seed=seed)
        rid = f"{p['id']}::{s}"
        meta[rid] = (p, s, len(ids))
        eng.add_request(rid, TokensPrompt(prompt_token_ids=list(ids)), sp)

total = len(meta)
print(f"[gen] mode={args.mode} queued={total} already_done={len(done)}", flush=True)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
fout = open(args.out, "a")
t0 = time.time(); ndone = 0; ntok = 0
while eng.has_unfinished_requests():
    for out in eng.step():
        if not out.finished:
            continue
        p, s, plen = meta[out.request_id]
        o = out.outputs[0]
        rec = dict(id=p["id"], task=p["task"], type=p["type"], answer=p["answer"], sample=s,
                   mode=args.mode, model=args.model, prompt_len=plen,
                   n_tokens=len(o.token_ids), finish_reason=o.finish_reason,
                   text=o.text, token_ids=list(o.token_ids))
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        ndone += 1; ntok += len(o.token_ids)
        el = time.time() - t0
        print(f"[gen] {ndone}/{total} {p['id']}#{s} len={len(o.token_ids)} fin={o.finish_reason} "
              f"| {ntok/el:.0f} tok/s elapsed {el/60:.1f}m", flush=True)
print("[gen] done", flush=True)
