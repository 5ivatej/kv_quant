"""Key-channel concentration per layer (CPU-friendly).

For 2k-token prefixes of the first 3 BF16 traces, per layer (post-RoPE keys, averaged over KV heads):
  * top4_share : fraction of mean key energy in the 4 largest of head_dim channels
  * max_med    : per-token max |k| over channels divided by the median |k|, averaged over tokens
Usage: CUDA_VISIBLE_DEVICES="" python key_channels.py   -> results/key_channels.json
"""
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward

torch.set_num_threads(64)
REC = []


def fn(module, q, k, v, mask, scaling=None, dropout=0.0, **kw):
    kf = k[0].float()                                   # [Hkv, L, D]
    e = (kf ** 2).mean(1)                               # [Hkv, D]
    top = e.sort(-1, descending=True).values
    share4 = (top[:, :4].sum(-1) / top.sum(-1)).mean().item()
    a = kf.abs()
    ratio = (a.amax(-1) / a.median(-1).values.clamp_min(1e-6)).mean().item()
    REC.append((share4, ratio))
    return sdpa_attention_forward(module, q, k, v, mask, scaling=scaling, dropout=dropout, **kw)


AttentionInterface.register("chan_probe", fn)
probs = {json.loads(l)["id"]: json.loads(l) for l in open("data/problems.jsonl")}
out = {}
for name, run in [("Qwen/Qwen3-8B", "runs/qwen3-8b"), ("Qwen/Qwen3-14B", "runs/qwen3-14b")]:
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="chan_probe").eval()
    agg = None
    from trace_io import read_jsonl
    rs = list(read_jsonl(f"{run}/bf16.jsonl"))[:3]
    for r in rs:
        p = tok.apply_chat_template([{"role": "user", "content": probs[r["id"]]["prompt"]}], tokenize=True,
                                    add_generation_prompt=True, enable_thinking=True)
        if isinstance(p, dict):
            p = p["input_ids"]
        ids = (list(p) + r["token_ids"])[:2048]
        REC.clear()
        with torch.no_grad():
            model(torch.tensor([ids]), use_cache=False, logits_to_keep=1)
        t = torch.tensor(REC)
        agg = t if agg is None else agg + t
    agg /= len(rs)
    out[name] = dict(top4_share=agg[:, 0].tolist(), max_med=agg[:, 1].tolist())
    print(name, "L0 top4 share %.3f (median layer %.3f); max/median |k| L0 %.1f (median layer %.1f)" % (
        agg[0, 0], agg[:, 0].median(), agg[0, 1], agg[:, 1].median()))
    del model
json.dump(out, open("results/key_channels.json", "w"))
