"""Probe 4 provenance: input-token hashes of the shared bank and where the layer-0 outlier key channels sit.

For every trace in runs/followup/review/matched-*.jsonl.gz: sha256 of the exact input token sequence (prompt
+ generated tokens, as entropy_matched.py builds it) and paired per-trace layer-0 KL for each key variant.
For each checkpoint: the four highest-energy post-RoPE layer-0 key channels per KV head, fitted on the first
512 tokens exactly as entropy_matched.py does, and which of the four 32-channel quantization groups hold them.
CPU only (loads layer 0 alone). Writes results/review_probe_traces.csv and results/review_outlier_groups.csv.
Usage: python outlier_groups.py
"""
import hashlib, json, collections
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from trace_io import read_jsonl

REV = {"Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
       "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18"}
TRACES = {"Qwen/Qwen3-8B": "runs/qwen3-8b/bf16.jsonl.gz", "Qwen/Qwen3-14B": "runs/qwen3-14b/bf16.jsonl.gz"}
VARIANTS = ["int3_keys_only", "int3_restore_high", "int3_fit_without_random", "int3_fit_without_high",
            "int3_restore_rest"]
probs = {r["id"]: r for r in read_jsonl("data/problems.jsonl")}
src = {m: {(r["id"], r["sample"]): r["token_ids"] for r in read_jsonl(p)} for m, p in TRACES.items()}
CAP = {}


def grab(module, query, key, value, attention_mask, **kw):
    CAP["k"] = key[0].float().clone()                      # [kv_heads, T, D], post-RoPE
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)


AttentionInterface.register("grab", grab)
rows, groups = [], []
for model in ("Qwen/Qwen3-8B", "Qwen/Qwen3-14B"):
    tok = AutoTokenizer.from_pretrained(model, revision=REV[model])
    lm = AutoModelForCausalLM.from_pretrained(model, revision=REV[model], dtype=torch.bfloat16,
                                              num_hidden_layers=1, attn_implementation="grab").eval()
    recs = list(read_jsonl(f"runs/followup/review/matched-{model.split('/')[1]}.jsonl.gz"))
    hits = collections.Counter()
    for r in recs:
        p = probs[r["id"]]
        pids = tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=True,
                                       add_generation_prompt=True, enable_thinking=True)
        if not isinstance(pids, list):
            pids = list(pids["input_ids"])
        assert hashlib.sha256(json.dumps(pids).encode()).hexdigest() == r["prompt_sha256"], r["id"]
        ids = pids + src[r["trace_model"]][(r["id"], r["sample"])][:r["n_tokens"]]
        row = dict(probe_model=model, trace_model=r["trace_model"], id=r["id"], sample=r["sample"],
                   n_input_tokens=len(ids), input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        row.update({v: r["layers"][0][v]["kl"] for v in VARIANTS})
        row["int3_other_layers"] = float(np.mean([x["int3"]["kl"] for x in r["layers"][1:]]))
        with torch.no_grad():
            lm.model(torch.tensor([ids[:512]]))
        energy = CAP["k"].square().mean(1)                  # [kv_heads, D]
        top = energy.topk(4, dim=-1).indices                # same selection as entropy_matched.py
        g = (top // 32).sort(-1).values                     # quantization group (of 4) per outlier channel
        row["outlier_groups_per_head"] = ";".join("".join(map(str, h.tolist())) for h in g)
        row["heads_with_outliers_in_one_group"] = int(sum(len(set(h.tolist())) == 1 for h in g))
        row["mean_groups_hit_per_head"] = float(np.mean([len(set(h.tolist())) for h in g]))
        rows.append(row)
        for h, t in enumerate(top.tolist()):
            for c in t:
                hits[(h, c)] += 1
    for (h, c), n in sorted(hits.items()):
        groups.append(dict(model=model, kv_head=h, channel=c, group=c // 32, traces=n, of=len(recs)))
    del lm
d = pd.DataFrame(rows); d.to_csv("results/review_probe_traces.csv", index=False)
pd.DataFrame(groups).to_csv("results/review_outlier_groups.csv", index=False)
same = d.pivot_table(index=["trace_model", "id", "sample"], columns="probe_model", values="input_sha256", aggfunc="first")
print("identical input hashes across checkpoints:", bool((same.iloc[:, 0] == same.iloc[:, 1]).all()), len(same))
print(d.groupby("probe_model")[["mean_groups_hit_per_head", "heads_with_outliers_in_one_group"]].mean())
g = pd.DataFrame(groups)
print(g.groupby(["model", "kv_head"]).apply(lambda x: sorted(x[x.traces >= x["of"] / 2].channel.tolist())).to_string())
