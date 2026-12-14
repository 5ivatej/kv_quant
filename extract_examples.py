"""Pick real trace excerpts for the qualitative figure -> results/examples.json"""
import json, re
import pandas as pd
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
g = pd.read_parquet("results/graded.parquet")
on = pd.read_parquet("results/onsets.parquet")
g8 = g[g.model_tag == "qwen3-8b"]
bf_acc = g8[g8["mode"] == "bf16"].groupby("id").correct.mean()


def load(mode, pid, s):
    for l in open(f"runs/qwen3-8b/{mode}.jsonl"):
        t = json.loads(l)
        if t["id"] == pid and t["sample"] == s:
            return t


def clean(s):
    return re.sub(r"\s+", " ", s).strip()


ex = []
# (a) INT3: coherent reasoning, then stutter collapse; on a problem BF16 solves reliably
o = on[(on.model_tag == "qwen3-8b") & (on["mode"] == "int3") & on.onset.notna() & (on.task != "gpqa")]
o = o[o.id.map(bf_acc) >= 0.85].sort_values("onset")
r = o.iloc[len(o) // 2]
t = load("int3", r.id, int(r["sample"])); ids = t["token_ids"]; k = int(r.onset)
ex.append(dict(mode="int3", title=f"(a) INT3 · {r.id} (BF16 solves {100*bf_acc[r.id]:.0f}%) — collapse at token ≈{k:,}, then loops to the 32k budget",
               text="… " + clean(tok.decode(ids[k - 160:k + 40])) + "  ⟶ [+" + f"{len(ids)-k-40:,}" + " tokens] … " + clean(tok.decode(ids[-60:]))))

# (b) INT3 long-period loop (paragraph-level cycle)
cand = []
for l in open("runs/qwen3-8b/int3.jsonl"):
    tt = json.loads(l)
    if tt["finish_reason"] != "length":
        continue
    import numpy as np
    x = np.asarray(tt["token_ids"][-4096:])
    per = next((p for p in range(17, 1025) if (x[p:] == x[:-p]).mean() >= 0.9), 0)
    if per >= 40:
        cand.append((per, tt))
if cand:
    cand.sort(key=lambda z: z[0])
    per, tt = cand[len(cand) // 2]
    ex.append(dict(mode="int3", title=f"(b) INT3 · {tt['id']} — verbatim cycle with period {per} tokens (repeated until truncation)",
                   text=clean(tok.decode(tt["token_ids"][-per * 2:]))))

# (c) INT4 silent failure: clean termination, confident wrong answer on a problem BF16 always solves
w = g8[(g8["mode"] == "int4") & (~g8.correct) & (g8.finish_reason == "stop") & (g8.task != "gpqa")]
w = w[w.id.map(bf_acc) >= 0.99]
if len(w):
    r = w.sort_values("n_tokens").iloc[len(w) // 2]
    t = load("int4", r.id, int(r["sample"]))
    ans = t["text"].split("</think>")[-1]
    ex.append(dict(mode="int4", title=f"(c) INT4 · {r.id} (BF16: 8/8) — clean stop after {r.n_tokens:,} tokens, wrong answer {r.pred} (gold {r.answer})",
                   text=clean(ans)[max(0, clean(ans).rfind("boxed") - 520):clean(ans).rfind("boxed") + 40]))

# (d) INT2: degeneration from the first few hundred tokens
t = json.loads(open("runs/qwen3-8b/int2.jsonl").readline())
ex.append(dict(mode="int2", title=f"(d) INT2 · {t['id']} — degenerates almost immediately",
               text=clean(tok.decode(t["token_ids"][:220]))))
json.dump(ex, open("results/examples.json", "w"), indent=1, ensure_ascii=False)
for e in ex:
    print(e["title"]); print("   ", e["text"][:400]); print()
