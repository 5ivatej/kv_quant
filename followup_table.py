"""Layer-0 K/V factorial (runs/followup/layer0): grade with the paper's rules, paired bootstrap vs INT3/BF16.

All nine arms come from the same follow-up sweep (same seeds/config), so every comparison is within-sweep.
Writes results/followup_layer0.csv and paper/tables/ablation.tex.
"""
import os
import numpy as np
import pandas as pd
from grading import load

RUN = "runs/followup/layer0"
ARMS = [  # (mode, label, group)
    ("bf16", "BF16 (all layers)", "ref"),
    ("int3", "INT3 (all layers)", "ref"),
    ("int3_skip0", "layer 0 K+V in BF16", "rescue"),
    ("int3_skipk0", "layer 0 K in BF16", "rescue"),
    ("int3_skipv0", "layer 0 V in BF16", "rescue"),
    ("int3_skip18", "layer 18 K+V in BF16 (control)", "rescue"),
    ("int3_only0", "layer 0 K+V in INT3", "harm"),
    ("int3_onlyk0", "layer 0 K in INT3", "harm"),
    ("int3_onlyv0", "layer 0 V in INT3", "harm"),
]


def paired(a, b, B=4000, seed=0):
    """Cluster bootstrap over problems of mean(acc_a - acc_b) (identical to ablation.py)."""
    pa = a.groupby("id").correct.mean(); pb = b.groupby("id").correct.mean()
    ids = pa.index.intersection(pb.index); dlt = (pa[ids] - pb[ids]).values
    bs = np.random.default_rng(seed).choice(dlt, (B, len(dlt))).mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return 100 * dlt.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5), min(1.0, max(p, 1 / B))


cols = ["mode", "id", "sample", "task", "correct", "cat", "finish_reason"]
d = pd.concat([pd.DataFrame(load(f"{RUN}/{m}.jsonl"))[cols] for m, _, _ in ARMS], ignore_index=True)
d["bench"] = d.task.map({"aime24": "AIME", "aime25": "AIME", "gpqa": "GPQA-D"})
d["loop"] = d.cat.str.startswith("loop")
d["trunc"] = d.finish_reason == "length"
assert (d.groupby("mode").size() == 876).all(), d.groupby("mode").size()

out = []
for m, lab, grp in ARMS:
    x = d[d["mode"] == m]
    r = dict(mode=m, label=lab, group=grp, n=len(x),
             aime=100 * x[x.bench == "AIME"].correct.mean(), gpqa=100 * x[x.bench == "GPQA-D"].correct.mean(),
             all=100 * x.correct.mean(), loop=100 * x.loop.mean(), trunc=100 * x.trunc.mean())
    base = "int3" if grp == "rescue" else "bf16"
    if m not in ("bf16", "int3"):
        r.update(zip(["d", "lo", "hi", "p"], paired(x, d[d["mode"] == base])))
        r["vs"] = base
    out.append(r)
out = pd.DataFrame(out)
os.makedirs("results", exist_ok=True)
out.to_csv("results/followup_layer0.csv", index=False)
print(out.round(2).to_string(index=False))


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


L = [r"\begin{tabular}{llrrrrl}", r"\toprule",
     r"Rest of cache & Layer-0 / layer-18 setting & AIME & GPQA-D & Loop (\%) & $\Delta$ (all) [95\% CI] & $p$ \\",
     r"\midrule"]
for _, r in out.iterrows():
    if r.group == "ref":
        rest, setting, delta, p = "---", r.label, "---", "---"
    else:
        rest = "INT3" if r.group == "rescue" else "BF16"
        setting = r.label
        delta = f"{r.d:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] vs.\\ {r.vs.upper()}"
        p = fp(r.p)
    if r["mode"] in ("int3_skip0", "int3_only0"):
        L.append(r"\midrule")
    L.append(f"{rest} & {setting} & {r.aime:.1f} & {r.gpqa:.1f} & {r.loop:.1f} & {delta} & {p} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open("paper/tables/ablation.tex", "w").write("\n".join(L) + "\n")
print("wrote paper/tables/ablation.tex")
