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


def paired(a, b, col="correct", B=4000, seed=0):
    """Question-weighted cluster bootstrap over problems of mean(col_a - col_b) (identical to ablation.py)."""
    pa = a.groupby("id")[col].mean(); pb = b.groupby("id")[col].mean()
    ids = pa.index.intersection(pb.index); dlt = (pa[ids] - pb[ids]).values.astype(float)
    bs = np.random.default_rng(seed).choice(dlt, (B, len(dlt))).mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return 100 * dlt.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5), min(1.0, max(p, 1 / B))


def fp(p):
    return "$p{<}0.001$" if p < 0.001 else f"$p{{=}}{p:.2f}$"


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
        r.update(zip(["dl", "dl_lo", "dl_hi", "dl_p"], paired(x, d[d["mode"] == base], "loop")))
        r["vs"] = base
    out.append(r)
out = pd.DataFrame(out)
os.makedirs("results", exist_ok=True)
out.to_csv("results/followup_layer0.csv", index=False)
print(out.round(2).to_string(index=False))




L = [r"\begin{tabular}{llrrrll}", r"\toprule",
     r"Rest & Layer-0 / layer-18 setting & AIME & GPQA-D & Loop (\%) & $\Delta$acc [95\% CI], $p$ & $\Delta$loop [95\% CI] \\",
     r"\midrule"]
for _, r in out.iterrows():
    if r.group == "ref":
        rest, setting, delta, dloop = "---", r.label, "---", "---"
    else:
        rest = "INT3" if r.group == "rescue" else "BF16"
        setting = r.label
        delta = f"{r.d:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}], {fp(r.p)}"
        dloop = f"{r.dl:+.1f} [{r.dl_lo:+.1f}, {r.dl_hi:+.1f}]"
    if r["mode"] in ("int3_skip0", "int3_only0"):
        L.append(r"\midrule")
    L.append(f"{rest} & {setting} & {r.aime:.1f} & {r.gpqa:.1f} & {r.loop:.1f} & {delta} & {dloop} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open("paper/tables/ablation.tex", "w").write("\n".join(L) + "\n")
print("wrote paper/tables/ablation.tex")


# ---------------- reviewer: loop-risk contrasts and the K x rest-of-cache interaction (paired, by problem)
def interaction(col, B=4000, seed=0):
    """Effect of quantizing layer-0 K with the rest BF16 (onlyk0 - bf16) vs with the rest INT3 (int3 - skipk0).
    Question-weighted: per-problem means, cluster bootstrap over problems."""
    per = d.pivot_table(index="id", columns="mode", values=col, aggfunc="mean")
    a = (per["int3_onlyk0"] - per["bf16"]).values          # K effect, rest BF16
    b = (per["int3"] - per["int3_skipk0"]).values          # K effect, rest INT3
    tot = (per["int3"] - per["bf16"]).values               # full INT3 effect
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (B, len(a)))
    out = {}
    for name, v in [("K_rest_bf16", a), ("K_rest_int3", b), ("interaction", b - a), ("full_int3", tot)]:
        bs = v[idx].mean(1)
        out[name] = (100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5))
    share = a[idx].mean(1) / tot[idx].mean(1)
    out["share_K_alone_of_full"] = (100 * a.mean() / tot.mean(), 100 * np.percentile(share, 2.5),
                                    100 * np.percentile(share, 97.5))
    return out


def contrast(col, terms, B=4000, seed=0):
    """Question-weighted linear contrast sum(c * per-problem mean of arm), cluster bootstrap over problems."""
    per = d.pivot_table(index="id", columns="mode", values=col, aggfunc="mean")
    v = sum(c * per[m] for m, c in terms).values
    idx = np.random.default_rng(seed).integers(0, len(v), (B, len(v)))
    bs = v[idx].mean(1)
    return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


# 2x2x2 factorial cells (layer-0 K, layer-0 V, other layers): interaction of K with the OTHER layers,
# holding layer-0 V fixed (the contrast above also changes layer-0 V together with the rest).
FACT = {
    "K_x_rest_V0_bf16": [("int3_skipv0", 1), ("int3_skip0", -1), ("int3_onlyk0", -1), ("bf16", 1)],
    "K_x_rest_V0_int3": [("int3", 1), ("int3_skipk0", -1), ("int3_only0", -1), ("int3_onlyv0", 1)],
    "V_rescue_vs_int3": [("int3_skipv0", 1), ("int3", -1)],
}

rows = []
for col in ["loop", "correct"]:
    d[col] = d[col].astype(float)
    for k, (m, lo, hi) in interaction(col).items():
        rows.append(dict(outcome=col, contrast=k, est=m, lo=lo, hi=hi))
    for k, terms in FACT.items():
        m, lo, hi = contrast(col, terms)
        rows.append(dict(outcome=col, contrast=k, est=m, lo=lo, hi=hi))
ia = pd.DataFrame(rows)
ia.to_csv("results/followup_interaction.csv", index=False)
print(ia.round(1).to_string(index=False))
