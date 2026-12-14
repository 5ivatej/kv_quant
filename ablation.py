"""Layer-skip ablation: Qwen3-8B INT3 with one layer's KV kept in BF16.

Compares runs/qwen3-8b/int3_skip{L}.jsonl against INT3 and BF16 (same requests, same seeds).
Writes results/ablation.csv and paper/tables/ablation.tex.
Requires results/graded.parquet from analyze.py.
"""
import glob, os, re
import numpy as np
import pandas as pd
from grading import load

g = pd.read_parquet("results/graded.parquet")
g = g[g.model_tag == "qwen3-8b"]
base = g[g["mode"].isin(["bf16", "int3"])][["mode", "id", "sample", "task", "correct", "cat", "finish_reason"]]

rows = []
for p in sorted(glob.glob("runs/qwen3-8b/int3_skip*.jsonl")):
    m = os.path.basename(p)[:-6]
    if os.path.getsize(p) == 0:
        continue
    d = pd.DataFrame(load(p))[["mode", "id", "sample", "task", "correct", "cat", "finish_reason"]]
    rows.append(d)
    print(f"{m}: {len(d)} traces")
if not rows:
    raise SystemExit("no ablation runs yet")
allr = pd.concat([base] + rows, ignore_index=True)
allr["bench"] = allr.task.map({"aime24": "AIME", "aime25": "AIME", "gpqa": "GPQA-D"})
allr["loop"] = allr.cat.str.startswith("loop")
allr["trunc"] = allr.finish_reason == "length"

# restrict every mode to requests completed in ALL modes (ablation may be partial while running)
modes = list(allr["mode"].unique())
key = allr.groupby(["id", "sample"])["mode"].nunique()
full = key[key == len(modes)].index
allr = allr.set_index(["id", "sample"]).loc[full].reset_index()


def paired(a, b, B=4000, seed=0):
    """cluster bootstrap over problems of mean(acc_a - acc_b); returns delta, lo, hi, p."""
    pa = a.groupby("id").correct.mean(); pb = b.groupby("id").correct.mean()
    ids = pa.index.intersection(pb.index); dlt = (pa[ids] - pb[ids]).values
    rng = np.random.default_rng(seed)
    bs = rng.choice(dlt, (B, len(dlt))).mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return 100 * dlt.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5), min(1.0, max(p, 1 / B))


order = ["bf16", "int3"] + sorted([m for m in modes if m.startswith("int3_skip")],
                                  key=lambda s: int(re.findall(r"\d+", s.split("skip")[1])[0]))
out = []
for m in order:
    for bench in ["AIME", "GPQA-D", "All"]:
        d = allr[allr["mode"] == m] if bench == "All" else allr[(allr["mode"] == m) & (allr.bench == bench)]
        r = dict(mode=m, bench=bench, n=len(d), acc=100 * d.correct.mean(), loop=100 * d.loop.mean(),
                 trunc=100 * d.trunc.mean())
        if m != "int3":
            i3 = allr[allr["mode"] == "int3"] if bench == "All" else allr[(allr["mode"] == "int3") & (allr.bench == bench)]
            r.update(zip(["d_vs_int3", "lo", "hi", "p"], paired(d, i3)))
        out.append(r)
out = pd.DataFrame(out)
os.makedirs("results", exist_ok=True)
out.to_csv("results/ablation.csv", index=False)
print(out.round(3).to_string(index=False))

# ---- LaTeX table
LAB = {"bf16": "BF16 (all layers)", "int3": "INT3 (all layers)"}
nL = 36
L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
     r"KV cache (Qwen3-8B) & AIME & GPQA-D & Loop (\%) & $\Delta$ vs.\ INT3 (all) & $p$ \\", r"\midrule"]
for m in order:
    lab = LAB.get(m) or (f"INT3, layer {m.split('skip')[1].replace('-', ',')} in BF16")
    a = out[(out["mode"] == m) & (out.bench == "AIME")].iloc[0]
    gq = out[(out["mode"] == m) & (out.bench == "GPQA-D")].iloc[0]
    al = out[(out["mode"] == m) & (out.bench == "All")].iloc[0]
    if m == "int3":
        dl = "---"; pv = "---"
    else:
        dl = f"{al.d_vs_int3:+.1f} [{al.lo:+.1f}, {al.hi:+.1f}]"; pv = "$<$0.001" if al.p < 1e-3 else f"{al.p:.3f}"
    L.append(f"{lab} & {a.acc:.1f} & {gq.acc:.1f} & {al.loop:.1f} & {dl} & {pv} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
os.makedirs("paper/tables", exist_ok=True)
open("paper/tables/ablation.tex", "w").write("\n".join(L) + "\n")
print("wrote paper/tables/ablation.tex; requests compared:", len(full))
