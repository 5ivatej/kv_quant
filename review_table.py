"""Third-review follow-ups (runs/followup/review): cache-scheme controls, crossed history x new-token design,
and the shared-bank layer-0 outlier-channel probe.

Writes results/review_schemes.csv, results/review_crossed.csv, results/review_outlier_probe.csv,
paper/tables/schemes.tex, paper/tables/crossed.tex and paper/figures/fig10_crossed.{pdf,png}.
All comparisons are question-weighted paired cluster bootstraps over problems (as in followup_table.py).
"""
import json, os
import numpy as np
import pandas as pd
from grading import load
from trace_io import read_jsonl

R = "runs/followup/review"
import argparse, crossed_io
_ap = argparse.ArgumentParser(); crossed_io.add_args(_ap); _args = _ap.parse_args()
CR, CR_PREFIX = crossed_io.resolve(_args.crossed_dir, _args.crossed_prefix, _args.require_guard)
THINK_END = 151668  # </think>


def frame(path):
    d = pd.DataFrame(load(path))
    d["bench"] = d.task.map({"aime24": "AIME", "aime25": "AIME", "gpqa": "GPQA-D"})
    d["correct"] = d.correct.astype(float)
    d["loop"] = d.cat.str.startswith("loop").astype(float)
    d["trunc"] = (d.finish_reason == "length").astype(float)
    return d


def qdiff(a, b, col):
    pa = a.groupby("id")[col].mean(); pb = b.groupby("id")[col].mean()
    ids = pa.index.intersection(pb.index)
    return (pa[ids] - pb[ids]).values.astype(float)


def boot(dlt, B=4000, seed=0):
    bs = np.random.default_rng(seed).choice(dlt, (B, len(dlt))).mean(1)
    p = min(1.0, max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / B))
    return 100 * dlt.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5), p


def ci(t):
    return f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"


# ---------------------------------------------------------------- 1. cache-scheme controls
SCHEMES = {
    "Qwen3-8B": [("bf16", "BF16", "runs/followup/layer0/bf16.jsonl.gz"),
                 ("int3", "INT3, per-token (main)", "runs/followup/layer0/int3.jsonl.gz"),
                 ("int3_bs32", "INT3, per-token, 32-token pages", f"{R}/8b/int3_bs32.jsonl.gz"),
                 ("int3_sinkk", "INT3, first-token keys in BF16", f"{R}/8b/int3_sinkk.jsonl.gz"),
                 ("int3_skipk0", "INT3, layer-0 keys in BF16", "runs/followup/layer0/int3_skipk0.jsonl.gz"),
                 ("int3_kivi", "INT3, KIVI-style per-channel keys", f"{R}/8b/int3_kivi.jsonl.gz")],
    "Qwen3-14B": [("bf16", "BF16", "runs/qwen3-14b/bf16.jsonl.gz"),
                  ("int3", "INT3, per-token (main)", "runs/qwen3-14b/int3.jsonl.gz"),
                  ("int3_bs32", "INT3, per-token, 32-token pages", f"{R}/14b/int3_bs32.jsonl.gz"),
                  ("int3_skipk0", "INT3, layer-0 keys in BF16", f"{R}/14b/int3_skipk0.jsonl.gz"),
                  ("int3_kivi", "INT3, KIVI-style per-channel keys", f"{R}/14b/int3_kivi.jsonl.gz")],
}
rows = []
for model, arms in SCHEMES.items():
    D = {m: frame(p) for m, _, p in arms}
    assert all(len(x) == 876 for x in D.values()), {m: len(x) for m, x in D.items()}
    for m, lab, _ in arms:
        x = D[m]
        r = dict(model=model, mode=m, label=lab, n=len(x),
                 aime=100 * x[x.bench == "AIME"].correct.mean(), gpqa=100 * x[x.bench == "GPQA-D"].correct.mean(),
                 loop=100 * x.loop.mean(), trunc=100 * x.trunc.mean())
        if m != "bf16":
            for base in ("bf16", "int3"):
                if m == base:
                    continue
                for col, k in (("correct", "acc"), ("loop", "loop")):
                    t = boot(qdiff(x, D[base], col))
                    r.update({f"d{k}_vs_{base}": t[0], f"d{k}_vs_{base}_lo": t[1], f"d{k}_vs_{base}_hi": t[2],
                              f"d{k}_vs_{base}_p": t[3]})
        rows.append(r)
sch = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
sch.to_csv("results/review_schemes.csv", index=False)
print(sch[["model", "mode", "aime", "gpqa", "loop", "dacc_vs_bf16", "dacc_vs_int3", "dloop_vs_int3"]].round(1).to_string(index=False))


def cell(r, k, base):
    if pd.isna(r.get(f"d{k}_vs_{base}", np.nan)):
        return "--"
    return f"{r[f'd{k}_vs_{base}']:+.1f} [{r[f'd{k}_vs_{base}_lo']:+.1f}, {r[f'd{k}_vs_{base}_hi']:+.1f}]"


tex = [r"\begin{tabular}{llrrrlll}", r"\toprule",
       r"Model & Cache & AIME & GPQA-D & Loop (\%) & $\Delta$acc vs.\ BF16 & $\Delta$acc vs.\ INT3 & $\Delta$loop vs.\ INT3 \\",
       r"\midrule"]
for i, model in enumerate(SCHEMES):
    if i:
        tex.append(r"\midrule")
    for _, r in sch[sch.model == model].iterrows():
        tex.append(f"{model if r['mode'] == 'bf16' else ''} & {r['label']} & {r.aime:.1f} & {r.gpqa:.1f} & {r.loop:.1f} & "
                   f"{cell(r, 'acc', 'bf16')} & {cell(r, 'acc', 'int3')} & {cell(r, 'loop', 'int3')} \\\\")
tex += [r"\bottomrule", r"\end{tabular}"]
os.makedirs("paper/tables", exist_ok=True)
open("paper/tables/schemes.tex", "w").write("\n".join(tex) + "\n")

# ---------------------------------------------------------------- 2. crossed history x new-token design (Qwen3-8B)
pre = {(r["id"], r["sample"]): r["token_ids"] for r in read_jsonl(CR_PREFIX)}
CELLS = [("bf16", "BF16", "BF16"), ("int3_newq", "BF16", "INT3"), ("int3_histt", "INT3", "BF16"), ("int3_allt", "INT3", "INT3")]
crows, ceff = [], []
for L in (4096, 12288):
    D = {}
    for m, _, _ in CELLS:
        d = frame(f"{CR}/{L}/{m}.jsonl.gz")
        assert len(d) == 371 and set(zip(d.id, d["sample"])) == set(pre), (L, m, len(d))
        d["thinking"] = [THINK_END not in pre[(i, s)][:L] for i, s in zip(d.id, d["sample"])]
        D[m] = d
    for pop in ("all", "thinking"):
        S = {m: (d if pop == "all" else d[d.thinking]) for m, d in D.items()}
        for m, h, nw in CELLS:
            x = S[m]
            crows.append(dict(L=L, pop=pop, mode=m, history=h, new=nw, n=len(x), acc=100 * x.correct.mean(),
                              loop=100 * x.loop.mean(), trunc=100 * x.trunc.mean()))
        for col in ("correct", "loop"):
            q = {m: S[m].groupby("id")[col].mean() for m, _, _ in CELLS}
            ids = q["bf16"].index
            for v in q.values():
                ids = ids.intersection(v.index)
            b, n, h, a = (q[m][ids].values.astype(float) for m, _, _ in CELLS)
            for name, dl in (("history", ((h - b) + (a - n)) / 2), ("new", ((n - b) + (a - h)) / 2),
                             ("history_alone", h - b), ("new_alone", n - b), ("interaction", a - h - n + b),
                             ("both_vs_bf16", a - b)):
                t = boot(dl)
                ceff.append(dict(L=L, pop=pop, outcome=col, effect=name, d=t[0], lo=t[1], hi=t[2], p=t[3]))
cr = pd.DataFrame(crows); ce = pd.DataFrame(ceff)
cr.to_csv("results/review_crossed.csv", index=False)
ce.to_csv("results/review_crossed_effects.csv", index=False)
print(cr.round(1).to_string(index=False))
print(ce[ce["pop"] == "all"].round(1).to_string(index=False))

E = lambda L, o, e, pop="all": ce[(ce.L == L) & (ce["pop"] == pop) & (ce.outcome == o) & (ce.effect == e)].iloc[0]
tex = [r"\begin{tabular}{llrrrr}", r"\toprule",
       r"Branch at & History / new tokens & $n$ & Accuracy (\%) & Loop (\%) & Truncated (\%) \\", r"\midrule"]
for i, L in enumerate((4096, 12288)):
    if i:
        tex.append(r"\midrule")
    for j, (m, h, nw) in enumerate(CELLS):
        r = cr[(cr.L == L) & (cr["pop"] == "all") & (cr["mode"] == m)].iloc[0]
        tex.append(f"{f'{L:,}'.replace(',', '{,}') if j == 0 else ''} & {h} / {nw} & {r.n} & {r.acc:.1f} & {r.loop:.1f} & {r.trunc:.1f} \\\\")
    for o, lab in (("loop", "loop"), ("correct", "acc.")):
        e = E(L, o, "interaction")
        tex.append(rf" & \multicolumn{{5}}{{l}}{{\emph{{interaction ({lab}):}} {ci((e.d, e.lo, e.hi))}}} \\")
tex += [r"\bottomrule", r"\end{tabular}"]
open("paper/tables/crossed.tex", "w").write("\n".join(tex) + "\n")

# ---------------------------------------------------------------- 3. shared-bank layer-0 outlier-channel probe
V = [("int3_keys_only", "INT3 keys (per-token g32)"),
     ("int3_restore_high", "then restore the 4 high-energy channels"),
     ("int3_fit_without_random", "fit range without 4 random channels"),
     ("int3_fit_without_high", "fit range without the 4 high-energy channels"),
     ("int3_restore_rest", "quantize only the 4 high-energy channels")]
prow = []
for m in ("Qwen3-8B", "Qwen3-14B"):
    recs = list(read_jsonl(f"{R}/matched-{m}.jsonl.gz"))
    for v, lab in V:
        kl = np.array([r["layers"][0][v]["kl"] for r in recs])
        bs = np.random.default_rng(0).choice(kl, (4000, len(kl))).mean(1)
        prow.append(dict(model=m, variant=v, label=lab, n=len(kl), kl=kl.mean(), lo=np.percentile(bs, 2.5),
                         hi=np.percentile(bs, 97.5), kerr=np.mean([r["layers"][0][v]["kerr"] for r in recs]),
                         kl_on_8b=np.mean([r["layers"][0][v]["kl"] for r in recs if r["trace_model"].endswith("8B")]),
                         kl_on_14b=np.mean([r["layers"][0][v]["kl"] for r in recs if r["trace_model"].endswith("14B")])))
    rest = np.array([np.mean([x["int3"]["kl"] for x in r["layers"][1:]]) for r in recs])
    prow.append(dict(model=m, variant="int3_other_layers", label="INT3, mean over layers 1+", n=len(rest), kl=rest.mean()))
pr = pd.DataFrame(prow)
pr.to_csv("results/review_outlier_probe.csv", index=False)
# paired per-trace contrasts vs plain INT3 keys (same trace, same checkpoint); bootstrap over traces
paired = []
for m in ("Qwen3-8B", "Qwen3-14B"):
    recs = list(read_jsonl(f"{R}/matched-{m}.jsonl.gz"))
    for r in recs:
        base = r["layers"][0]["int3_keys_only"]["kl"]
        paired.append(dict(model=m, trace_model=r["trace_model"], id=r["id"], sample=r["sample"],
                           prompt_sha256=r["prompt_sha256"], keys_only=base,
                           **{f"{v}_minus_keys_only": r["layers"][0][v]["kl"] - base for v, _ in V[1:]}))
pp = pd.DataFrame(paired)
pp.to_csv("results/review_outlier_probe_paired.csv", index=False)
for m, x in pp.groupby("model"):
    for v, _ in V[1:]:
        dl = x[f"{v}_minus_keys_only"].values
        bs = np.random.default_rng(0).choice(dl, (4000, len(dl))).mean(1)
        print(f"{m} {v} - keys_only: {dl.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
print(pr.round(3).to_string(index=False))

# ---------------------------------------------------------------- figure 10
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": "#9c9c9c", "axes.linewidth": 0.6, "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.labelcolor": "#191919", "text.color": "#191919", "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42})
COLS = {"bf16": "#257de0", "int3_newq": "#9fc5f0", "int3_histt": "#b9aaf0", "int3_allt": "#6a4ce2"}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for ax, (col, ylab) in zip(axes, (("loop", "repetition loops (% of traces)"), ("acc", "accuracy (%)"))):
    for i, L in enumerate((4096, 12288)):
        for j, (m, h, nw) in enumerate(CELLS):
            r = cr[(cr.L == L) & (cr["pop"] == "all") & (cr["mode"] == m)].iloc[0]
            x = i * 5 + j
            ax.bar(x, r[col], 0.86, color=COLS[m], edgecolor="white", linewidth=1.5,
                   label=f"history {h} / new {nw}" if i == 0 else None)
            ax.annotate(f"{r[col]:.1f}", (x, r[col]), xytext=(0, 2), textcoords="offset points", ha="center",
                        fontsize=7, color="#191919")
    ax.set_xticks([1.5, 6.5]); ax.set_xticklabels(["branch at 4,096", "branch at 12,288"])
    ax.set_ylabel(ylab); ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.set_ylim(0, max(cr[col]) * 1.18)
axes[0].legend(loc="upper left", ncol=1, fontsize=7, handlelength=1.0)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"paper/figures/fig10_crossed.{ext}", bbox_inches="tight", **({"dpi": 200} if ext == "png" else {}))
print("wrote fig10_crossed")
