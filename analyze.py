"""Grade traces, detect loops, build failure taxonomy, length-bucketed curves, figures + tables.

python analyze.py --runs runs/qwen3-8b --tag qwen3-8b
"""
import argparse, json, os, re, collections, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--out", default="results")
ap.add_argument("--max_tokens", type=int, default=32768)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MODE_ORDER = ["bf16", "fp8", "int4", "int3", "int2"]
MODE_LABEL = {"bf16": "BF16", "fp8": "FP8 (E4M3)", "int4": "INT4-g32", "int3": "INT3-g32", "int2": "INT2-g32"}

from grading import *  # noqa: F401,F403  (grade, loop detectors, classify, load)



rows = []
for rd in args.runs:
    model = os.path.basename(rd.rstrip("/"))
    for m in MODE_ORDER:
        p = os.path.join(rd, f"{m}.jsonl")
        if os.path.exists(p) or os.path.exists(p + ".gz"):
            for r in load(p):
                r["model_tag"] = model
                rows.append(r)
df = pd.DataFrame(rows)
df.to_parquet(os.path.join(args.out, "graded.parquet"))
print("loaded", len(df), "traces")

df["bench"] = df["task"].map({"aime24": "AIME", "aime25": "AIME", "gpqa": "GPQA-D"})
df["truncated"] = df["finish_reason"] == "length"
df["loop"] = df["cat"].str.startswith("loop")


def bootstrap_ci(x, B=1000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (B, len(x))).mean(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# ---------------------------------------------------------------- main table
tab = []
for (mt, mode, bench), g in df.groupby(["model_tag", "mode", "bench"]):
    lo, hi = bootstrap_ci(g.correct)
    tab.append(dict(model=mt, mode=mode, bench=bench, n=len(g), acc=100 * g.correct.mean(),
                    acc_lo=100 * lo, acc_hi=100 * hi,
                    mean_len=g.n_tokens.mean(), median_len=g.n_tokens.median(),
                    trunc=100 * g.truncated.mean(), loop=100 * g.loop.mean(),
                    doubt=g.doubt.mean(), rep32=g.rep32.mean()))
tab = pd.DataFrame(tab)
tab["mode"] = pd.Categorical(tab["mode"], MODE_ORDER, ordered=True)
tab = tab.sort_values(["model", "bench", "mode"])
tab.to_csv(os.path.join(args.out, "main_table.csv"), index=False)
print(tab.round(2).to_string(index=False))

# ---------------------------------------------------------------- per-problem paired difficulty
# reference trace length per problem = median BF16 length (an intrinsic difficulty measure,
# independent of the quantized run, so bucketing doesn't condition on the outcome)
ref = df[df["mode"] == "bf16"].groupby(["model_tag", "id"]).n_tokens.median().rename("ref_len")
df = df.join(ref, on=["model_tag", "id"])
ref_acc = df[df["mode"] == "bf16"].groupby(["model_tag", "id"]).correct.mean().rename("ref_acc")
df = df.join(ref_acc, on=["model_tag", "id"])

BUCKETS = [0, 4096, 8192, 12288, 16384, 24576, 32769]
BLAB = ["<4k", "4–8k", "8–12k", "12–16k", "16–24k", "24–32k"]
df["len_bucket"] = pd.cut(df.n_tokens, BUCKETS, labels=BLAB, right=False)
df["ref_bucket"] = pd.cut(df.ref_len, BUCKETS, labels=BLAB, right=False)
df.to_parquet(os.path.join(args.out, "graded.parquet"))

colors = {"bf16": "#2b6cb0", "fp8": "#38a169", "int4": "#dd6b20", "int3": "#c53030", "int2": "#6b46c1"}


def curve(ax, key, metric, models, bench=None, ylabel="", pct=True):
    for mt in models:
        for m in MODE_ORDER:
            g = df[(df.model_tag == mt) & (df["mode"] == m)]
            if bench:
                g = g[g.bench == bench]
            if g.empty:
                continue
            xs, ys, los, his = [], [], [], []
            for i, b in enumerate(BLAB):
                gb = g[g[key] == b]
                if len(gb) < 8:
                    continue
                v = gb[metric].astype(float)
                lo, hi = bootstrap_ci(v)
                xs.append(i); ys.append(v.mean()); los.append(lo); his.append(hi)
            if not xs:
                continue
            s = 100 if pct else 1
            ls = "-" if mt.endswith("8b") else "--"
            ax.plot(xs, np.array(ys) * s, ls, marker="o", color=colors[m], label=f"{MODE_LABEL[m]}" + (f" ({mt})" if len(models) > 1 else ""))
            ax.fill_between(xs, np.array(los) * s, np.array(his) * s, color=colors[m], alpha=0.12)
    ax.set_xticks(range(len(BLAB))); ax.set_xticklabels(BLAB)
    ax.set_ylabel(ylabel); ax.grid(alpha=0.3)


models = sorted(df.model_tag.unique())
for mt in models:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    curve(axes[0], "ref_bucket", "correct", [mt], ylabel="Accuracy (%)")
    axes[0].set_xlabel("Problem difficulty: median BF16 trace length")
    axes[0].set_title("Accuracy vs. reference trace length")
    curve(axes[1], "len_bucket", "correct", [mt], ylabel="Accuracy (%)")
    axes[1].set_xlabel("Realized trace length (tokens)")
    axes[1].set_title("Accuracy vs. realized trace length")
    curve(axes[2], "ref_bucket", "loop", [mt], ylabel="Loop rate (%)")
    axes[2].set_xlabel("Problem difficulty: median BF16 trace length")
    axes[2].set_title("Reasoning-loop rate")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{mt}: KV-cache precision vs. trace length (AIME24/25 + GPQA-Diamond)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, f"fig_curves_{mt}.pdf")); fig.savefig(os.path.join(args.out, f"fig_curves_{mt}.png"), dpi=150)
    plt.close(fig)

    # length distribution shift
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in MODE_ORDER:
        g = df[(df.model_tag == mt) & (df["mode"] == m)]
        if g.empty:
            continue
        ax.hist(g.n_tokens, bins=np.arange(0, 33793, 1024), histtype="step", lw=1.6, color=colors[m], label=MODE_LABEL[m], density=True)
    ax.axvline(args.max_tokens, color="k", ls=":", lw=1)
    ax.set_xlabel("Generated tokens"); ax.set_ylabel("Density"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title(f"{mt}: trace-length distribution")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, f"fig_lenhist_{mt}.pdf")); fig.savefig(os.path.join(args.out, f"fig_lenhist_{mt}.png"), dpi=150)
    plt.close(fig)

    # taxonomy stacked bar (failures only)
    cats = ["terminated: wrong answer", "terminated: no final answer",
            "budget exhausted: non-repetitive (self-doubt / over-exploration)",
            "loop: near-verbatim repetition (truncated)", "loop: verbatim cycle (truncated)",
            "degenerate: language/charset drift"]
    ccol = ["#a0aec0", "#718096", "#ecc94b", "#ed8936", "#c53030", "#6b46c1"]
    fig, ax = plt.subplots(figsize=(7, 4))
    present = [m for m in MODE_ORDER if (df[(df.model_tag == mt) & (df["mode"] == m)]).shape[0]]
    bottom = np.zeros(len(present))
    for c, col in zip(cats, ccol):
        vals = np.array([100 * (df[(df.model_tag == mt) & (df["mode"] == m)].cat == c).mean() for m in present])
        ax.bar([MODE_LABEL[m] for m in present], vals, bottom=bottom, color=col, label=c)
        bottom += vals
    ax.set_ylabel("% of all traces"); ax.set_title(f"{mt}: failure taxonomy")
    ax.legend(fontsize=7, loc="upper left"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, f"fig_taxonomy_{mt}.pdf")); fig.savefig(os.path.join(args.out, f"fig_taxonomy_{mt}.png"), dpi=150)
    plt.close(fig)

# taxonomy table
tax = (df.groupby(["model_tag", "mode"]).cat.value_counts(normalize=True).mul(100).rename("pct").reset_index())
tax.to_csv(os.path.join(args.out, "taxonomy.csv"), index=False)

# bucket tables
bt = (df.groupby(["model_tag", "mode", "ref_bucket"], observed=True)
        .agg(n=("correct", "size"), acc=("correct", "mean"), loop=("loop", "mean"),
             trunc=("truncated", "mean"), doubt=("doubt", "mean"), mean_len=("n_tokens", "mean"))
        .reset_index())
bt.to_csv(os.path.join(args.out, "bucket_table.csv"), index=False)

# paired per-problem accuracy deltas vs bf16 (problem-level pass rates)
pp = df.groupby(["model_tag", "mode", "id"]).correct.mean().unstack("mode")
pp.to_csv(os.path.join(args.out, "per_problem_passrate.csv"))
print("wrote results to", args.out)
