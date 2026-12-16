"""Extra analyses: loop-onset survival / hazard, paired cluster-bootstrap deltas, logistic interaction.

python stats.py --runs runs/qwen3-8b [runs/qwen3-14b] --out results
"""
from trace_io import read_jsonl
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--out", default="results")
args = ap.parse_args()

MODES = ["bf16", "fp8", "int4", "int3", "int2"]
LAB = {"bf16": "BF16", "fp8": "FP8", "int4": "INT4", "int3": "INT3", "int2": "INT2"}
COL = {"bf16": "#2b6cb0", "fp8": "#38a169", "int4": "#dd6b20", "int3": "#c53030", "int2": "#6b46c1"}
W, S, N = 2048, 256, 32  # window, stride, n-gram


def loop_onset(ids):
    """First token index at which a 2048-token window becomes >=50% repeated 32-grams
    and stays repetitive through the end of the trace. None if never."""
    L = len(ids)
    if L < W:
        return None
    onset = None
    for start in range(0, L - W + 1, S):
        x = ids[start:start + W]
        seen, rep = set(), 0
        for i in range(W - N + 1):
            h = hash(tuple(x[i:i + N]))
            rep += h in seen
            seen.add(h)
        frac = rep / (W - N + 1)
        if frac >= 0.5:
            if onset is None:
                onset = start
        else:
            onset = None
    return onset


rows = []
for rd in args.runs:
    tag = os.path.basename(rd.rstrip("/"))
    for m in MODES:
        p = os.path.join(rd, f"{m}.jsonl")
        if not (os.path.exists(p) or os.path.exists(p + ".gz")):
            continue
        for r in read_jsonl(p):
            rows.append(dict(model_tag=tag, mode=m, id=r["id"], sample=r["sample"], n_tokens=r["n_tokens"],
                             finish=r["finish_reason"], onset=loop_onset(r["token_ids"])))
on = pd.DataFrame(rows)
g = pd.read_parquet(os.path.join(args.out, "graded.parquet"))
on = on.merge(g[["model_tag", "mode", "id", "sample", "correct", "ref_len", "task", "cat"]],
              on=["model_tag", "mode", "id", "sample"], how="left")
on.to_parquet(os.path.join(args.out, "onsets.parquet"))

# ---- survival: P(no loop yet by token t), Kaplan–Meier with censoring at trace end
grid = np.arange(0, 32769, 512)
summary = []
for tag in sorted(on.model_tag.unique()):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m in MODES:
        d = on[(on.model_tag == tag) & (on["mode"] == m)]
        if d.empty:
            continue
        ev = d.onset.notna().values
        t = np.where(ev, d.onset.fillna(0).values, d.n_tokens.values)
        surv, haz = [], []
        S_ = 1.0
        for a, b in zip(grid[:-1], grid[1:]):
            at_risk = (t >= a).sum()
            events = ((t >= a) & (t < b) & ev).sum()
            h = events / at_risk if at_risk else np.nan
            haz.append(h)
            S_ *= (1 - (h if at_risk else 0))
            surv.append(S_)
        axes[0].step(grid[1:], np.array(surv) * 100, where="post", color=COL[m], label=LAB[m], lw=2)
        hz = pd.Series(haz).rolling(4, min_periods=1, center=True).mean() * 1000 / 512
        axes[1].plot(grid[1:], hz, color=COL[m], label=LAB[m], lw=2)
        summary.append(dict(model=tag, mode=m, loop_frac=100 * ev.mean(),
                            onset_median=np.median(d.onset.dropna()) if ev.any() else np.nan,
                            onset_p10=np.percentile(d.onset.dropna(), 10) if ev.any() else np.nan,
                            surv_at_8k=100 * surv[8192 // 512 - 1], surv_at_16k=100 * surv[16384 // 512 - 1],
                            surv_at_32k=100 * surv[-1]))
    axes[0].set_xlabel("Generated tokens"); axes[0].set_ylabel("Traces not yet in a loop (%)")
    axes[0].set_title("Loop-free survival (Kaplan–Meier)"); axes[0].grid(alpha=.3); axes[0].legend()
    axes[1].set_xlabel("Generated tokens"); axes[1].set_ylabel("Loop-onset hazard (per 1k tokens)")
    axes[1].set_title("Hazard of entering a loop"); axes[1].grid(alpha=.3); axes[1].set_yscale("symlog", linthresh=1e-3)
    fig.suptitle(f"{tag}: when do reasoning loops begin?")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"fig_survival_{tag}.pdf")); fig.savefig(os.path.join(args.out, f"fig_survival_{tag}.png"), dpi=150)
    plt.close(fig)
pd.DataFrame(summary).round(2).to_csv(os.path.join(args.out, "loop_onset_summary.csv"), index=False)
print(pd.DataFrame(summary).round(1).to_string(index=False))

# ---- paired cluster bootstrap (resample problems) for delta accuracy vs bf16
rng = np.random.default_rng(0)
deltas = []
for tag in sorted(g.model_tag.unique()):
    pp = g[g.model_tag == tag].groupby(["bench", "id", "mode"]).correct.mean().unstack("mode")
    for bench in ["AIME", "GPQA-D"]:
        P = pp.loc[bench]
        for m in MODES[1:]:
            if m not in P or "bf16" not in P:
                continue
            dlt = (P[m] - P["bf16"]).dropna().values
            bs = rng.choice(dlt, (5000, len(dlt))).mean(1)
            deltas.append(dict(model=tag, bench=bench, mode=m, delta=100 * dlt.mean(),
                               lo=100 * np.percentile(bs, 2.5), hi=100 * np.percentile(bs, 97.5),
                               p_two_sided=min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())),
                               n_problems=len(dlt)))
dd = pd.DataFrame(deltas)
dd.to_csv(os.path.join(args.out, "paired_deltas.csv"), index=False)
print(dd.round(3).to_string(index=False))

# ---- length-interaction: does the INT4/INT3 penalty grow with reference length? (logistic GLM)
try:
    import statsmodels.formula.api as smf
    res = []
    for tag in sorted(g.model_tag.unique()):
        for m in ["fp8", "int4", "int3"]:
            d = g[(g.model_tag == tag) & g["mode"].isin(["bf16", m])].copy()
            if d["mode"].nunique() < 2:
                continue
            d["q"] = (d["mode"] == m).astype(int)
            d["loglen"] = np.log2(d.ref_len / 8192)
            d["y"] = d.correct.astype(int)
            fit = smf.glm("y ~ q * loglen + C(bench)", d, family=__import__("statsmodels.api").api.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(d.id)[0]})
            res.append(dict(model=tag, mode=m, q=fit.params["q"], q_p=fit.pvalues["q"],
                            qxlen=fit.params["q:loglen"], qxlen_p=fit.pvalues["q:loglen"]))
    rr = pd.DataFrame(res)
    rr.to_csv(os.path.join(args.out, "glm_interaction.csv"), index=False)
    print(rr.round(4).to_string(index=False))
except ImportError:
    print("statsmodels missing; skipping GLM")

# ---- premature termination: finished traces much shorter than the BF16 reference length
pre = []
for tag in sorted(g.model_tag.unique()):
    for m in [x for x in ["bf16", "fp8", "int4", "int3", "int2"] if x in set(g[g.model_tag == tag]["mode"])]:
        for bench in ["AIME", "GPQA-D"]:
            n_all = ((g.model_tag == tag) & (g["mode"] == m) & (g.bench == bench)).sum()
            d = g[(g.model_tag == tag) & (g["mode"] == m) & (g.bench == bench) & (~g.truncated)]
            if len(d) == 0:
                continue
            ratio = d.n_tokens / d.ref_len
            short = ratio < 0.5
            # early-stop rate is reported as % of ALL traces (matches the paper's table caption)
            pre.append(dict(model=tag, mode=m, bench=bench, n_finished=len(d), pct_short=100 * short.sum() / n_all,
                            acc_short=100 * d.correct[short].mean() if short.any() else np.nan,
                            acc_rest=100 * d.correct[~short].mean() if (~short).any() else np.nan,
                            median_ratio=ratio.median()))
pre = pd.DataFrame(pre)
pre.to_csv(os.path.join(args.out, "premature.csv"), index=False)
print(pre.round(2).to_string(index=False))
