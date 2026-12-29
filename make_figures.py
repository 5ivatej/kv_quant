"""Publication figures for the paper -> paper/figures/*.pdf (+ .png previews).

Run after analyze.py and stats.py:  python make_figures.py
"""
import json, os, glob, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "paper/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": "#9c9c9c", "axes.linewidth": 0.6, "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.labelcolor": "#191919", "text.color": "#191919", "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
# validated (scripts/validate_palette.js, light): all hard checks pass; contrast WARN -> direct labels + markers + tables
MODES = ["bf16", "fp8", "int4", "int3", "int2"]
LAB = {"bf16": "BF16", "fp8": "FP8", "int4": "INT4", "int3": "INT3", "int2": "INT2"}
COL = {"bf16": "#257de0", "fp8": "#00b894", "int4": "#f47230", "int3": "#6a4ce2", "int2": "#ee7fac"}
MRK = {"bf16": "o", "fp8": "s", "int4": "^", "int3": "D", "int2": "v"}
MODEL_LAB = {"qwen3-8b": "Qwen3-8B", "qwen3-14b": "Qwen3-14B"}

g = pd.read_parquet("results/graded.parquet")
on = pd.read_parquet("results/onsets.parquet") if os.path.exists("results/onsets.parquet") else None
models = [m for m in ["qwen3-8b", "qwen3-14b"] if m in set(g.model_tag)]
BL = ["<4k", "4–8k", "8–12k", "12–16k", "16–24k", "24–32k"]


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def boot(x, groups=None, B=2000, seed=0):
    """Percentile bootstrap of a mean; with `groups`, resample whole clusters (questions)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    if groups is None:
        bs = rng.choice(x, (B, len(x))).mean(1)
    else:
        df = pd.DataFrame(dict(x=x, g=np.asarray(groups))).groupby("g").x.agg(["sum", "count"])
        s, c = df["sum"].values, df["count"].values
        idx = rng.integers(0, len(df), (B, len(df)))
        bs = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.5,
                color="#191919", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color, lw=0.8))


# ------------------------------------------------------------------ Fig 1: method schematic
def fig_method():
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")

    def box(x, y, w, h, txt, fc="#f4f4f4", ec="#9c9c9c", fs=7.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, linespacing=1.35)

    def arr(x0, y0, x1, y1, c="#666666"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=c, lw=1.0))

    Y, H = 27, 11
    B = [(0.5, 15, "Prompt\n(AIME /\nGPQA-D)"), (20, 17, "Decoder layer ℓ\nk, v = proj(h)\nk ← RoPE(k)"),
         (41.5, 18, "Quantize on write\nk̂ = Q(k),  v̂ = Q(v)\nFP8 · INT4/3/2-g32"),
         (64, 15, "Paged KV\ncache holds\nk̂, v̂ (all t)"), (83.5, 16, "softmax(qK̂ᵀ)V̂\n→ sample\nnext token")]
    for i, (x, w, t) in enumerate(B):
        box(x, Y, w, H, t, fc="#f0ecfc" if i == 2 else "#f4f4f4", ec=COL["int3"] if i == 2 else "#9c9c9c")
    for (x0, w0, _), (x1, _, _) in zip(B[:-1], B[1:]):
        arr(x0 + w0 + 0.6, Y + H / 2, x1 - 0.6, Y + H / 2)
    ax.annotate("", xy=(28.5, Y - 0.6), xytext=(91.5, Y - 0.6),
                arrowprops=dict(arrowstyle="-|>", color=COL["bf16"], lw=1.1, connectionstyle="arc3,rad=-0.18"))
    ax.text(60, 17.2, "autoregressive loop: up to 32,768 tokens; every step attends over all quantized past K/V",
            ha="center", fontsize=6.9, color="#666666")
    box(0.5, 1, 31, 10, "Generation (vLLM, 876 traces/config)\naccuracy · length · truncation", fc="#ffffff", fs=6.8)
    box(34.5, 1, 31, 10, "Trace analysis\nrepetition incidence\nloop period · failure taxonomy", fc="#ffffff", fs=6.8)
    box(68.5, 1, 31, 10, "Teacher-forced probe (HF)\nattention entropy\nKL(p_BF16 ‖ p_Q)", fc="#ffffff", fs=6.8)
    save(fig, "fig1_method")


# ------------------------------------------------------------------ Fig 2: accuracy vs reference length
def fig_acc_vs_len():
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 2.9), sharey=True, squeeze=False)
    for ax, mt in zip(axes[0], models):
        d = g[g.model_tag == mt]
        for m in MODES:
            dm = d[d["mode"] == m]
            if dm.empty:
                continue
            xs, ys, lo, hi = [], [], [], []
            for i, b in enumerate(BL):
                sub = dm[dm.ref_bucket == b]
                v = sub.correct
                if len(v) < 10:
                    continue
                l, h = boot(v, groups=sub.id)  # question-level clusters
                xs.append(i); ys.append(100 * v.mean()); lo.append(100 * l); hi.append(100 * h)
            ax.fill_between(xs, lo, hi, color=COL[m], alpha=0.13, lw=0)
            ax.plot(xs, ys, color=COL[m], marker=MRK[m], ms=4.5, lw=1.8, mec="white", mew=0.6, label=LAB[m])
        ax.set_xticks(range(len(BL))); ax.set_xticklabels(BL, fontsize=7.5)
        ax.set_xlim(-0.3, len(BL) - 0.1)
        ax.set_xlabel("Problem length class (BF16 median, tokens)")
        ax.set_title(f"{MODEL_LAB[mt]}: AIME24/25 + GPQA-Diamond")
        ax.grid(axis="y"); ax.set_ylim(-3, 100)
    axes[0][0].set_ylabel("Accuracy (%)")
    axes[0][0].legend(loc="lower left", handlelength=1.8)
    save(fig, "fig2_acc_vs_len")


# ------------------------------------------------------------------ Fig 3: loop-free survival
def fig_survival():
    """Fig 3: observed cumulative incidence of the first prospective repetition detection (window end),
    from results/incidence_curves.csv (incidence.py). No censoring model: every trace is complete."""
    p = "results/incidence_curves.csv"
    if not os.path.exists(p):
        return
    c = pd.read_csv(p)
    ticks = [0, 8192, 16384, 24576, 32768]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    for ax, mt in zip(axes[:2], ["qwen3-8b", "qwen3-14b"]):
        for m in MODES:
            d = c[(c.model == mt) & (c["mode"] == m) & (c.outcome == "detect")]
            if d.empty:
                continue
            y = 100 * d.cuminc.values
            ax.step(d.t, y, where="post", color=COL[m], lw=1.8)
            ax.plot(d.t[::32], y[::32], ls="none", marker=MRK[m], ms=4, color=COL[m], mec="white", mew=0.5)
            ax.plot([], [], color=COL[m], marker=MRK[m], ms=4, lw=1.8, label=f"{LAB[m]} ({y[-1]:.0f}%)")
        ax.set_title(f"{MODEL_LAB[mt]}: first repetition detection")
        ax.set_ylim(-3, 103); ax.legend(loc="center right", fontsize=7, handlelength=1.6)
    d = c[(c.model == "qwen3-8b") & (c["mode"] == "int3")]
    t = d[d.outcome == "detect"].t.values
    det = 100 * d[d.outcome == "detect"].cuminc.values
    cor = 100 * d[d.outcome == "t_correct"].cuminc.values
    oth = 100 * d[d.outcome == "t_other"].cuminc.values
    cap = 100 * d[d.outcome == "t_cap"].cuminc.values if (d.outcome == "t_cap").any() else 0 * det
    ax = axes[2]
    ax.stackplot(t, det, cor, oth, cap, np.clip(100 - det - cor - oth - cap, 0, None),
                 colors=[COL["int3"], "#2ca25f", "#9c9c9c", "#5b5b5b", "#eeeeee"],
                 labels=["repetition detected", "stopped, correct", "stopped, wrong / no answer",
                         "cap, no detection", "still generating, no detection yet"])
    ax.set_title("Qwen3-8B INT3: first outcome by length"); ax.set_ylim(0, 100)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=6.5, frameon=False,
                    columnspacing=0.8, handlelength=1.2)
    for h in leg.legend_handles:
        h.set_edgecolor("#9c9c9c"); h.set_linewidth(0.5)
    for ax in axes:
        ax.set_xticks(ticks); ax.set_xticklabels(["0", "8k", "16k", "24k", "32k"]); ax.set_xlim(0, 32768)
        ax.axvline(8192, color="#9c9c9c", ls=":", lw=0.8); ax.grid(axis="y"); ax.set_xlabel("Generated tokens")
    axes[0].set_ylabel("Cumulative share of traces (%)")
    fig.tight_layout()
    save(fig, "fig3_survival")


# ------------------------------------------------------------------ Fig 4: length distributions
def fig_lenhist():
    fig, axes = plt.subplots(len(models), 2, figsize=(7.2, 2.6 * len(models)), squeeze=False, sharey=True)
    xs = np.arange(0, 32769, 256)
    for r, mt in enumerate(models):
        for c, bench in enumerate(["AIME", "GPQA-D"]):
            ax = axes[r][c]
            for m in MODES:
                d = g[(g.model_tag == mt) & (g["mode"] == m) & (g.bench == bench)]
                if d.empty:
                    continue
                fin = d[d.finish_reason == "stop"].n_tokens.values
                cdf = [(fin <= x).sum() / len(d) * 100 for x in xs]
                ax.plot(xs, cdf, color=COL[m], lw=1.7, label=LAB[m])
                ax.plot(xs[::16], np.array(cdf)[::16], ls="none", marker=MRK[m], ms=3.6, color=COL[m], mec="white", mew=0.5)
            ax.set_title(f"{MODEL_LAB[mt]}, {bench}")
            ax.set_xticks([0, 8192, 16384, 24576, 32768]); ax.set_xticklabels(["0", "8k", "16k", "24k", "32k"])
            ax.set_xlabel("Generated tokens"); ax.grid(axis="y"); ax.set_xlim(0, 32768); ax.set_ylim(-2, 102)
        axes[r][0].set_ylabel("Traces finished (%)")
    h = [plt.Line2D([], [], color=COL[m], marker=MRK[m], ms=4, lw=1.7) for m in MODES if (g["mode"] == m).any()]
    axes[0][1].legend(h, [LAB[m] for m in MODES if (g["mode"] == m).any()], loc="lower right", handlelength=1.8)
    fig.tight_layout()
    save(fig, "fig4_lenhist")


# ------------------------------------------------------------------ Fig 5: taxonomy
TAXO = [("Correct", "#d9d9d9"), ("Wrong final answer", "#257de0"),
        ("Budget exhausted, non-repetitive", "#f2a600"), ("Loop, period ≤16 tok", "#6a4ce2"),
        ("Loop, period >16 tok", "#ee7fac"), ("Other", "#666666")]


def taxo_cat(r):
    if r["correct"]:
        return "Correct"
    if r["finish_reason"] == "length" or not r["think_closed"]:
        if r["period"] > 0:
            return "Loop, period ≤16 tok" if r["period"] <= 16 else "Loop, period >16 tok"
        if r["rep32"] > 0.5:
            return "Loop, period >16 tok"
        return "Budget exhausted, non-repetitive"
    return "Wrong final answer" if r["pred"] is not None else "Other"


def fig_taxonomy():
    d = g.copy()
    d["tax"] = d.apply(taxo_cat, axis=1)
    rows = [(mt, m) for mt in models for m in MODES if ((d.model_tag == mt) & (d["mode"] == m)).any()]
    fig, ax = plt.subplots(figsize=(7.0, 0.32 * len(rows) + 1.1))
    labels = [f"{MODEL_LAB[mt]} · {LAB[m]}" for mt, m in rows]
    left = np.zeros(len(rows))
    for name, col in TAXO:
        vals = np.array([100 * (d[(d.model_tag == mt) & (d["mode"] == m)].tax == name).mean() for mt, m in rows])
        ax.barh(range(len(rows)), vals, left=left, color=col, edgecolor="white", linewidth=1.0, height=0.72, label=name)
        for i, (v, l0) in enumerate(zip(vals, left)):
            if v >= 7:
                ax.text(l0 + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=6.8,
                        color="#191919" if name in ("Correct", "Budget exhausted, non-repetitive") else "white")
        left += vals
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels, fontsize=7.8); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("% of all traces (AIME + GPQA-D)")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=7.2, handlelength=1.2)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    d[["model_tag", "mode", "tax"]].value_counts(normalize=False).rename("n").reset_index().to_csv("results/taxonomy_fig.csv", index=False)
    save(fig, "fig5_taxonomy")


# ------------------------------------------------------------------ Fig 6: attention entropy / KL vs position
def fig_entropy():
    files = sorted(glob.glob("results/entropy_qwen3-*.jsonl"))
    if not files:
        print("no entropy results yet; skipping fig6")
        return
    recs = []  # model tag inferred from the file name
    for f in files:
        tag = os.path.basename(f).replace("entropy_", "").replace(".jsonl", "")
        for l in open(f):
            r = json.loads(l); r["model_tag"] = tag; recs.append(r)
    ms = [m for m in models if any(r["model_tag"] == m for r in recs)]
    fig, axes = plt.subplots(2, len(ms), figsize=(3.6 * len(ms), 5.0), squeeze=False, sharex=True, sharey="row")
    edges = np.arange(0, 32769, 2048)
    for c, mt in enumerate(ms):
        for m in MODES:
            rr = [r for r in recs if r["model_tag"] == mt and r["mode"] == m]
            if not rr:
                continue
            P, E, K = [], [], []
            for r in rr:
                pos = np.array(r["positions"]); ent = np.array(r["ent"]).mean(0); kl = np.array(r["kl"]).mean(0)
                P.append(pos); E.append(ent); K.append(kl)
            P, E, K = map(np.concatenate, (P, E, K))
            xs, ye, yk = [], [], []
            for a, b in zip(edges[:-1], edges[1:]):
                s = (P >= a) & (P < b)
                if s.sum() < 25:
                    continue
                xs.append((a + b) / 2); ye.append(E[s].mean()); yk.append(K[s].mean())
            axes[0][c].plot(xs, ye, color=COL[m], marker=MRK[m], ms=3.5, lw=1.6, label=LAB[m], mec="white", mew=0.5)
            if m != "bf16":
                axes[1][c].plot(xs, yk, color=COL[m], marker=MRK[m], ms=3.5, lw=1.6, label=LAB[m], mec="white", mew=0.5)
        axes[0][c].set_title(f"{MODEL_LAB[mt]}: attention entropy (layer & head mean)")
        axes[1][c].set_title(f"{MODEL_LAB[mt]}: attention distortion KL(p_BF16 ‖ p_Q)")
        axes[1][c].set_yscale("log")
        axes[1][c].set_xlabel("Query position in generated trace (tokens)")
        for ax in axes[:, c]:
            ax.grid(axis="y"); ax.set_xticks([0, 8192, 16384, 24576, 32768]); ax.set_xticklabels(["0", "8k", "16k", "24k", "32k"])
    axes[0][0].set_ylabel("Entropy (nats)"); axes[1][0].set_ylabel("KL (nats)")
    axes[0][0].legend(ncol=5, loc="upper left", bbox_to_anchor=(0, 1.3), handlelength=1.3)
    fig.tight_layout()
    save(fig, "fig6_entropy")


# ------------------------------------------------------------------ Fig 7: loop period histogram
def fig_period():
    """Period of the repeating unit for traces counted as loops in Table 1 (taxonomy definition):
    smallest p <= 1024 with the final 2,048 tokens >= 95% p-periodic (grading.tail_period); loops with
    no exact period (near-verbatim, n-gram criterion only) are shown as a separate bar."""
    bins = [1, 2, 5, 17, 65, 257, 1025]
    names = ["1", "2–4", "5–16", "17–64", "65–256", "257–1024", "no exact\nperiod"]
    rows = []
    for mt in models:
        for m in ["int3", "int2"]:
            d = g[(g.model_tag == mt) & (g["mode"] == m) & g.cat.str.startswith("loop")]
            if d.empty:
                continue
            per = d.period.values
            h = np.append(np.histogram(per[per > 0], bins=bins)[0], (per == 0).sum())
            rows.append((f"{MODEL_LAB[mt]} · {LAB[m]}", m, 100 * h / max(1, len(per)), len(per)))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    w = 0.8 / len(rows)
    for i, (lab, m, h, n) in enumerate(rows):
        hatch = None if "8B" in lab else "///"
        ax.bar(np.arange(len(names)) + (i - (len(rows) - 1) / 2) * w, h, width=w * 0.92, color=COL[m],
               edgecolor="white", hatch=hatch, label=f"{lab} (n={n})")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=7)
    ax.set_xlabel("Loop period (tokens)"); ax.set_ylabel("% of looping traces"); ax.grid(axis="y")
    ax.legend(fontsize=7)
    save(fig, "fig7_period")


# ------------------------------------------------------------------ Fig 8: qualitative excerpts
def fig_examples():
    ex = json.load(open("results/examples.json")) if os.path.exists("results/examples.json") else None
    if not ex:
        print("no examples.json; skipping fig8")
        return
    WRAP, LH = 112, 0.118  # chars per line, inches per line
    bodies = [textwrap.wrap(e["text"], WRAP)[:6] for e in ex]
    hs = [0.36 + LH * len(b) for b in bodies]
    fig = plt.figure(figsize=(7.0, sum(hs) + 0.08 * len(ex)))
    top = 1.0
    H = sum(hs) + 0.08 * len(ex)
    for e, body, h in zip(ex, bodies, hs):
        ax = fig.add_axes([0.0, top - h / H, 1.0, h / H]); top -= (h + 0.08) / H
        ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.add_patch(FancyBboxPatch((0.003, 0.02), 0.994, 0.96, boxstyle="round,pad=0.0,rounding_size=0.012",
                                    fc="#fafafa", ec=COL.get(e["mode"], "#9c9c9c"), lw=1.0))
        ax.text(0.012, 0.93, e["title"], fontsize=7.4, weight="bold", va="top", parse_math=False)
        ax.text(0.012, 0.93 - 0.26 / h, "\n".join(body), fontsize=6.2, family="DejaVu Sans Mono", va="top",
                color="#333333", parse_math=False, linespacing=1.25)
    save(fig, "fig8_examples")



# ------------------------------------------------------------------ Fig 9: per-layer distortion (matched traces)
def fig_layers():
    files = {m: f"results/matched_{m}.jsonl" for m in models if os.path.exists(f"results/matched_{m}.jsonl")}
    if not files:
        print("no matched results yet; skipping fig9")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
    LS = {"qwen3-8b": "-", "qwen3-14b": "--"}
    for mt, f in files.items():
        R = [json.loads(l) for l in open(f)]
        nL = len(R[0]["layers"])
        lp = f"results/logits_causal_{mt}.json" if os.path.exists(f"results/logits_causal_{mt}.json") else f"results/logits_{mt}.json"
        LG = json.load(open(lp)) if os.path.exists(lp) else None
        for m in ["int4", "int3"]:
            sty = dict(color=COL[m], ls=LS[mt], lw=1.6, marker=MRK[m], ms=3,
                       mfc=COL[m] if mt == "qwen3-8b" else "white", mec=COL[m], mew=0.8,
                       label=f"{MODEL_LAB[mt]} {LAB[m]}")
            kl = np.array([[R[i]["layers"][l][m]["kl"] for l in range(nL)] for i in range(len(R))]).mean(0)
            axes[0].plot(np.arange(nL), kl, **sty)
            if LG is not None:
                sd = np.array([[r["layers"][l]["logit_std"] for l in range(nL)] for r in LG]).mean(0)
                dl = np.array([[r["layers"][l][f"dlogit_{m}"] for l in range(nL)] for r in LG]).mean(0)
                axes[1].plot(np.arange(nL), sd / dl, **sty)
    axes[0].set_yscale("log"); axes[0].set_ylabel("KL(p_BF16 ‖ p_Q) (nats)")
    axes[0].set_title("(a) Attention distortion per layer")
    axes[1].set_yscale("log"); axes[1].set_ylabel("σ(logits) / σ(logit error)")
    axes[1].axhline(1, color="#9c9c9c", ls=":", lw=0.9)
    axes[1].set_title("(b) Logit signal-to-quantization-noise")
    for ax in axes:
        ax.set_xlabel("Layer index"); ax.grid(axis="y")
    axes[0].legend(fontsize=7, handlelength=2.6, loc="upper right")
    fig.tight_layout()
    save(fig, "fig9_layers")


for f in [fig_method, fig_acc_vs_len, fig_survival, fig_lenhist, fig_taxonomy, fig_entropy, fig_period, fig_examples, fig_layers]:
    try:
        f()
    except Exception as e:
        print("FAILED", f.__name__, repr(e))
