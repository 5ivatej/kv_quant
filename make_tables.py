"""Generate LaTeX tables (paper/tables/*.tex) directly from result CSVs, so no number is hand-typed."""
import os
import numpy as np
import pandas as pd

os.makedirs("paper/tables", exist_ok=True)
MODES = ["bf16", "fp8", "int4", "int3", "int2"]
LAB = {"bf16": "BF16", "fp8": "FP8 (E4M3)", "int4": "INT4-g32", "int3": "INT3-g32", "int2": "INT2-g32"}
BITS = {"bf16": "16", "fp8": "8", "int4": "5", "int3": "4", "int2": "3"}  # b + (16+16)/32: FP16 scale and zero per group of 32
MODEL_LAB = {"qwen3-8b": "Qwen3-8B", "qwen3-14b": "Qwen3-14B"}

g = pd.read_parquet("results/graded.parquet")
models = [m for m in ["qwen3-8b", "qwen3-14b"] if m in set(g.model_tag)]
dl = pd.read_csv("results/paired_deltas.csv")
lo = pd.read_csv("results/loop_onset_summary.csv")


def fmt_delta(model, bench, mode):
    r = dl[(dl.model == model) & (dl.bench == bench) & (dl["mode"] == mode)]
    if r.empty:
        return "--"
    r = r.iloc[0]
    star = "$^{\\ast}$" if r.hi < 0 or r.lo > 0 else ""
    return f"{r.delta:+.1f}{star}"


# ---------------- Table 1: main results
L = [r"\begin{tabular}{llr rr rr rrr}", r"\toprule",
     r" & & & \multicolumn{2}{c}{AIME'24+'25} & \multicolumn{2}{c}{GPQA-Diamond} & \multicolumn{3}{c}{All traces} \\",
     r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}",
     r"Model & KV cache & bits & Acc. & $\Delta$ & Acc. & $\Delta$ & Med. len & Trunc. & Loop \\",
     r"\midrule"]
for mt in models:
    for i, m in enumerate(MODES):
        d = g[(g.model_tag == mt) & (g["mode"] == m)]
        if d.empty:
            continue
        a = d[d.bench == "AIME"]; q = d[d.bench == "GPQA-D"]
        L.append(f"{MODEL_LAB[mt] if i == 0 else ''} & {LAB[m]} & {BITS[m]} & "
                 f"{100*a.correct.mean():.1f} & {fmt_delta(mt,'AIME',m) if m!='bf16' else '--'} & "
                 f"{100*q.correct.mean():.1f} & {fmt_delta(mt,'GPQA-D',m) if m!='bf16' else '--'} & "
                 f"{d.n_tokens.median()/1000:.1f}k & {100*(d.finish_reason=='length').mean():.1f} & {100*d.loop.mean():.1f} \\\\")
    L.append(r"\midrule" if mt != models[-1] else r"\bottomrule")
L.append(r"\end{tabular}")
open("paper/tables/main.tex", "w").write("\n".join(L) + "\n")

# ---------------- Table 2: accuracy by reference length bucket
BL = ["<4k", "4–8k", "8–12k", "12–16k", "16–24k", "24–32k"]
BLT = ["$<$4k", "4--8k", "8--12k", "12--16k", "16--24k", "24--32k"]
L = [r"\begin{tabular}{ll" + "r" * len(BL) + "}", r"\toprule",
     "Model & KV & " + " & ".join(BLT) + r" \\"]
for mt in models:
    gb = g[(g.model_tag == mt) & (g["mode"] == "bf16")]
    n = gb.groupby("ref_bucket", observed=False).size()
    nq = gb.groupby("ref_bucket", observed=False).id.nunique()
    ngp = gb[gb.task == "gpqa"].groupby("ref_bucket", observed=False).size()
    L.append(r"\midrule")
    L.append(f"\\multicolumn{{2}}{{l}}{{\\textit{{{MODEL_LAB[mt]}: traces / questions}}}} & " + " & ".join(f"\\textit{{{n.get(b,0)}/{nq.get(b,0)}}}" for b in BL) + r" \\")
    L.append(f"\\multicolumn{{2}}{{l}}{{\\textit{{\\quad of which GPQA traces}}}} & " + " & ".join(f"\\textit{{{ngp.get(b,0)}}}" for b in BL) + r" \\")
    for m in MODES:
        d = g[(g.model_tag == mt) & (g["mode"] == m)]
        if d.empty:
            continue
        acc = d.groupby("ref_bucket", observed=False).correct.mean()
        cnt = d.groupby("ref_bucket", observed=False).size()
        cells = [f"{100*acc[b]:.1f}" if cnt.get(b, 0) >= 10 else "--" for b in BL]
        L.append(f" & {LAB[m].split(' ')[0]} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open("paper/tables/buckets.tex", "w").write("\n".join(L) + "\n")

# ---------------- Table 3: loop onset / survival
L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
     r"Model & KV & Onset (\%) & Onset p10 & Onset median & $S(8\text{k})$ & $S(16\text{k})$ \\", r"\midrule"]
for mt in models:
    for m in MODES:
        r = lo[(lo.model == mt) & (lo["mode"] == m)]
        if r.empty:
            continue
        r = r.iloc[0]
        n_ev = round(r.loop_frac * 876 / 100)  # 876 traces per configuration
        f = lambda v: "--" if (pd.isna(v) or n_ev < 10) else f"{v/1000:.1f}k"
        L.append(f"{MODEL_LAB[mt]} & {LAB[m].split(' ')[0]} & {r.loop_frac:.1f} & {f(r.onset_p10)} & {f(r.onset_median)} & "
                 f"{r.surv_at_8k:.1f} & {r.surv_at_16k:.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
if not os.path.exists("results/incidence_table.csv"):  # superseded by incidence.py (observed incidence)
    open("paper/tables/loops.tex", "w").write("\n".join(L) + "\n")

# ---------------- Table 4: GLM interaction (if available)
fp = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
if os.path.exists("results/glm_interaction.csv"):
    gl = pd.read_csv("results/glm_interaction.csv")
    if "model" not in gl:
        gl["model"] = "qwen3-8b"
    L = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Model & KV & $\beta_{Q}$ & $p$ & $\beta_{Q\times\log_2 L}$ & $p$ \\", r"\midrule"]
    gl["_o"] = gl.model.map({m: i for i, m in enumerate(MODEL_LAB)}) * 10 + gl["mode"].map({m: i for i, m in enumerate(MODES)})
    for _, r in gl.sort_values("_o").iterrows():
        L.append(f"{MODEL_LAB.get(r.model, r.model)} & {LAB[r['mode']].split(' ')[0]} & {r.q:+.3f} & {fp(r.q_p)} & {r.qxlen:+.3f} & {fp(r.qxlen_p)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open("paper/tables/glm.tex", "w").write("\n".join(L) + "\n")

# ---------------- Table 5: premature termination
if os.path.exists("results/premature.csv"):
    pr = pd.read_csv("results/premature.csv")
    if "model" not in pr:
        pr["model"] = "qwen3-8b"
    L = [r"\begin{tabular}{lllrrr}", r"\toprule",
         r"Model & KV & Bench & Early stop (\%) & Acc.\ early ($n$) & Acc.\ other finished \\", r"\midrule"]
    pr["_o"] = pr.model.map({m: i for i, m in enumerate(MODEL_LAB)}) * 10 + pr["mode"].map({m: i for i, m in enumerate(MODES)})
    pr = pr.sort_values(["_o", "bench"])
    for _, r in pr.iterrows():
        if r["mode"] == "int2":
            continue
        f = lambda v: "--" if pd.isna(v) else f"{v:.1f}"
        L.append(f"{MODEL_LAB.get(r.model, r.model)} & {LAB[r['mode']].split(' ')[0]} & {r.bench} & {r.pct_short:.1f} & {f(r.acc_short)} ({round(r.pct_short * (480 if r.bench == 'AIME' else 396) / 100)}) & {f(r.acc_rest)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open("paper/tables/premature.tex", "w").write("\n".join(L) + "\n")
print("tables written:", os.listdir("paper/tables"))
