"""Observed (prospective) repetition incidence for the archived main sweep, replacing the KM headline.

For each trace: the first 2,048-token window (stride 256) in which >=50% of 32-grams repeat, timestamped at
the window END (when a streaming detector would actually fire). Traces end by a correct stop, another stop
(wrong / no answer) or the cap; all traces are complete, so cumulative incidence is observed directly (no
censoring model). Uncertainty: cluster bootstrap over problems. Also a detector-sensitivity sweep.

Writes results/incidence_curves.csv, results/incidence_table.csv, results/incidence_sensitivity.csv,
paper/tables/loops.tex.
"""
import json, os
from multiprocessing import Pool
import numpy as np
import pandas as pd
from trace_audit import repetition_windows
from trace_io import read_jsonl

MODES = {"qwen3-8b": ["bf16", "fp8", "int4", "int3", "int2"], "qwen3-14b": ["bf16", "fp8", "int4", "int3"]}
LAB = {"bf16": "BF16", "fp8": "FP8", "int4": "INT4-g32", "int3": "INT3-g32", "int2": "INT2-g32"}
MLAB = {"qwen3-8b": "Qwen3-8B", "qwen3-14b": "Qwen3-14B"}
GRID = np.arange(0, 32769, 256)
B = 2000


def detect(args):
    ids, window, stride, thr = args
    first, _ = repetition_windows(ids, window=window, stride=stride, threshold=thr)
    return first


def load(mt, m):
    g = pd.read_parquet("results/graded.parquet")
    g = g[(g.model_tag == mt) & (g["mode"] == m)][["id", "sample", "task", "correct", "finish_reason", "n_tokens"]]
    ids = {}
    for r in read_jsonl(f"runs/{mt}/{m}.jsonl"):  # .jsonl or the committed .jsonl.gz
        ids[(r["id"], r["sample"])] = r["token_ids"]
    g = g.copy(); g["ids"] = [ids[(a, b)] for a, b in zip(g.id, g["sample"])]
    return g


def events(d, window=2048, stride=256, thr=0.5, pool=None):
    first = pool.map(detect, [(x, window, stride, thr) for x in d.ids], chunksize=8)
    d = d.copy(); d["detect"] = [np.nan if f is None else f for f in first]
    stop = d.finish_reason == "stop"
    d["t_correct"] = np.where(stop & d.correct & d.detect.isna(), d.n_tokens, np.nan)
    d["t_other"] = np.where(stop & ~d.correct & d.detect.isna(), d.n_tokens, np.nan)
    d["t_cap"] = np.where(~stop & d.detect.isna(), d.n_tokens, np.nan)  # hit the cap, never detected
    return d


def cuminc(d, col, grid=GRID):
    t = d[col].values
    return np.array([(t <= x).sum() for x in grid]) / len(d)


def boot_at(d, col, x, rng):
    """Cluster bootstrap over problems of P(event time <= x)."""
    per = d.assign(e=(d[col] <= x).astype(float)).groupby("id").e.agg(["sum", "count"])
    s, c = per["sum"].values, per["count"].values
    idx = rng.integers(0, len(per), (B, len(per)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return 100 * s.sum() / c.sum(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def main():
    rng = np.random.default_rng(0)
    curves, table, sens = [], [], []
    with Pool(min(64, os.cpu_count())) as pool:
        for mt, modes in MODES.items():
            for m in modes:
                d = events(load(mt, m), pool=pool)
                for col in ["detect", "t_correct", "t_other", "t_cap"]:
                    curves.append(pd.DataFrame(dict(model=mt, mode=m, outcome=col, t=GRID, cuminc=cuminc(d, col))))
                row = dict(model=mt, mode=m, n=len(d), n_detected=int(d.detect.notna().sum()))
                for x in (8192, 16384, 32768):
                    row[f"inc{x // 1024}k"], row[f"lo{x // 1024}k"], row[f"hi{x // 1024}k"] = boot_at(d, "detect", x, rng)
                det = d.detect.dropna()
                row["p10"] = float(np.percentile(det, 10)) if len(det) >= 10 else np.nan
                row["median"] = float(np.median(det)) if len(det) >= 10 else np.nan
                det_ = d.detect.notna(); stop_ = d.finish_reason == "stop"
                row["detected_then_correct_stop"] = int((det_ & d.correct & stop_).sum())
                row["detected_then_cap_credited"] = int((det_ & d.correct & ~stop_).sum())
                row["cap_without_detection"] = int(d.t_cap.notna().sum())
                for bench, sub in [("AIME", d[d.task != "gpqa"]), ("GPQA", d[d.task == "gpqa"])]:
                    row[f"inc32k_{bench}"] = 100 * (sub.detect <= 32768).mean()
                    dd = sub.detect.dropna()
                    row[f"median_{bench}"] = float(np.median(dd)) if len(dd) >= 10 else np.nan
                table.append(row)
                print(row, flush=True)
                if mt == "qwen3-8b" and m == "int3":
                    base = d
                    settings = [(2048, 256, 0.5), (1024, 256, 0.5), (4096, 256, 0.5), (2048, 128, 0.5),
                                (2048, 512, 0.5), (2048, 256, 0.3), (2048, 256, 0.7)]
                    for w, s_, th in settings:
                        e = events(base, w, s_, th, pool)
                        for bench, sub in [("all", e), ("AIME", e[e.task != "gpqa"]), ("GPQA", e[e.task == "gpqa"])]:
                            r = dict(window=w, stride=s_, threshold=th, bench=bench, n=len(sub))
                            for x in (6144, 8192, 16384, 32768):
                                r[f"inc{x // 1024}k"] = 100 * (sub.detect <= x).mean()
                            dd = sub.detect.dropna()
                            r["p10"] = float(np.percentile(dd, 10)) if len(dd) else np.nan
                            r["median"] = float(np.median(dd)) if len(dd) else np.nan
                            sens.append(r)
                        print("sens", w, s_, th, flush=True)
    pd.concat(curves).to_csv("results/incidence_curves.csv", index=False)
    t = pd.DataFrame(table); t.to_csv("results/incidence_table.csv", index=False)
    pd.DataFrame(sens).to_csv("results/incidence_sensitivity.csv", index=False)

    f = lambda v: "--" if pd.isna(v) else f"{v / 1000:.1f}k"
    L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Model & KV & by 8k & by 16k & by 32k & p10 & median \\", r"\midrule"]
    for _, r in t.iterrows():
        cell = lambda k: f"{r[f'inc{k}']:.1f} [{r[f'lo{k}']:.1f}, {r[f'hi{k}']:.1f}]"
        L.append(f"{MLAB[r.model]} & {LAB[r['mode']]} & {cell('8k')} & {cell('16k')} & {cell('32k')} & "
                 f"{f(r.p10)} & {f(r['median'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open("paper/tables/loops.tex", "w").write("\n".join(L) + "\n")
    print("wrote paper/tables/loops.tex")


if __name__ == "__main__":
    main()
