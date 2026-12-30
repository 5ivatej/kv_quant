"""Crossed design: prospective repetition incidence with competing stops, per arm and branch point.

Uses the same prospective detector as incidence.py (first 2,048-token window, stride 256, >=50% repeated 32-grams,
timed at the window end) on each continuation. First outcome per continuation: detected, correct stop, other stop,
or cap without detection. Also checks that the first continuation token is identical across the four arms
(it is sampled from the exact BF16 prefix before the history is transcoded).
Writes results/review_crossed_incidence.csv and results/review_crossed_incidence_summary.csv.
"""
import numpy as np
import pandas as pd
from multiprocessing import Pool
from trace_io import read_jsonl
from grading import load
from trace_audit import repetition_windows
import argparse, crossed_io

ARMS = crossed_io.ARMS


def first_detection(ids):
    return repetition_windows(ids, window=2048, stride=256, threshold=0.5)[0]


def main():
    ap = argparse.ArgumentParser(); crossed_io.add_args(ap); a = ap.parse_args()
    R, _ = crossed_io.resolve(a.crossed_dir, a.crossed_prefix, a.require_guard)
    rows, first_tok = [], {}
    with Pool(16) as pool:
        for L in (4096, 12288):
            for m in ARMS:
                recs = list(read_jsonl(f"{R}/{L}/{m}.jsonl.gz"))
                g = pd.DataFrame(load(f"{R}/{L}/{m}.jsonl.gz")).set_index(["id", "sample"])
                det = pool.map(first_detection, [r["token_ids"] for r in recs], chunksize=4)
                for r, fd in zip(recs, det):
                    k = (r["id"], r["sample"])
                    first_tok.setdefault((L, *k), {})[m] = r["token_ids"][0]
                    if fd is not None:
                        out, t = "detected", fd
                    elif r["finish_reason"] == "stop":
                        out, t = ("correct stop" if bool(g.loc[k, "correct"]) else "other stop"), r["n_tokens"]
                    else:
                        out, t = "cap, no detection", r["n_tokens"]
                    rows.append(dict(L=L, mode=m, id=r["id"], sample=r["sample"], outcome=out, t=t))
    d = pd.DataFrame(rows)
    d.to_csv("results/review_crossed_incidence.csv", index=False)
    summ = []
    for (L, m), x in d.groupby(["L", "mode"]):
        r = dict(L=L, mode=m, n=len(x))
        for o in ("detected", "correct stop", "other stop", "cap, no detection"):
            r[o] = 100 * (x.outcome == o).mean()
        for c in (4096, 8192):
            r[f"detected_by_{c}"] = 100 * ((x.outcome == "detected") & (x.t <= c)).mean()
        r["median_detection"] = x[x.outcome == "detected"].t.median()
        summ.append(r)
    s = pd.DataFrame(summ)
    s.to_csv("results/review_crossed_incidence_summary.csv", index=False)
    print(s.round(1).to_string(index=False))
    same = {L: float(np.mean([len(v) == len(ARMS) and len(set(v.values())) == 1 for (l, *_), v in first_tok.items() if l == L]))
            for L in (4096, 12288)}
    print("share of requests whose first continuation token is identical across the four arms:", same)
    assert all(v == 1.0 for v in same.values())


if __name__ == "__main__":
    main()
