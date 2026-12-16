"""Reanalyze archived or new traces with explicit cap, parser, and repetition outcomes.

The manifest keeps the original grading outcome and the cap-is-incorrect outcome.
Loop timing is first prospective detection, with a separate historical suffix detector.
"""

import argparse
from collections import Counter, defaultdict, deque
import csv
from importlib.util import find_spec
import os
from pathlib import Path
import random
from statistics import mean, median

from grading import grade
from trace_io import read_jsonl

WINDOW, STRIDE, NGRAM = 2048, 256, 32


def repetition_windows(ids, window=WINDOW, stride=STRIDE, ngram=NGRAM, threshold=0.5):
    """Return first detection at window end and legacy persistent onset at window start."""
    if len(ids) < window:
        return None, None
    # A window has repeats = total grams minus the number of distinct grams.
    gram_count = window - ngram + 1
    active = deque()
    counts = Counter()
    first = persistent_start = None
    last_end = window + (len(ids) - window) // stride * stride
    for start in range(last_end - ngram + 1):
        gram = tuple(ids[start:start + ngram])
        counts[gram] += 1
        active.append(gram)
        if len(active) > gram_count:
            expired = active.popleft()
            counts[expired] -= 1
            if counts[expired] == 0:
                del counts[expired]
        end = start + ngram
        if end >= window and (end - window) % stride == 0:
            if (gram_count - len(counts)) >= threshold * gram_count:
                if first is None:
                    first = end
                if persistent_start is None:
                    persistent_start = end - window
            else:
                persistent_start = None
    return first, persistent_start


def period(ids, window, max_p, agreement):
    # NumPy accelerates this optional check; exact integer comparisons are the fallback.
    if len(ids) < window:
        return 0
    if find_spec("numpy") is not None:
        import numpy as np
        tail = np.asarray(ids[-window:])
        for lag in range(1, max_p + 1):
            if np.count_nonzero(tail[lag:] == tail[:-lag]) * 100 >= agreement * (window - lag):
                return lag
        return 0
    tail = ids[-window:]
    for lag in range(1, max_p + 1):
        allowed = (100 - agreement) * (window - lag) // 100
        differences = 0
        for a, b in zip(tail[lag:], tail[:-lag]):
            differences += a != b
            if differences > allowed:
                break
        else:
            return lag
    return 0


def repeat_fraction(ids, window):
    tail = ids[-window:]
    if len(tail) < 2 * NGRAM:
        return 0.0
    size = len(tail) - NGRAM + 1
    unique = {tuple(tail[i:i + NGRAM]) for i in range(size)}
    return 1.0 - len(unique) / size


def process(path, default_cap):
    model_mode = None
    seen = set()
    for row in read_jsonl(path):
        ids = row["token_ids"]
        length = row["n_tokens"]
        reason = row["finish_reason"]
        cap = row.get("max_tokens", default_cap)
        prefix_len = row.get("prefix_tokens", 0)
        if model_mode is None:
            model_mode = row["model"], row["mode"], prefix_len, cap
        if model_mode != (row["model"], row["mode"], prefix_len, cap):
            raise ValueError(f"{path}: mixed model, mode, landmark or generation budget")
        key = row["id"], row["sample"]
        if key in seen:
            raise ValueError(f"{path}: duplicate request {key}")
        seen.add(key)
        if length != len(ids) or length > cap or reason not in {"length", "stop"}:
            raise ValueError(f"{path}: unexpected length or finish reason for {key}")
        prediction, parsed_correct = grade(row)
        closed = "</think>" in row["text"]
        capped = reason == "length"
        correct = reason == "stop" and parsed_correct
        first, persistent_start = repetition_windows(ids)
        tail_period = period(ids, WINDOW, 1024, 95) if capped or not closed else 0
        period_figure = period(ids, 4096, 2048, 90) if capped else 0
        legacy_repetition = (tail_period > 0 or repeat_fraction(ids, 4096) > 0.5) if capped or not closed else False
        tail_loop = capped and (tail_period > 0 or repeat_fraction(ids, WINDOW) > 0.5)
        if tail_loop:
            outcome = "tail_loop_at_cap"
        elif capped:
            outcome = "cap_without_tail_loop"
        elif correct:
            outcome = "correct_finish"
        elif prediction is None:
            outcome = "unparsed_finish"
        else:
            outcome = "wrong_finish"
        yield dict(
            model=row["model"], mode=row["mode"], id=row["id"], task=row["task"], sample=row["sample"],
            landmark=prefix_len, n_tokens=length, cap=cap, finish_reason=reason, think_closed=closed,
            prompt_len=row.get("prompt_len"), effective_cap=row.get("effective_max_tokens"),
            early_length_stop=capped and length < cap,
            predicted=prediction, parsed_correct=parsed_correct, correct=correct, outcome=outcome,
            tail_loop=tail_loop, tail_period=tail_period, historical_period_figure=period_figure,
            historical_loop=not parsed_correct and (capped or not closed) and legacy_repetition,
            historical_onset=persistent_start, first_detection=first,
        )


def summarize(rows, by_benchmark):
    groups = defaultdict(list)
    for row in rows:
        bench = "GPQA" if row["task"] == "gpqa" else "AIME"
        key = row["model"], row["mode"], row["landmark"], row["cap"]
        groups[(*key, "all")].append(row)
        if by_benchmark:
            groups[(*key, bench)].append(row)
    for (model, mode, landmark, cap, bench), traces in sorted(groups.items()):
        n = len(traces)
        categories = Counter(t["outcome"] for t in traces)
        finishes = sum(t["finish_reason"] == "stop" for t in traces)
        capped = n - finishes
        assert capped == categories["tail_loop_at_cap"] + categories["cap_without_tail_loop"]
        yield dict(
            model=model, mode=mode, landmark=landmark, cap=cap, bench=bench, n=n, finishes=finishes, capped=capped,
            early_length_stops=sum(t["early_length_stop"] for t in traces),
            parsed_correct=sum(t["parsed_correct"] for t in traces),
            correct_finishes=categories["correct_finish"],
            credited_at_cap=sum(t["parsed_correct"] and t["finish_reason"] == "length" for t in traces),
            wrong_finishes=categories["wrong_finish"], unparsed_finishes=categories["unparsed_finish"],
            open_think_stops=sum(not t["think_closed"] and t["finish_reason"] == "stop" for t in traces),
            capped_tail_loops=categories["tail_loop_at_cap"], caps_without_tail_loop=categories["cap_without_tail_loop"],
            historical_loops=sum(t["historical_loop"] for t in traces),
            historical_loops_after_stop=sum(t["historical_loop"] and t["finish_reason"] == "stop" for t in traces),
            historical_onsets=sum(t["historical_onset"] is not None for t in traces),
            historical_period_sample=sum(t["historical_period_figure"] > 0 for t in traces),
            tail_loop_period_missing=sum(t["tail_loop"] and not t["tail_period"] for t in traces),
            detected=sum(t["first_detection"] is not None for t in traces),
            median_detect_token=median(detections) if (detections := [
                t["first_detection"] for t in traces if t["first_detection"] is not None
            ]) else None,
        )


def first_event(row):
    detection = row["first_detection"]
    if detection is not None:
        return detection, "loop"
    if row["finish_reason"] == "length":
        return row["n_tokens"], "capped_without_detection"
    if row["correct"]:
        return row["n_tokens"], "correct_finish"
    return row["n_tokens"], "other_finish"


def incidence(rows):
    """Estimate observed incidence under the run's stopping policy.

    EOS and length stops are observed competing exits. There are no unknown
    outcomes after loss to follow-up in these completed trace files.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["mode"], row["landmark"], row["cap"])].append(first_event(row))
    for (model, mode, landmark, cap), events in sorted(groups.items()):
        for t in sorted(set(range(0, cap, 512)) | {cap}):
            counts = Counter(event for time, event in events if time <= t)
            yield dict(
                model=model, mode=mode, landmark=landmark, continuation_token=t, n=len(events),
                at_risk=sum(time >= t for time, _ in events),
                loop_incidence=counts["loop"] / len(events),
                correct_finish_incidence=counts["correct_finish"] / len(events),
                other_finish_incidence=counts["other_finish"] / len(events),
                capped_without_detection=counts["capped_without_detection"],
            )


def paired_deltas(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = row["model"], row["landmark"], row["cap"]
        groups[key][row["mode"]][row["id"], row["sample"]] = row
    for (model, landmark, cap), arms in sorted(groups.items()):
        for ref in ("bf16", "int3"):
            if ref not in arms:
                continue
            baseline = arms[ref]
            for mode, arm in sorted(arms.items()):
                if mode == ref:
                    continue
                keys = arm.keys() & baseline.keys()
                if not keys:
                    continue
                for metric in ("correct", "tail_loop", "first_detection"):
                    problems = defaultdict(list)
                    for key in sorted(keys):
                        baseline_outcome = baseline[key][metric]
                        treatment_outcome = arm[key][metric]
                        if metric == "first_detection":
                            baseline_outcome = baseline_outcome is not None
                            treatment_outcome = treatment_outcome is not None
                        task = arm[key]["task"]
                        bench = "GPQA" if task == "gpqa" else "AIME"
                        problems[(bench, key[0])].append(int(treatment_outcome) - int(baseline_outcome))
                    strata = defaultdict(list)
                    for (bench, _), changes in problems.items():
                        strata[bench].append(mean(changes))
                    rng = random.Random(0)
                    boot = sorted(sum(sum(rng.choices(ds, k=len(ds))) for ds in strata.values()) / len(problems)
                                  for _ in range(2000))
                    yield dict(
                        model=model, landmark=landmark, cap=cap, mode=mode, baseline=ref, outcome=metric,
                        n_paired=len(keys), n_in_arm=len(arm), n_in_baseline=len(baseline), n_problems=len(problems),
                        question_macro_pp=100 * mean(mean(v) for v in problems.values()),
                        trace_micro_pp=100 * mean(d for v in problems.values() for d in v),
                        macro_lo_pp=100 * boot[50], macro_hi_pp=100 * boot[1949],
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cap", type=int, default=32768, help="Cap for archived traces lacking a per-row budget")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def write(name, data):
        rows = iter(data)
        first = next(rows, None)
        if first is None:
            return
        dest = args.out / name
        temp = dest.with_suffix(".tmp")
        with temp.open("w", newline="", encoding="utf-8") as sink:
            writer = csv.DictWriter(sink, fieldnames=first.keys())
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
        os.replace(temp, dest)

    if find_spec("math_verify") is None:
        print("math_verify unavailable: exact AIME grading only; install math-verify for symbolic fallback.")
    all_traces = []
    for path in args.traces:
        traces = list(process(path, args.cap))
        all_traces.extend(traces)
        print(f"{path}: {len(traces)} audited", flush=True)
    if not all_traces:
        parser.error("No traces to analyze")
    identities = {(r["model"], r["mode"], r["landmark"], r["cap"], r["id"], r["sample"]) for r in all_traces}
    if len(identities) != len(all_traces):
        parser.error("Duplicate traces across input files")
    write("manifest.csv", all_traces)
    write("counts.csv", summarize(all_traces, by_benchmark=True))
    write("incidence.csv", incidence(all_traces))
    write("paired_deltas.csv", paired_deltas(all_traces))


if __name__ == "__main__":
    main()
