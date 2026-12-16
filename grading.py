"""Grading, loop detection and failure taxonomy helpers (shared by analyze.py and ablation.py)."""
import json, re, collections, math

# ---------------------------------------------------------------- grading
def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        i = s.rfind("\\fbox")
        if i < 0:
            return None
    j = s.find("{", i)
    if j < 0:
        return None
    d = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            d += 1
        elif s[k] == "}":
            d -= 1
            if d == 0:
                return s[j + 1:k]
    return None


def answer_region(text):
    # Grade only the final answer after </think>; a truncated trace has none.
    if "</think>" not in text:
        return None
    return text.split("</think>")[-1]


def norm_int(s):
    s = s.replace("\\!", "").replace(",", "").replace("$", "").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"\\(d|t)?frac", "frac", s).strip()
    m = re.fullmatch(r"\s*0*(\d+)\s*", s)
    return str(int(m.group(1))) if m else s.strip()


def grade(rec):
    reg = answer_region(rec["text"])
    if reg is None:
        return None, False
    b = last_boxed(reg)
    if rec["type"] == "mc":
        if b is not None:
            m = re.search(r"[ABCD]", re.sub(r"\\text\{([^}]*)\}", r"\1", b))
            pred = m.group(0) if m else None
        else:
            m = re.findall(r"(?:answer|Answer)[^A-Za-z]{0,20}\(?([ABCD])\b", reg)
            pred = m[-1] if m else None
        return pred, pred == rec["answer"]
    if b is None:
        return None, False
    pred = norm_int(b)
    if pred == norm_int(rec["answer"]):
        return pred, True
    try:
        from math_verify import parse, verify
        return pred, bool(verify(parse("$" + rec["answer"] + "$"), parse("$" + b + "$")))
    except Exception:
        return pred, False


# ---------------------------------------------------------------- loop / degeneration detectors
def ngram_repeat_frac(ids, n=32, tail=4096):
    """Fraction of n-grams in the last `tail` tokens that already occurred earlier in that window."""
    x = ids[-tail:]
    if len(x) < 2 * n:
        return 0.0
    seen, rep = set(), 0
    tot = len(x) - n + 1
    for i in range(tot):
        h = hash(tuple(x[i:i + n]))
        if h in seen:
            rep += 1
        seen.add(h)
    return rep / tot


def tail_period(ids, tail=2048, max_p=1024):
    """Smallest period p such that the last `tail` tokens are (>=95%) p-periodic; 0 if none."""
    import numpy as np
    x = np.asarray(ids[-tail:])
    if len(x) < tail:
        return 0
    for p in range(1, max_p + 1):
        if (x[p:] == x[:-p]).mean() >= 0.95:
            return p
    return 0


DOUBT = re.compile(r"\b(wait|but wait|hmm|let me (?:double[- ]?)?check|let me verify|"
                   r"let me re-?examine|let me recheck|i think i made a mistake|actually|alternatively)\b", re.I)


def doubt_rate(text):
    return 1000.0 * len(DOUBT.findall(text)) / max(1, len(text.split()))


def nonascii_frac(text):
    return sum(ord(c) > 127 and not ("\u4e00" > c) for c in text) / max(1, len(text))


def lang_switch(text):
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    return cjk / max(1, len(text)) > 0.01


# ---------------------------------------------------------------- taxonomy
def classify(r):
    """Mutually exclusive outcome categories, one loop definition everywhere (= trace_audit.py):
    a loop is a trace that hits the generation cap AND whose final 2,048 tokens are >=95% periodic
    (period <= 1024) or have >50% repeated 32-grams. Cap-ending categories take priority over answer
    status, so the 3 cap hits whose boxed answer is credited for accuracy are counted here as loops/caps;
    answer correctness stays a separate field (r["correct"])."""
    if r["finish_reason"] == "length":
        if r["period"] > 0:
            return "loop: verbatim cycle (truncated)"
        if r["rep32"] > 0.5:
            return "loop: near-verbatim repetition (truncated)"
        if r["lang_switch"]:
            return "degenerate: language/charset drift"
        return "budget exhausted: non-repetitive (self-doubt / over-exploration)"
    if r["correct"]:
        return "correct"
    if r["pred"] is None:
        return "terminated: no final answer"
    return "terminated: wrong answer"


LOOP_WINDOW = 2048  # final-window length for the cap-ending loop rule (period and 32-gram tests)


def load(path):
    from trace_io import read_jsonl  # reads .jsonl or the committed .jsonl.gz
    recs = list(read_jsonl(path))
    for r in recs:
        r["pred"], r["correct"] = grade(r)
        ids = r["token_ids"]
        r["rep32"] = ngram_repeat_frac(ids, tail=LOOP_WINDOW)
        r["period"] = tail_period(ids, tail=LOOP_WINDOW)
        r["doubt"] = doubt_rate(r["text"].split("</think>")[0])
        r["lang_switch"] = lang_switch(r["text"])
        r["think_closed"] = "</think>" in r["text"]
        r["think_len"] = len(ids)  # proxy: total generated tokens
        r["cat"] = classify(r)
        del r["token_ids"], r["text"]
    return recs
