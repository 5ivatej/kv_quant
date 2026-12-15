"""Build data/problems.jsonl: AIME24 (30) + AIME25 (30) + GPQA-Diamond (198)."""
import json, random, re
from pathlib import Path
from datasets import load_dataset

MATH_TMPL = "{q}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
GPQA_TMPL = ("Answer the following multiple choice question. Think step by step, then put the "
             "final answer letter (A, B, C, or D) within \\boxed{{}}.\n\n{q}\n\n"
             "A) {A}\nB) {B}\nC) {C}\nD) {D}")

rows = []
for i, r in enumerate(load_dataset("HuggingFaceH4/aime_2024")["train"]):
    rows.append(dict(id=f"aime24_{i:02d}", task="aime24", type="math",
                     prompt=MATH_TMPL.format(q=r["problem"]), answer=str(r["answer"]).strip()))
for part in ["I", "II"]:
    for i, r in enumerate(load_dataset("opencompass/AIME2025", f"AIME2025-{part}")["test"]):
        rows.append(dict(id=f"aime25_{part}_{i:02d}", task="aime25", type="math",
                         prompt=MATH_TMPL.format(q=r["question"]), answer=str(r["answer"]).strip()))

rng = random.Random(0)
clean = lambda s: re.sub(r"\s+", " ", s).strip()
for i, r in enumerate(load_dataset("Idavidrein/gpqa", "gpqa_diamond")["train"]):
    opts = [clean(r["Correct Answer"])] + [clean(r[f"Incorrect Answer {k}"]) for k in (1, 2, 3)]
    perm = list(range(4)); rng.shuffle(perm)
    shuffled = [opts[p] for p in perm]
    gold = "ABCD"[perm.index(0)]
    rows.append(dict(id=f"gpqa_{i:03d}", task="gpqa", type="mc",
                     prompt=GPQA_TMPL.format(q=r["Question"].strip(), A=shuffled[0], B=shuffled[1],
                                             C=shuffled[2], D=shuffled[3]), answer=gold))

Path("data").mkdir(exist_ok=True)
with open("data/problems.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), "problems written")
