#!/usr/bin/env bash
# Regenerate every table, figure and number in paper/ from the committed traces (runs/**/*.jsonl.gz).
# CPU only; no GPU or model weights needed except for the optional probes (see README).
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
py="${PYTHON:-python3}"
"$py" analyze.py --runs runs/qwen3-8b runs/qwen3-14b      # grading + unified cap-ending loop rule -> results/graded.parquet
"$py" stats.py --runs runs/qwen3-8b runs/qwen3-14b        # paired bootstrap deltas, GLM
"$py" incidence.py                                         # Fig 3 / Table 4: prospective repetition incidence + sensitivity
"$py" followup_table.py                                    # layer-0 K/V factorial + interaction contrasts
"$py" review_table.py                                      # cache-format controls, crossed design, outlier probe (+ Fig 10)
"$py" crossed_incidence.py                                 # crossed design: prospective incidence + competing stops
"$py" trace_audit.py runs/followup/layer0/*.jsonl.gz --out results/audit/layer0     # independent audit of the factorial
"$py" make_tables.py
"$py" make_figures.py
"$py" -m unittest test_followup
# Optional (CPU, needs the two checkpoints in the HF cache): Probe 4 input hashes and outlier-channel groups
# "$py" outlier_groups.py   (review_table.py also writes results/review_outlier_probe_paired.csv)
echo "paper inputs regenerated under results/ and paper/{tables,figures}/"
