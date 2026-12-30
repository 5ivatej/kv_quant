# KV-cache quantization and long chain-of-thought collapse

Code, raw traces, analysis and paper for a study of how KV-cache precision (BF16 / FP8 / INT4 / INT3 / INT2)
affects long-CoT reasoning in Qwen3-8B and Qwen3-14B on AIME 2024/2025 and GPQA-Diamond (32k-token budget).


**Authors:** Sivateja Trikutam and Gokul Nandan (see `CITATION.cff`).

## Originally reported results
| Model | Mode | AIME | GPQA | Notes |
|---|---|---|---|---|
| Qwen3-8B | BF16 | 71.2 | 60.6 | |
| | FP8 | 70.8 | 60.1 | free, 1.5-1.7x faster |
| | INT4 | 67.7 | 56.3 | silent ~4 pt drop |
| | INT3 | 28.7 | 38.4 | collapse; repetition loops from ~6k tokens |
| | INT2 | 0 | 0 | |
| | INT3, layer 0 kept BF16 | 55.8 | 53.3 | recovers ~65% of gap, 97% of excess loops |
| Qwen3-14B | BF16 | 74.6 | 64.9 | |
| | FP8 | 75.0 | 62.4 | |
| | INT4 | 75.0 | 65.2 | |
| | INT3 | 68.1 | 65.2 | no loops |

Mechanism: in Qwen3-8B layer 0, 98.7% of key energy lies in 4 of 128 channels, so per-token INT3 noise is as
large as the attention-logit signal there (causally masked logit SNR 0.95 vs 2.33 for 14B; a candidate explanation of the 8B/14B gap).

## Reproducing the paper

`./reproduce_paper.sh` regenerates every table, figure and quoted number from the committed `runs/**/*.jsonl.gz`
(CPU only). Install `pip install -r requirements-cpu.txt` first; `math-verify` is required, since the AIME grader's
symbolic fallback changes reported scores when it is missing. The GPQA grader also accepts `\fbox{}` and falls back
to an "answer ... (X)" letter pattern after `</think>` when no boxed answer exists (credits one trace in all runs).
Bootstrap resamples: 5,000 (main-sweep deltas), 2,000 (Fig 2 bands, incidence CIs), 4,000 (follow-up contrasts).
For a guarded rerun of the crossed design use `run_crossed_guarded.sh` (fresh output dir, post-branch preemption
preflight, per-request preemption counts); `run_review2.sh` is kept only as the record of the archived runs. Analyze a rerun with `review_table.py --crossed_dir <OUT> --require_guard`
and `crossed_incidence.py --crossed_dir <OUT> --require_guard`; both refuse arms that come from different runs. One loop definition is used everywhere: cap hit + final 2,048 tokens periodic or >50% repeated 32-grams.
Model loads were not pinned; the only cached snapshots were Qwen3-8B `b968826d9c46` and Qwen3-14B `40c069824f45`
(new runs record `resolved_revision` in their manifest).

## Layout
- `kvq.py` - simulated INT-b KV cache (quantize-dequantize on cache write, vLLM monkeypatch); `_skipN` keeps layer N in BF16
- `gen.py`, `run_all.sh`, `run_ablation.sh` - trace generation (vLLM 0.15.1)
- `grading.py`, `analyze.py`, `stats.py`, `ablation.py` - grading, loop detection, taxonomy, bootstrap / GLM stats
- `entropy*.py`, `logit_scale.py`, `key_channels.py` - mechanism probes
- `verify_quant.py`, `run_verify.sh` - correctness checks of the simulated quantizer (results in `results/verify/`)
- `make_figures.py`, `make_tables.py`, `paper/` - figures, tables, LaTeX source
- `runs/<model>/<mode>.jsonl.gz` - all generated traces (8 samples/AIME problem, 2/GPQA question)
- `results/` - graded traces, tables, probe outputs

## Layer-0 key/value follow-up (Qwen3-8B, Dec 2026)

Full sweep, 876 traces per arm, identical seeds, one fresh run of every arm (`runs/followup/layer0/*.jsonl.gz`;
table built by `followup_table.py` -> `results/followup_layer0.csv`, `paper/tables/ablation.tex`; audit in `results/audit/layer0/`).

| Rest of cache | Layer setting | AIME | GPQA | Loops | Δ acc (all) |
|---|---|---|---|---|---|
| - | BF16 (all layers) | 71.2 | 60.9 | 1.0% | - |
| - | INT3 (all layers) | 28.7 | 38.4 | 30.7% | - |
| INT3 | layer 0 K+V in BF16 | 55.8 | 53.3 | 1.8% | +17.7 vs INT3 (p<0.001) |
| INT3 | layer 0 K in BF16 | 55.8 | 55.1 | 2.4% | +19.1 vs INT3 (p<0.001) |
| INT3 | layer 0 V in BF16 | 32.5 | 37.6 | 33.9% | +0.3 vs INT3 (p=0.89) |
| INT3 | layer 18 K+V in BF16 (control) | 32.9 | 38.1 | 31.7% | +0.8 vs INT3 (p=0.66) |
| BF16 | layer 0 K+V in INT3 | 53.8 | 50.8 | 13.6% | -11.8 vs BF16 (p<0.001) |
| BF16 | layer 0 K in INT3 | 54.4 | 48.5 | 14.8% | -13.4 vs BF16 (p<0.001) |
| BF16 | layer 0 V in INT3 | 70.6 | 58.3 | 0.8% | -2.1 vs BF16 (p=0.22) |

Loops use the single cap-ending rule. Rescuing layer 0's keys removes about 95% of INT3's excess repetition, and quantizing
them alone produces about half of it; the effect is amplified when the rest of the cache is also INT3. Its values show no detected rescue.
The rerun endpoints reproduce the original sweep, and `trace_audit.py` reproduces the original paper numbers.

## Cache-format controls and crossed design (third review, Dec 2026)

Built by `review_table.py` from `runs/followup/review/**/*.jsonl.gz` -> `results/review_*.csv`,
`paper/tables/{schemes,crossed}.tex`, `paper/figures/fig10_crossed.pdf`. Queue: `run_review.sh`, `run_review2.sh`.

| Qwen3-8B, INT3 cache | AIME | GPQA | Loops | Δ acc vs BF16 [95% CI] |
|---|---|---|---|---|
| per-token g32 (main) | 28.7 | 38.4 | 30.7% | -27.1 |
| per-token, 32-token pages | 33.3 | 35.9 | 30.7% | -28.0 |
| first-token keys BF16 (sink) | 32.9 | 40.4 | 28.2% | -24.6 |
| layer-0 keys BF16 | 55.8 | 55.1 | 2.4% | -8.0 [-12.2, -3.8] |
| KIVI-style per-channel keys | 67.1 | 61.6 | 0.6% | -0.4 [-3.6, +3.0] |

- KIVI-style arm keeps the newest incomplete 32-token page in BF16, so it is a combined policy (grouping axis +
  residual/page-sealing schedule); the residual-matched per-token control has not been run. By benchmark vs BF16:
  AIME -4.2 [-7.9, -0.4], GPQA +0.8 [-3.5, +4.8].
- Qwen3-14B: no INT3 scheme differs detectably in loops; layer-0 keys BF16 is -4.0 [-7.6, -0.5] vs INT3 (borderline).
- Crossed design (8B, 371 BF16 traces branched at 4,096 / 12,288, 12,288 more tokens): quantizing history and new
  writes together increases loops more than the sum of their separate effects (interaction +20.1 [+13.8, +27.0] /
  +11.4 [+4.3, +18.4] loop points); at the later branch a quantized history alone also raises them (+8.5 [+3.8, +13.7]).
  Prospective incidence with competing stops: `crossed_incidence.py`. The first continuation token is sampled from the
  exact BF16 prefix and is identical in all four arms.
  Modes `int3_newq/histt/allt` require `--enforce_eager --no_prefix_caching`; `check_review_modes.py online` verifies them.
- Shared-bank probe (`entropy_matched.py --trace-files ... --outlier-calibration 512`): layer-0 INT3 key KL 4.31 (8B) vs
  0.54 (14B) on identical inputs; fitting the range without the 4 high-energy channels -> 0.061; restoring them -> 4.10.
  `outlier_groups.py` (CPU) writes the input-token hashes and per-trace values (`results/review_probe_traces.csv`)
  and where the outlier channels sit (8B: channels 30, 36, 51, 94 in 7/8 heads, i.e. 3 of 4 quantization groups).

## Reanalyze existing traces

The compressed traces can be read directly. This audit writes a per-trace manifest, counts,
observed competing-event incidence, and paired question-macro and trace-micro deltas.

```bash
python3 trace_audit.py runs/qwen3-8b/*.jsonl.gz runs/qwen3-14b/*.jsonl.gz --out results/audit
```

The audit preserves both parser correctness and correctness under the manuscript's rule
that a length stop is incorrect. It also keeps the historical taxonomy, retrospective onset,
and period figure inclusion separate. Its tail-loop outcome requires a length stop and uses
the manuscript's 2,048-token suffix. Its prospective detector reports the first qualifying
2,048-token window at the window's end, in 256-token steps. A correct or incorrect stop ends
the observation opportunity for new repetition. The older Kaplan–Meier curves treat stops
as censoring and answer a different question. The audit works with the standard library.
Install `math-verify` to include the original AIME symbolic grading fallback. The full archives
contain one accepted symbolic expression that exact integer grading alone misses.

The historically checked-in LaTeX, tables, and results describe the original analysis. The
simulated INT formats write dequantized BF16 tensors, with FP32 scale and offset arithmetic.
A hypothetical packed group with two FP16 fields costs one metadata bit per element at
group size 32, before padding. A packed cache with that metadata has not been validated here.

## Run follow-up experiments

Use one H100, vLLM 0.15.1, and the original Qwen tokenizer and checkpoint. `prep_data.py` needs
authorized Hugging Face access to GPQA. Set `REVISION` to the matching immutable model revision
when known, and `CUDA_VISIBLE_DEVICES` for the allocated GPU. The launcher reuses no archived
results as baselines for new full-trace arms. Run files include sampling and provenance
metadata, and resuming with a changed configuration is rejected.

```bash
python3 prep_data.py
bash run_layer0_flow.sh
python3 trace_audit.py runs/followup/layer0/*.jsonl --out results/audit/layer0
```

`run_layer0_flow.sh` runs verification, the smoke test, and the full sweep in order. It stops
at the first failed stage. Use `bash run_layer0_flow.sh --dry-run` to preview all three stages.

- `verify` reads back K and V from the paged cache in eager prefill and single-request decode.
- `layer0` runs K-only, V-only, and joint rescue under INT3, and the reciprocal interventions
  on an otherwise BF16 cache. Layer-18 rescue is a control.
- `layer45` adds layer-4 and layer-5 key rescue to the layer-0 K-only intervention.
- `landmarks` gives BF16, INT3, and layer-0 key rescue the same saved BF16 prefixes and 4,096
  new tokens. Each arm rebuilds cache state from those tokens under its own precision. This
  identifies a paired continuation effect among eligible prefixes at each landmark, with
  timing measured from the branch. It does not hold historical cache precision fixed or
  independently vary INT3 exposure duration.
- `fp8` compares BF16, simulated unit-scale FP8 K/V with BF16 cache storage, and native FP8.
  This separates a cache-numerics intervention from the native serving configuration. For
  Qwen3-14B, use a separate run directory, for example
  `MODEL=Qwen/Qwen3-14B RUN_DIR=runs/followup/14b bash run_followup.sh fp8`.

Append `--dry-run` to preview a stage. For historical context settings use
`gen.py --max_model_len 34816 --allow_context_cap`. Follow-up full traces default to a
36,864-token total context so the 32,768-token generation cap also fits the longest
archived prompt. For smoke-run analysis supply `--cap 256` when analyzing older smoke traces
without run metadata.

Run the shared-prefix probe with the same input bank for each checkpoint:

```bash
for model in Qwen3-8B Qwen3-14B; do
  python3 entropy_matched.py --model "Qwen/$model" \
    --trace-files runs/qwen3-8b/bf16.jsonl.gz runs/qwen3-14b/bf16.jsonl.gz \
    --n 12 --max-generated 8192 --outlier-calibration 512 \
    --out "runs/followup/matched-$model.jsonl"
done
```

Check the prompt hashes before comparing checkpoints. The layer-0 outlier probe fits a
per-head channel mask on the leading prefix and measures local attention effects against
random-channel and post-quantization restoration controls. It keeps V exact for these
comparisons. It does not measure free-running accuracy or deployment memory for a sidecar.
