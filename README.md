# KV-cache quantization and long chain-of-thought collapse

Code, raw traces, analysis and paper for a study of how KV-cache precision (BF16 / FP8 / INT4 / INT3 / INT2)
affects long-CoT reasoning in Qwen3-8B and Qwen3-14B on AIME 2024/2025 and GPQA-Diamond (32k-token budget).

## Key results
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
large as the attention-logit signal there (logit SNR 0.98 vs 2.39 for 14B).

## Layout
- `kvq.py` - simulated INT-b KV cache (quantize-dequantize on cache write, vLLM monkeypatch); `_skipN` keeps layer N in BF16
- `gen.py`, `run_all.sh`, `run_ablation.sh` - trace generation (vLLM 0.15.1)
- `grading.py`, `analyze.py`, `stats.py`, `ablation.py` - grading, loop detection, taxonomy, bootstrap / GLM stats
- `entropy*.py`, `logit_scale.py`, `key_channels.py` - mechanism probes
- `verify_quant.py`, `run_verify.sh` - correctness checks of the simulated quantizer (results in `results/verify/`)
- `make_figures.py`, `make_tables.py`, `paper/` - figures, tables, LaTeX source
- `runs/<model>/<mode>.jsonl.gz` - all generated traces (8 samples/AIME problem, 2/GPQA question)
- `results/` - graded traces, tables, probe outputs

## Reproduce
```bash
python prep_data.py                    # writes data/problems.jsonl (needs HF access to GPQA)
gunzip -k runs/*/*.jsonl.gz            # or regenerate: python gen.py --mode int3 --model Qwen/Qwen3-8B --out runs/qwen3-8b/int3.jsonl
python analyze.py && python stats.py && python make_figures.py && python make_tables.py
```
Environment: `VLLM_ENABLE_V1_MULTIPROCESSING=0` (patch must run in-process), single H100.
