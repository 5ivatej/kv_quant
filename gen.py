"""Generate long-CoT traces or continuations from saved BF16 token prefixes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from trace_io import read_jsonl

SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision", help="Immutable model and tokenizer revision")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", default=Path("data/problems.jsonl"), type=Path)
    parser.add_argument("--tasks", default="aime24,aime25,gpqa")
    parser.add_argument("--n_math", type=int, default=4)
    parser.add_argument("--n_mc", type=int, default=2)
    parser.add_argument("--max_tokens", type=int, default=32768)
    parser.add_argument("--max_model_len", type=int)
    parser.add_argument("--allow_context_cap", action="store_true",
                        help="Allow the total context limit to shorten individual generation budgets")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--gpu_mem", type=float, default=0.88)
    parser.add_argument("--max_num_seqs", type=int, default=256)
    parser.add_argument("--backend", choices=["FLASH_ATTN", "FLASHINFER", "TRITON_ATTN"])
    parser.add_argument("--flash_attn_version", choices=[2, 3], type=int)
    parser.add_argument("--enforce_eager", action="store_true")
    parser.add_argument("--no_prefix_caching", action="store_true")
    parser.add_argument("--block_size", type=int, help="Paged KV block size (int*_kivi needs 32)")
    parser.add_argument("--prefix_traces", type=Path)
    parser.add_argument("--prefix_len", type=int)
    args = parser.parse_args()
    if args.out.suffix != ".jsonl":
        parser.error("--out must end in .jsonl")
    if (args.prefix_traces is None) != (args.prefix_len is None):
        parser.error("--prefix_traces and --prefix_len must be used together")
    if args.prefix_len is not None and args.prefix_len <= 0:
        parser.error("--prefix_len must be positive")
    if args.max_tokens <= 0 or min(args.n_mc, args.n_math) <= 0 or args.limit < 0:
        parser.error("Token and sample counts must be positive, and --limit must be nonnegative")
    if args.flash_attn_version and args.backend != "FLASH_ATTN":
        parser.error("--flash_attn_version requires --backend FLASH_ATTN")
    return args


def sample_seed(question, sample, prefix_len=None):
    key = f"{question}|{sample}"
    if prefix_len is not None:
        key += f"|branch|{prefix_len}"
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


def file_digest(path):
    if path is None:
        return None
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def resolved_revision(model, revision):
    """Commit hash of the Hugging Face snapshot that will actually be loaded (recorded in the manifest)."""
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(model, revision=revision, local_files_only=True)).name
    except Exception as exc:  # offline cache miss: record why
        return f"unresolved: {type(exc).__name__}"


def load_prefixes(args, problems):
    prefixes = {}
    if args.prefix_traces is None:
        return prefixes
    ids = {p["id"]: p for p in problems}
    seen = set()
    for row in read_jsonl(args.prefix_traces):
        if row["mode"] != "bf16" or row.get("prefix_tokens", 0):
            raise ValueError("Landmark candidates must come from full BF16 generations")
        if row["id"] not in ids:
            continue
        key = row["id"], row["sample"]
        if key in seen:
            raise ValueError(f"Duplicate prefix source request: {key}")
        seen.add(key)
        if row["task"] != ids[row["id"]]["task"] or row["answer"] != ids[row["id"]]["answer"]:
            raise ValueError(f"Prefix data disagree with the problem manifest: {key}")
        if len(row["token_ids"]) != row["n_tokens"]:
            raise ValueError(f"Bad token count in prefix source: {key}")
        if row["n_tokens"] > args.prefix_len:
            prefixes[key] = (
                row["token_ids"][:args.prefix_len], row["prompt_len"], row.get("prompt_sha256")
            )
    if not prefixes:
        raise ValueError("No BF16 traces reached this landmark for the selected questions")
    return prefixes


def prepare_output(path, config, expected):
    config_path = path.with_suffix(".config.json")
    if path.with_suffix(".jsonl.gz").exists():
        raise ValueError(f"Archived traces already exist for {path}; choose a fresh output path")
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError(f"Run configuration changed for {path}; choose a fresh output path")
    elif path.exists() and path.stat().st_size:
        raise ValueError(f"Cannot safely append to {path} without its run configuration")
    done = set()
    if path.exists():
        for row in read_jsonl(path):
            key = row["id"], row["sample"]
            if key in done or key not in expected or row["mode"] != config["mode"]:
                raise ValueError(f"Unexpected or duplicate existing request in {path}: {key}")
            done.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        pending = config_path.with_suffix(".tmp")
        pending.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        pending.replace(config_path)
    return done


def main():
    args = parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_PLUGINS", "")

    tasks = set(args.tasks.split(","))
    problems = [p for p in read_jsonl(args.data) if p["task"] in tasks]
    problems = problems[:args.limit] if args.limit else problems
    if not problems or len({p["id"] for p in problems}) != len(problems):
        raise ValueError("Select a nonempty problem set with unique IDs")
    if not args.data.exists():
        args.data = args.data.with_suffix(".jsonl.gz")
    if args.prefix_traces and not args.prefix_traces.exists():
        args.prefix_traces = args.prefix_traces.with_suffix(".jsonl.gz")
    prefixes = load_prefixes(args, problems)
    if args.prefix_traces:
        # Use every available sample that reached the landmark, independent of continuation arm.
        samples = {}
        for question, sample in sorted(prefixes):
            samples.setdefault(question, []).append(sample)
    else:
        samples = {p["id"]: range(args.n_math if p["type"] == "math" else args.n_mc) for p in problems}

    max_model_len = args.max_model_len or (args.max_tokens + (args.prefix_len or 0) + 4096)
    config = {
        "mode": args.mode, "model": args.model, "revision": args.revision,
        "resolved_revision": resolved_revision(args.model, args.revision),
        "data_sha256": file_digest(args.data), "tasks": sorted(tasks), "limit": args.limit,
        "n_math": args.n_math, "n_mc": args.n_mc,
        "prefix_source_sha256": file_digest(args.prefix_traces), "prefix_len": args.prefix_len,
        "split_at_branch": args.mode.endswith(("_histt", "_allt")),
        "log_preemptions": args.prefix_traces is not None,
        "max_tokens": args.max_tokens, "max_model_len": max_model_len, "sampling": SAMPLING,
        "allow_context_cap": args.allow_context_cap,
        "gpu_mem": args.gpu_mem, "max_num_seqs": args.max_num_seqs,
        "backend": args.backend, "flash_attn_version": args.flash_attn_version,
        "enforce_eager": args.enforce_eager, "prefix_caching": not args.no_prefix_caching,
        "block_size": args.block_size,
        "generator_sha256": file_digest(Path(__file__)),
        "quantizer_sha256": file_digest(Path(__file__).with_name("kvq.py")),
    }
    expected = {(question, sample) for question, ss in samples.items() for sample in ss}
    done = prepare_output(args.out, config, expected)
    if not expected - done:
        print(f"[gen] {args.mode}: all {len(done)} requests already complete")
        return

    import kvq
    from vllm import LLM, SamplingParams, __version__ as vllm_version
    from vllm.config.attention import AttentionConfig
    from vllm.inputs import TokensPrompt

    if kvq.special_mode(args.mode) in ("histt", "allt", "newq", "histq") and not (
            args.enforce_eager and args.no_prefix_caching):
        raise ValueError("history/new-write modes need --enforce_eager --no_prefix_caching (no graph replay, "
                         "no shared prompt blocks)")
    if kvq.special_mode(args.mode) == "kivi" and args.block_size != 32:
        raise ValueError("int*_kivi uses one 32-token paged block per key group; pass --block_size 32")
    policy = kvq.cache_policy(args.mode)
    if policy.enabled and args.mode != "fp8" and os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] != "0":
        raise ValueError("Simulated KV cache modes require VLLM_ENABLE_V1_MULTIPROCESSING=0")
    kvq.patch_vllm(args.mode, required_backend=args.backend)
    llm = LLM(
        model=args.model, revision=args.revision, tokenizer_revision=args.revision,
        dtype="bfloat16", kv_cache_dtype="fp8_e4m3" if args.mode == "fp8" else "auto",
        max_model_len=max_model_len, gpu_memory_utilization=args.gpu_mem,
        max_num_seqs=args.max_num_seqs, enable_prefix_caching=not args.no_prefix_caching,
        enforce_eager=args.enforce_eager, seed=0,
        **({"block_size": args.block_size} if args.block_size else {}),
        attention_config=AttentionConfig(backend=args.backend, flash_attn_version=args.flash_attn_version),
    )
    if kvq.special_mode(args.mode) in ("newq", "histq", "histt", "allt"):
        kvq.set_runner(llm)
    if kvq.special_mode(args.mode) in ("histt", "allt"):
        kvq.split_at_branch(llm)  # recompute after preemption must not mix history and the branch in one chunk
    if args.prefix_traces is not None:
        kvq.log_preemptions(llm)  # branch runs: record per-request preemptions (total, after the branch)
    tok = llm.get_tokenizer()
    eng = llm.llm_engine
    layer_count = eng.model_config.hf_config.num_hidden_layers
    if any(index >= layer_count for index in policy.layers):
        raise ValueError(f"{args.mode} targets a layer outside the {layer_count}-layer model")

    requests = {}
    for problem in problems:
        sid = problem["id"]
        pending = [sample for sample in samples.get(sid, ()) if (sid, sample) not in done]
        if not pending:
            continue
        ids = tok.apply_chat_template(
            [{"role": "user", "content": problem["prompt"]}], tokenize=True,
            add_generation_prompt=True, enable_thinking=True,
        )
        if not isinstance(ids, list):
            ids = list(ids["input_ids"])
        prompt_digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        for sample in pending:
            prefix, original_len, original_digest = prefixes.get((sid, sample), ([], len(ids), None))
            if original_len != len(ids) or (original_digest and original_digest != prompt_digest):
                raise ValueError(f"Prompt differs from the BF16 source for {sid} sample {sample}")
            budget = min(args.max_tokens, max_model_len - len(ids) - len(prefix))
            if budget <= 0 or (budget < args.max_tokens and not args.allow_context_cap):
                raise ValueError(f"{sid}: prompt + prefix + generation budget exceeds --max_model_len")
            seed = sample_seed(sid, sample, args.prefix_len)
            params = SamplingParams(**SAMPLING, max_tokens=budget, seed=seed)
            rid = f"{sid}::{sample}"
            requests[rid] = problem, sample, len(ids), prompt_digest, prefix, seed, budget
            eng.add_request(rid, TokensPrompt(prompt_token_ids=ids + prefix), params)

    print(f"[gen] mode={args.mode} queued={len(requests)} already_done={len(done)}", flush=True)
    start = time.monotonic()
    num_done = output_tokens = 0
    with args.out.open("a", encoding="utf-8") as dest:
        while eng.has_unfinished_requests():
            for result in eng.step():
                if not result.finished:
                    continue
                problem, sample, prompt_len, digest, prefix, seed, budget = requests[result.request_id]
                output = result.outputs[0]
                token_ids = list(output.token_ids)
                # Grade the combined reasoning text. Analyze loop timing on continuation tokens.
                text = tok.decode(prefix + token_ids, skip_special_tokens=True) if prefix else output.text
                record = dict(
                    id=problem["id"], task=problem["task"], type=problem["type"], answer=problem["answer"],
                    sample=sample, mode=args.mode, model=args.model, revision=args.revision,
                    prompt_len=prompt_len, prompt_sha256=digest, prefix_tokens=len(prefix),
                    seed=seed, max_tokens=args.max_tokens, max_model_len=max_model_len,
                    effective_max_tokens=budget,
                    vllm_version=vllm_version, finish_reason=output.finish_reason,
                    n_tokens=len(token_ids), text=text, token_ids=token_ids,
                )
                if args.prefix_traces is not None:   # internal ids are the external id + "-<suffix>"
                    pre = [v for k, v in kvq.STATS.get("preemptions", {}).items()
                           if k == result.request_id or k.rsplit("-", 1)[0] == result.request_id]
                    record["num_preemptions"] = sum(v[0] for v in pre)
                    record["post_branch_preemptions"] = sum(v[1] for v in pre)
                dest.write(json.dumps(record) + "\n")
                dest.flush()
                num_done += 1
                output_tokens += len(token_ids)
                elapsed = time.monotonic() - start
                print(f"[gen] {num_done}/{len(requests)} {result.request_id} len={len(token_ids)} "
                      f"fin={output.finish_reason} | {output_tokens/elapsed:.0f} tok/s "
                      f"elapsed {elapsed/60:.1f}m", flush=True)
    print("[gen] done", flush=True)


if __name__ == "__main__":
    main()
