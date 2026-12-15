"""Correctness checks for the simulated KV-cache quantizer (kvq.py).

  python verify_quant.py unit                       # quantizer vs independent reference (CPU)
  python verify_quant.py vllm --mode M [--eager] [--record]
        teacher-forced NLL of fixed BF16 traces + greedy decode under mode M (one process per mode,
        since the patch is class-global). --record re-reads the paged KV cache after every write and
        checks stored == quant(raw) (skipped layers: stored == raw).
  python verify_quant.py hf --modes bf16,int8,int4,int3,int2
        independent reference: HF transformers, eager full-sequence attention, K/V quantized
        post-RoPE by a separately written quantizer. Same tokens -> NLL should match vLLM's.
"""
import argparse, json, os
from pathlib import Path
from trace_io import read_jsonl
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_PLUGINS", "")
import torch

OUT = "results/verify"
N_TRACES, T = 4, 3072
MODEL = "Qwen/Qwen3-8B"


def texts():
    from itertools import islice

    eligible = (r["token_ids"][:T] for r in read_jsonl("runs/qwen3-8b/bf16.jsonl") if r["n_tokens"] >= T)
    return list(islice(eligible, N_TRACES))


# ---------- independent reference quantizer (integer codes, written without kvq) ----------
def ref_quant(x, bits, group=32):
    """Asymmetric RTN per contiguous group of `group` elements along the last dim, float64."""
    xs = x.detach().double().cpu()
    flat = xs.reshape(-1, group)
    lo, hi = flat.min(1).values, flat.max(1).values
    L = 2 ** bits - 1
    step = ((hi - lo) / L).clamp_min(1e-8)
    codes = torch.round((flat - lo[:, None]) / step[:, None]).clamp(0, L)
    return (codes * step[:, None] + lo[:, None]).reshape(xs.shape), codes, step


def unit():
    import kvq
    torch.manual_seed(0)
    res = {}
    # realistic shapes: [tokens, kv_heads, head_dim]; include heavy-outlier channels like Qwen3 layer 0
    x = torch.randn(4096, 8, 128) * 3
    x[..., 5] *= 150; x[..., 77] *= 80
    x = x.to(torch.bfloat16)
    for b in (8, 4, 3, 2):
        y = kvq.fake_quant_int(x, b, 32)
        r, _, step = ref_quant(x, b)
        before_cast = kvq.fake_quant_int(x.float(), b, 32)
        xf = x.double().reshape(-1, 32)
        err = (before_cast.double().reshape_as(xf) - xf).abs()
        # Account for cancellation and division in the simulator's FP32 round trip.
        tolerance = 8 * torch.finfo(torch.float32).eps * xf.abs().amax(dim=-1, keepdim=True).clamp_min(1)
        bound = step[:, None] / 2 + tolerance
        lv = torch.tensor([g.unique().numel() for g in y.reshape(-1, 32)[:5000]])
        # per-token independence: quantizing tokens one-at-a-time gives identical results
        y1 = torch.cat([kvq.fake_quant_int(x[i:i + 1], b, 32) for i in range(64)])
        res[f"int{b}"] = dict(
            max_abs_diff_vs_reference=float((y.double() - r.to(torch.bfloat16).double()).abs().max()),
            frac_elems_differ_vs_reference=float((y != r.to(torch.bfloat16)).float().mean()),
            error_within_half_step_before_cast=bool((err <= bound).all()),
            output_matches_bf16_cast=bool(torch.equal(before_cast.to(x.dtype), y)),
            max_levels_per_group=int(lv.max()), allowed_levels=2 ** b,
            batch_independent=bool(torch.equal(y1, y[:64])),
            shape_dtype_ok=(y.shape == x.shape and y.dtype == x.dtype),
            nan_free=bool(torch.isfinite(y.float()).all()),
            rel_err=float((y.float() - x.float()).norm() / x.float().norm()))
    c = torch.full((3, 8, 128), 2.5, dtype=torch.bfloat16)   # constant group: no div-by-zero
    res["constant_input_exact"] = bool(torch.equal(kvq.fake_quant_int(c, 3, 32), c))
    res["parse"] = {m: [list(kvq.parse_mode(m)), sorted(kvq.parse_skip(m))]
                    for m in ["int4", "int3", "int3_skip0", "int3_g32_skip0-1", "int2", "fp8", "bf16"]}
    expected = {
        "int3_skipk0": ((False, True), (True, True)),
        "int3_skipv0": ((True, False), (True, True)),
        "int3_skip0": ((False, False), (True, True)),
        "int3_onlyk0": ((True, False), (False, False)),
        "int3_onlyv0": ((False, True), (False, False)),
        "int3_only0": ((True, True), (False, False)),
    }
    for mode, layers in expected.items():
        policy = kvq.cache_policy(mode)
        for layer, (use_k, use_v) in zip((0, 18), layers):
            k, v = kvq.quantize_kv(policy, lambda a: kvq.fake_quant_int(a, 3), layer, x[:8], x[8:16])
            assert torch.equal(k, kvq.fake_quant_int(x[:8], 3) if use_k else x[:8]), mode
            assert torch.equal(v, kvq.fake_quant_int(x[8:16], 3) if use_v else x[8:16]), mode
    res["layer_kv_policies_passed"] = list(expected)
    fp8 = kvq.make_quantizer("fp8_sim")
    fp8_input = torch.tensor([-512, -448, -1.2, 0, 1.2, 448, 512], dtype=torch.bfloat16)
    assert fp8(fp8_input).tolist() == [-448, -448, -1.25, 0, 1.25, 448, 448]
    example = torch.tensor([[[[0., 1., 2., 3., 4., 5., 7., 1024.]]]], dtype=torch.bfloat16)
    mask = example == 1024
    assert torch.equal(kvq.fake_quant_int(example, 3, 8, preserve=mask), example)
    assert torch.equal(kvq.fake_quant_int(example, 3, 8, preserve=torch.ones_like(mask)), example)
    assert torch.equal(kvq.fake_quant_int(example, 3, 8, preserve=torch.zeros_like(mask)),
                       kvq.fake_quant_int(example, 3, 8))
    res["outlier_range_controls_passed"] = True
    for b in (8, 4, 3, 2):
        row = res[f"int{b}"]
        assert all(row[k] for k in ("error_within_half_step_before_cast", "output_matches_bf16_cast",
                                    "batch_independent", "shape_dtype_ok", "nan_free")), row
        assert row["max_levels_per_group"] <= row["allowed_levels"], row
    assert res["constant_input_exact"]
    return res


# ------------------------------------------- vLLM -------------------------------------------
def run_vllm(mode, eager, record, revision):
    import kvq
    if record and (not eager or mode == "fp8"):
        raise ValueError("Cache readback requires --eager and BF16 storage; use fp8_sim for simulated FP8")
    kvq.patch_vllm(mode, required_backend="FLASH_ATTN")
    checks = {}
    phase = None
    if record:
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        patched = FlashAttentionImpl.do_kv_cache_update
        qfn = kvq.make_quantizer(mode) or (lambda t: t)
        policy = kvq.cache_policy(mode)

        def recorder(self, layer, key, value, kv_cache, slot_mapping, *a, **kw):
            out = patched(self, layer, key, value, kv_cache, slot_mapping, *a, **kw)
            if phase is None or key is None or value is None:
                return out
            valid = slot_mapping >= 0
            slots = slot_mapping[valid].long()
            if not slots.numel():
                return out
            raw_k, raw_v = key[:valid.numel()][valid], value[:valid.numel()][valid]
            kc, vc = kv_cache.unbind(0)
            blocks, offsets = slots // kc.shape[1], slots % kc.shape[1]
            stored_k, stored_v = kc[blocks, offsets], vc[blocks, offsets]
            li = kvq._layer_idx(layer)
            assert li >= 0, "Could not identify cache layer"
            expected_k, expected_v = kvq.quantize_kv(policy, qfn, li, raw_k, raw_v)
            group = "prefill" if phase == "prompt_logprobs" or slots.numel() > 1 else "single_request_decode"
            counts = checks.setdefault(group, {})
            stats = counts.setdefault(li, dict(writes=0, changed_k=0, changed_v=0))
            assert torch.equal(stored_k, expected_k), (group, li, "K readback")
            assert torch.equal(stored_v, expected_v), (group, li, "V readback")
            stats["writes"] += 1
            stats["changed_k"] += int((stored_k != raw_k).any())
            stats["changed_v"] += int((stored_v != raw_v).any())
            return out
        recorder._kvq = True
        FlashAttentionImpl.do_kv_cache_update = recorder

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=MODEL, revision=revision, tokenizer_revision=revision, dtype="bfloat16",
              kv_cache_dtype="fp8_e4m3" if mode == "fp8" else "auto", max_model_len=8192,
              gpu_memory_utilization=0.45, enable_prefix_caching=False, seed=0, enforce_eager=eager,
              attention_config={"backend": "FLASH_ATTN"})
    toks = texts()
    phase = "prompt_logprobs"
    outs = llm.generate([TokensPrompt(prompt_token_ids=t) for t in toks],
                        SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0))
    nll = []
    for t, o in zip(toks, outs):
        lp = o.prompt_logprobs
        nll.append([-lp[i][t[i]].logprob for i in range(1, len(t))])
    # One request at a time exposes actual single-token decoding to the eager recorder.
    phase = "greedy"
    params = SamplingParams(max_tokens=256, temperature=0, ignore_eos=True)
    g = []
    for t in toks:
        g.extend(llm.generate([TokensPrompt(prompt_token_ids=t[:512])], params))
    res = dict(mode=mode, eager=eager, nll=nll, greedy=[list(x.outputs[0].token_ids) for x in g])
    if record:
        expected_layers = set(range(llm.model_config.hf_config.num_hidden_layers))
        assert set(checks.get("prefill", {})) == expected_layers, "Missing prefill layers"
        assert set(checks.get("single_request_decode", {})) == expected_layers, "Missing decode layers"
        for group in checks.values():
            for layer, stats in group.items():
                assert stats["writes"] > 1
                assert (stats["changed_k"] > 0, stats["changed_v"] > 0) == policy.quantized(layer)
        res["record"] = checks
    tag = f"vllm_{mode}{'_eager' if eager else ''}{'_rec' if record else ''}"
    json.dump(res, open(f"{OUT}/{tag}.json", "w"))
    print(tag, "mean NLL", sum(map(sum, nll)) / sum(map(len, nll)), res.get("record"))


# -------------------------------- independent HF reference ---------------------------------
def run_hf(modes):
    from transformers import AutoModelForCausalLM
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    import torch.nn.functional as F
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    state = {"bits": None}

    def q_dev(x, bits, group=32):  # second, independent implementation (on GPU, float64)
        s = x.shape
        f = x.double().reshape(-1, group)
        lo = f.min(1, keepdim=True).values; hi = f.max(1, keepdim=True).values
        L = 2 ** bits - 1
        step = ((hi - lo) / L).clamp_min(1e-8)
        return (torch.floor((f - lo) / step + 0.5).clamp(0, L) * step + lo).reshape(s).to(x.dtype)

    def attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        # key/value: [B, H_kv, T, D], post-RoPE, before GQA repeat -> per-token, per-kv-head groups
        if state["bits"]:
            key, value = q_dev(key, state["bits"]), q_dev(value, state["bits"])
        rep = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(rep, 1); value = value.repeat_interleave(rep, 1)
        o = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling)
        return o.transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS["kvq_ref"] = attn
    model.config._attn_implementation = "kvq_ref"
    for m in model.modules():
        if hasattr(m, "config") and hasattr(m.config, "_attn_implementation"):
            m.config._attn_implementation = "kvq_ref"
    toks = texts()
    res = {}
    for mode in modes:
        state["bits"] = None if mode == "bf16" else int(mode[3:])
        nll = []
        with torch.no_grad():
            for t in toks:
                ids = torch.tensor([t]).cuda()
                lp = model(ids).logits.float().log_softmax(-1)[0, :-1]
                nll.append((-lp.gather(1, ids[0, 1:, None])[:, 0]).tolist())
        res[mode] = nll
        print("hf", mode, "mean NLL", sum(map(sum, nll)) / sum(map(len, nll)), flush=True)
    json.dump(res, open(f"{OUT}/hf.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--mode", default="bf16")
    ap.add_argument("--modes", default="bf16,int8,int4,int3,int2")
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--revision")
    ap.add_argument("--out-dir", type=Path, default=Path(OUT))
    a = ap.parse_args()
    OUT = str(a.out_dir)
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "unit":
        r = unit(); json.dump(r, open(f"{OUT}/unit.json", "w"), indent=1); print(json.dumps(r, indent=1))
    elif a.cmd == "vllm":
        run_vllm(a.mode, a.eager, a.record, a.revision)
    elif a.cmd == "hf":
        run_hf(a.modes.split(","))
