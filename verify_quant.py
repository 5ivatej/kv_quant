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
import argparse, json, os, sys
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_PLUGINS", "")
import torch

OUT = "results/verify"
N_TRACES, T = 4, 3072
MODEL = "Qwen/Qwen3-8B"


def texts():
    rows = [json.loads(l) for l in open("runs/qwen3-8b/bf16.jsonl")]
    rows = [r for r in rows if len(r["token_ids"]) >= T][:N_TRACES]
    return [r["token_ids"][:T] for r in rows]


# ---------- independent reference quantizer (integer codes, written without kvq) ----------
def ref_quant(x, bits, group=32):
    """Asymmetric RTN per contiguous group of `group` elements along the last dim, float64."""
    xs = x.detach().double().cpu()
    flat = xs.reshape(-1, group)
    lo, hi = flat.min(1).values, flat.max(1).values
    L = 2 ** bits - 1
    step = torch.where(hi > lo, (hi - lo) / L, torch.full_like(hi, 1e-8))
    codes = torch.floor((flat - lo[:, None]) / step[:, None] + 0.5).clamp(0, L)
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
        r, codes, step = ref_quant(x, b)
        xf = x.double()
        err = (y.double() - xf).abs().reshape(-1, 32)
        # bound: RTN error <= step/2 (+ bf16 output rounding of the dequantized value)
        bound = step[:, None] / 2 + xf.abs().reshape(-1, 32) * 2 ** -8 + 1e-6
        lv = torch.tensor([g.unique().numel() for g in y.reshape(-1, 32)[:5000]])
        # per-token independence: quantizing tokens one-at-a-time gives identical results
        y1 = torch.cat([kvq.fake_quant_int(x[i:i + 1], b, 32) for i in range(64)])
        res[f"int{b}"] = dict(
            max_abs_diff_vs_reference=float((y.double() - r.to(torch.bfloat16).double()).abs().max()),
            frac_elems_differ_vs_reference=float((y != r.to(torch.bfloat16)).float().mean()),
            error_within_half_step=bool((err <= bound).all()),
            max_levels_per_group=int(lv.max()), allowed_levels=2 ** b,
            batch_independent=bool(torch.equal(y1, y[:64])),
            shape_dtype_ok=(y.shape == x.shape and y.dtype == x.dtype),
            nan_free=bool(torch.isfinite(y.float()).all()),
            rel_err=float((y.float() - x.float()).norm() / x.float().norm()))
    c = torch.full((3, 8, 128), 2.5, dtype=torch.bfloat16)   # constant group: no div-by-zero
    res["constant_input_exact"] = bool(torch.equal(kvq.fake_quant_int(c, 3, 32), c))
    res["parse"] = {m: [list(kvq.parse_mode(m)), sorted(kvq.parse_skip(m))]
                    for m in ["int4", "int3", "int3_skip0", "int3_g32_skip0-1", "int2", "fp8", "bf16"]}
    return res


# ------------------------------------------- vLLM -------------------------------------------
def run_vllm(mode, eager, record):
    import kvq
    kvq.patch_vllm(mode if mode != "bf16" else "bf16")
    rec = {"calls": 0, "prefill_calls": 0, "decode_calls": 0, "max_err": 0.0, "skip_max_err": 0.0,
           "layers_seen": set()}
    if record:
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        patched = FlashAttentionImpl.do_kv_cache_update
        qfn = kvq.make_quantizer(mode) or (lambda t: t)
        skip = kvq.parse_skip(mode)

        def recorder(self, layer, key, value, kv_cache, slot_mapping, *a, **kw):
            raw_k, raw_v = key.clone(), value.clone()
            out = patched(self, layer, key, value, kv_cache, slot_mapping, *a, **kw)
            n = slot_mapping.shape[0]
            kc, vc = kv_cache.unbind(0)               # [blocks, block_size, H, D]
            sk = kc.reshape(-1, *kc.shape[2:])[slot_mapping.long()]
            sv = vc.reshape(-1, *vc.shape[2:])[slot_mapping.long()]
            li = kvq._layer_idx(layer)
            if li in skip:
                ek, ev = raw_k[:n], raw_v[:n]
                rec["skip_max_err"] = max(rec["skip_max_err"], float((sk - ek).abs().max()),
                                          float((sv - ev).abs().max()))
            else:
                ek, ev = qfn(raw_k[:n]), qfn(raw_v[:n])
                rec["max_err"] = max(rec["max_err"], float((sk - ek).abs().max()),
                                     float((sv - ev).abs().max()))
            rec["calls"] += 1; rec["layers_seen"].add(li)
            rec["prefill_calls" if n > 1 else "decode_calls"] += 1
            return out
        recorder._kvq = True
        FlashAttentionImpl.do_kv_cache_update = recorder

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=MODEL, dtype="bfloat16", kv_cache_dtype="auto", max_model_len=8192,
              gpu_memory_utilization=0.45, enable_prefix_caching=False, seed=0, enforce_eager=eager)
    toks = texts()
    outs = llm.generate([TokensPrompt(prompt_token_ids=t) for t in toks],
                        SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0))
    nll = []
    for t, o in zip(toks, outs):
        lp = o.prompt_logprobs
        nll.append([-lp[i][t[i]].logprob for i in range(1, len(t))])
    # greedy decode from a short prefix (exercises the decode path / CUDA graphs)
    g = llm.generate([TokensPrompt(prompt_token_ids=t[:512]) for t in toks],
                     SamplingParams(max_tokens=256, temperature=0))
    res = dict(mode=mode, eager=eager, nll=nll, greedy=[list(x.outputs[0].token_ids) for x in g])
    if record:
        rec["layers_seen"] = len(rec["layers_seen"]); res["record"] = rec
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
    os.makedirs(OUT, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--mode", default="bf16")
    ap.add_argument("--modes", default="bf16,int8,int4,int3,int2")
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    if a.cmd == "unit":
        r = unit(); json.dump(r, open(f"{OUT}/unit.json", "w"), indent=1); print(json.dumps(r, indent=1))
    elif a.cmd == "vllm":
        run_vllm(a.mode, a.eager, a.record)
    elif a.cmd == "hf":
        run_hf(a.modes.split(","))
