"""Correctness checks for the review follow-up cache modes (kvq.py: int3_kivi, int3_sinkk).

  python check_review_modes.py readback --mode int3_kivi|int3_sinkk   # eager, reads the paged cache back
  python check_review_modes.py graph    --mode int3_kivi|int3_sinkk   # CUDA graphs on, GPU-side counters
Each runs in a fresh process (patches are class-global). Raises on any mismatch.
"""
import argparse, json, os
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_PLUGINS", "")
import torch
import kvq

MODEL = "Qwen/Qwen3-8B"
WATCH = (0, 17, 35)


def prompts(n, t):
    from trace_io import read_jsonl
    rows = [r for r in read_jsonl("runs/qwen3-8b/bf16.jsonl") if len(r["token_ids"]) >= t]
    return [r["token_ids"][:t] for r in rows[:n]]


def per_channel(block, bits):  # independent re-implementation, float64
    b = block.double(); mn = b.amin(0, keepdim=True); mx = b.amax(0, keepdim=True)
    L = 2 ** bits - 1; st = ((mx - mn) / L).clamp_min(1e-8)
    return (torch.floor((b - mn) / st + 0.5).clamp(0, L) * st + mn)


def readback(mode):
    kind = kvq.special_mode(mode)
    kvq.patch_vllm(mode, required_backend="FLASH_ATTN")
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    inner = FlashAttentionImpl.do_kv_cache_update
    raw, caches, first_slot = {}, {}, {}

    def rec(self, layer, key, value, kv_cache, slot_mapping, *a, **kw):
        li = kvq._layer_idx(layer)
        if li in WATCH and key is not None:
            n = slot_mapping.shape[0]
            for s, k in zip(slot_mapping.tolist(), key[:n].detach().cpu()):
                raw.setdefault(li, {})[s] = k.clone()
            caches[li] = kv_cache
            first_slot.setdefault(li, slot_mapping[0].item())
        return inner(self, layer, key, value, kv_cache, slot_mapping, *a, **kw)
    rec._kvq = True
    FlashAttentionImpl.do_kv_cache_update = rec

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.45,
              enable_prefix_caching=False, enforce_eager=True, seed=0,
              **({"block_size": 32} if kind == "kivi" else {}))
    raw.clear(); first_slot.clear()                                # drop the profiling dummy run
    p = prompts(1, 3000)[0]
    if kind in ("newq", "histq"):
        kvq.set_runner(llm)
    out = llm.generate([TokensPrompt(prompt_token_ids=p)], SamplingParams(max_tokens=300, temperature=0))
    written = len(p) + len(out[0].outputs[0].token_ids) - 1
    res = {"written_tokens": written}
    for li in WATCH:
        kc = caches[li].unbind(0)[0]
        bs = kc.shape[1]
        flat = kc.reshape(-1, *kc.shape[2:])
        slots = sorted(raw[li])
        assert len(slots) == written, (li, len(slots), written)
        if kind == "kivi":
            blocks = {}
            for s in slots:
                blocks.setdefault(s // bs, []).append(s)
            full = part = 0
            for b, ss in blocks.items():
                stored = flat[torch.tensor(ss)].cpu()
                r = torch.stack([raw[li][s] for s in ss])
                if len(ss) == bs:
                    exp = per_channel(r.float(), 3).to(stored.dtype)
                    rd, sd = r.double(), stored.double()
                    step = ((rd.amax(0) - rd.amin(0)) / 7).clamp_min(1e-8)          # per (head, channel)
                    ulp = 2.0 ** (torch.floor(torch.log2(sd.abs().clamp_min(1e-30))) - 7)
                    # RTN spec: every stored key within half a per-channel step of its raw value
                    # (+ BF16 rounding of the stored value; ties may round either way)
                    over = (sd - rd).abs() > 0.5 * step * 1.001 + ulp
                    if over.any():
                        i = over.nonzero()[0].tolist()
                        raise AssertionError((li, b, "error > step/2", float(sd[tuple(i)]), float(rd[tuple(i)]),
                                              float(step[tuple(i[1:])])))
                    levels = max(len(set(c.tolist())) for c in stored.reshape(bs, -1).T)
                    assert levels <= 8, (li, b, "more than 2^3 levels in a channel", levels)
                    assert (stored != r).any(), (li, b, "full block not quantized")
                    frac_exact = float((stored == exp).float().mean())
                    assert frac_exact > 0.99, (li, b, frac_exact)
                    stats = res.setdefault(f"layer{li}_exact_vs_reference", [])
                    stats.append(frac_exact)
                    full += 1
                else:
                    assert torch.equal(stored, r), (li, b, "residual block must stay BF16")
                    part += 1
            assert full == written // bs and part == (1 if written % bs else 0), (full, part)
            ex = res.pop(f"layer{li}_exact_vs_reference")
            res[f"layer{li}"] = dict(full_blocks_quantized=full, residual_blocks_bf16=part,
                                     min_frac_exact_vs_reference=round(min(ex), 5))
        elif kind == "sinkk":
            s0 = first_slot[li]
            assert torch.equal(flat[s0].cpu(), raw[li][s0]), (li, "position-0 key must be BF16")
            others = [s for s in slots if s != s0]
            st = flat[torch.tensor(others)].cpu(); r = torch.stack([raw[li][s] for s in others])
            assert torch.equal(st, kvq.fake_quant_int(r.cuda(), 3, 32).cpu()), (li, "other keys must be INT3")
            res[f"layer{li}"] = dict(pos0_bf16=True, other_keys_int3=len(others))
        else:  # newq / histq: positions < prompt length are "history"
            order = list(raw[li].keys())                       # write order == position order (1 request)
            P = len(p)
            st = flat[torch.tensor(order)].cpu(); r = torch.stack([raw[li][s] for s in order])
            q = kvq.fake_quant_int(r.cuda(), 3, 32).cpu()
            hist_exp, new_exp = (r[:P], q[P:]) if kind == "newq" else (q[:P], r[P:])
            assert torch.equal(st[:P], hist_exp), (li, kind, "history keys wrong")
            assert torch.equal(st[P:], new_exp), (li, kind, "new keys wrong")
            res[f"layer{li}"] = dict(history_tokens=P, history="bf16" if kind == "newq" else "int3",
                                     new_tokens=len(order) - P, new="int3" if kind == "newq" else "bf16")
    print(json.dumps({"mode": mode, "check": "readback", **res}), flush=True)


def graph(mode):
    kind = kvq.special_mode(mode)
    if kind == "kivi":
        kvq.STATS["kivi_blocks"] = torch.zeros((), dtype=torch.long, device="cuda")
    elif kind == "sinkk":
        kvq.STATS["sink_tokens"] = 0
    else:
        kvq.STATS["hist_tokens"] = 0
    kvq.patch_vllm(mode, required_backend="FLASH_ATTN")
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.45,
              enable_prefix_caching=False, enforce_eager=False, seed=0,
              **({"block_size": 32} if kind == "kivi" else {}))
    ps = prompts(8, 1500)
    ps = [p[: 700 + 97 * i] for i, p in enumerate(ps)]          # ragged lengths
    if kind == "kivi":
        kvq.STATS["kivi_blocks"].zero_()
    elif kind == "sinkk":
        kvq.STATS["sink_tokens"] = 0
    else:
        kvq.set_runner(llm); kvq.STATS["hist_tokens"] = 0
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in ps],
                        SamplingParams(max_tokens=400, temperature=0, ignore_eos=True))
    written = [len(p) + len(o.outputs[0].token_ids) - 1 for p, o in zip(ps, outs)]
    L = llm.llm_engine.model_config.hf_config.num_hidden_layers
    if kind == "kivi":
        got, exp = int(kvq.STATS["kivi_blocks"].item()), L * sum(w // 32 for w in written)
    elif kind == "sinkk":
        got, exp = int(kvq.STATS["sink_tokens"]), L * len(ps)
    else:
        got, exp = int(kvq.STATS["hist_tokens"]), L * sum(len(p) for p in ps)
    assert got == exp, (mode, got, exp)
    print(json.dumps({"mode": mode, "check": "graph", "counted": got, "expected": exp,
                      "decode_tokens": sum(len(o.outputs[0].token_ids) for o in outs)}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["readback", "graph"])
    ap.add_argument("--mode", required=True)
    a = ap.parse_args()
    (readback if a.check == "readback" else graph)(a.mode)
