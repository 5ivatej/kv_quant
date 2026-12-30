"""Correctness checks for the review follow-up cache modes (kvq.py: int3_kivi, int3_sinkk, int3_newq/histt/allt).

  python check_review_modes.py online   --mode int3_histt [--preempt]  # per-step K/V invariant, chunked prefill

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


def online(mode, model=MODEL, preempt=False, split=True, late=False):
    """Step-by-step cache invariant for the history/new-write modes (newq, histt, allt), K and V, every request.
    Chunked prefill with 1-token remainders (max_num_batched_tokens=512, prompts of 512k+1 tokens), eager,
    no prefix caching; with --preempt the KV pool is too small for the batch, forcing preemption + recompute.
    Expected value of position p of a request with prompt length P after this step's write:
      p <  P: BF16 raw (newq; histt/allt before the branch token at position P is written), else Q(raw)
      p >= P: Q(raw) (newq, allt) or BF16 raw (histt).
    Provenance (layers 0, 1, mid, last): after the branch, stored history must also match Q(K/V of the ORIGINAL
    prefill), not Q(K/V recomputed after preemption under an already-transcoded history). A recompute uses a
    different chunking, so BF16 rounding moves the raw K slightly (recompute_raw_rel_err) and can flip quantization
    levels; the stored history passes if its deviation from Q(original) is no larger than that rounding, and the
    rounding itself stays below 0.1; this holds separately for K and V in every checked layer. split=False disables kvq.split_at_branch to show the failure it prevents
    (Qwen3-8B, --preempt --late: rel. error 0.54 and raw drift 1.36 without it; 0.034 vs 0.050 with it).
    No recompute: exact equality."""
    kind = kvq.special_mode(mode)
    assert kind in ("newq", "histt", "allt"), mode
    kvq.patch_vllm(mode, required_backend="FLASH_ATTN")
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    inner = FlashAttentionImpl.do_kv_cache_update
    raw, first, seen = {}, {}, set()
    stats = dict(steps=0, checked_positions=0, rewrites=0, branch_events=0, prov_checked=0,
                 prov_mismatch_frac=0.0, prov_rel_err=0.0, branch_splits=0,
                 recompute_raw_rel_err=0.0)
    per = {}   # per (layer, tensor): max deviation from Q(original) and max raw BF16 drift on recompute
    watch = {0}
    prov = set()

    def chk(self, layer, key, value, kv_cache, slot_mapping, *a, **kw):
        li = kvq._layer_idx(layer)
        st = kvq._step_tokens(layer) if key is not None else None
        out = inner(self, layer, key, value, kv_cache, slot_mapping, *a, **kw)
        if st is None or li not in watch | prov:
            return out
        md, tok_req, pos, npt = st
        ids = kvq.RUNNER.input_batch.req_ids
        flat = kv_cache.view(2, -1, *kv_cache.shape[3:])
        bs = kv_cache.shape[2]
        for i, (r, p_) in enumerate(zip(tok_req.tolist(), pos.tolist())):
            if li not in watch:
                break
            key_ = (ids[r], p_)
            stats["rewrites"] += key_ in seen
            seen.add(key_)
            raw[key_] = (key[i].detach().clone(), value[i].detach().clone())
        for i, (r, p_) in enumerate(zip(tok_req.tolist(), pos.tolist())):
            if p_ < int(npt[r]):
                ref0 = first.setdefault((ids[r], p_, li), (key[i].detach().clone(), value[i].detach().clone()))
                if li in prov:   # BF16 rounding of a recompute vs the original prefill (present in every vLLM run)
                    for kv, x in ((0, key[i]), (1, value[i])):
                        drift = ((x.float() - ref0[kv].float()).norm() / ref0[kv].float().norm()).item()
                        e = per.setdefault(f"L{li}_{'KV'[kv]}", dict(rel_err=0.0, raw_drift=0.0))
                        e["raw_drift"] = max(e["raw_drift"], drift)
                        stats["recompute_raw_rel_err"] = max(stats["recompute_raw_rel_err"], drift)
        if li in prov:
            for r in tok_req.unique().tolist():
                rid, P = ids[r], int(npt[r])
                if int(md.seq_lens[r]) - 1 < P:
                    continue
                ps = list(range(P))
                pt = torch.tensor(ps, device=md.block_table.device)
                slots = md.block_table[r, pt // bs].long() * bs + pt % bs
                for kv in (0, 1):
                    got = flat[kv].index_select(0, slots).float()
                    ref = torch.stack([first[(rid, p_, li)][kv] for p_ in ps])
                    q_ = kvq.fake_quant_int(ref, 3, 32).float() if kind != "newq" else ref.float()
                    stats["prov_mismatch_frac"] = max(stats["prov_mismatch_frac"], (got != q_).float().mean().item())
                    err = ((got - q_).norm() / q_.norm()).item()
                    stats["prov_rel_err"] = max(stats["prov_rel_err"], err)
                    e = per.setdefault(f"L{li}_{'KV'[kv]}", dict(rel_err=0.0, raw_drift=0.0))
                    e["rel_err"] = max(e["rel_err"], err)
                stats["prov_checked"] += len(ps)
        if li not in watch:
            return out
        stats["steps"] += 1
        for r in tok_req.unique().tolist():
            rid, P = ids[r], int(npt[r])
            last = int(md.seq_lens[r]) - 1
            branched = last >= P
            stats["branch_events"] += int((pos[tok_req == r] == P).any())
            ps = sorted(set([0, P - 1, P, last] + torch.randint(0, last + 1, (48,)).tolist()) & set(range(last + 1)))
            if branched and int((pos[tok_req == r] == P).any()):
                ps = list(range(last + 1))                       # full check at the branch step
            pt = torch.tensor(ps, device=md.block_table.device)
            slots = md.block_table[r, pt // bs].long() * bs + pt % bs
            for kv in (0, 1):
                got = flat[kv].index_select(0, slots)
                r_ = torch.stack([raw[(rid, p_)][kv] for p_ in ps])
                q_ = kvq.fake_quant_int(r_, 3, 32)
                hist = (pt < P)[:, None, None]
                if kind == "newq":
                    exp = torch.where(hist, r_, q_)
                else:
                    exp_hist = q_ if branched else r_
                    exp = torch.where(hist, exp_hist, q_ if kind == "allt" else r_)
                if not torch.equal(got, exp):
                    bad = (got != exp).flatten(1).any(1).nonzero().flatten().tolist()
                    raise AssertionError((mode, "KV"[kv], rid, "P", P, "last", last, "bad positions",
                                          [ps[b] for b in bad[:8]]))
            stats["checked_positions"] += len(ps)
        return out
    chk._kvq = True
    FlashAttentionImpl.do_kv_cache_update = chk

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=float(
              os.environ.get("CHECK_GPU_MEM", "0.45")), enable_prefix_caching=False, enforce_eager=True, seed=0,
              max_num_batched_tokens=512, enable_chunked_prefill=True, max_num_seqs=8,
              **({"num_gpu_blocks_override": 200} if preempt else {}))
    raw.clear(); seen.clear(); first.clear(); per.clear()
    for k in stats:
        stats[k] = 0
    n_layers = llm.llm_engine.model_config.hf_config.num_hidden_layers
    prov.update({0, 1, n_layers // 2, n_layers - 1})
    kvq.set_runner(llm)
    if split:
        kvq.split_at_branch(llm)
    kvq.log_preemptions(llm)
    toks = prompts(6, 2600)
    lens = [513, 1025, 700, 2049, 1537, 2600]                      # 512k+1 -> one-token prefill remainders
    gen = 160
    if late:   # all prompts fit; decode growth (6 x 1,120 tokens > 3,200-token pool) preempts BRANCHED requests,
        lens, gen = [520, 530, 540, 550, 560, 570], 600   # whose recompute chunk [512, ...) spans the branch
    outs = llm.generate([TokensPrompt(prompt_token_ids=t[:n]) for t, n in zip(toks, lens)],
                        SamplingParams(max_tokens=gen, temperature=0, ignore_eos=True))
    assert all(len(o.outputs[0].token_ids) == gen for o in outs)
    assert stats["branch_events"] >= len(lens), stats
    if preempt:
        assert stats["rewrites"] > 0, ("no recompute happened", stats)
    stats["branch_splits"] = kvq.STATS.get("branch_splits", 0)
    pre = kvq.STATS.get("preemptions", {}).values()
    stats["preemptions"] = sum(v[0] for v in pre)
    stats["post_branch_preemptions"] = sum(v[1] for v in pre)
    # The --late case exists to exercise a recompute that spans the branch; a run that never hit it proves nothing.
    exercised = not late or (stats["post_branch_preemptions"] > 0 and (stats["branch_splits"] > 0 or not split))
    stats["failure_mode_exercised"] = exercised
    # Without recompute the stored history must equal Q(original prefill) exactly. After a recompute, vLLM's own
    # BF16 rounding (different chunking) already moves the raw K; the stored history may not deviate more than that.
    # Per layer and tensor: no recompute -> exact; after a recompute, no larger than that tensor's own raw drift.
    ok = exercised and stats["prov_checked"] > 0 and stats["recompute_raw_rel_err"] <= 0.1 and all(
        e["rel_err"] <= (e["raw_drift"] if stats["rewrites"] else 0.0) for e in per.values())
    stats["per_layer_tensor"] = {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in sorted(per.items())}
    print(json.dumps({"mode": mode, "check": "online", "model": model, "preempt": preempt, "split": split, "late": late,
                      "provenance": "PASS" if ok else "FAIL", **stats}), flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["readback", "graph", "online"])
    ap.add_argument("--mode", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--preempt", action="store_true")
    ap.add_argument("--no-split", action="store_true", help="disable kvq.split_at_branch (demonstrates the failure)")
    ap.add_argument("--late", action="store_true", help="force preemption after the branch (with --preempt)")
    a = ap.parse_args()
    if a.check == "online":
        online(a.mode, a.model, a.preempt, split=not a.no_split, late=a.late)
    else:
        (readback if a.check == "readback" else graph)(a.mode)
