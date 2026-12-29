"""Simulated (fake) KV-cache quantization helpers.

INT-b: asymmetric, per-token, per-kv-head, group-wise (group along head_dim), round-to-nearest.
Applied to post-RoPE K and to V *before* they are written to the cache, so every later
attention read (including the current step) sees quantize->dequantize values, exactly as a
real INT4 KV kernel would.
"""
import re
from dataclasses import dataclass

import torch


def fake_quant_int(x: torch.Tensor, bits: int = 4, group: int = 32,
                   preserve: torch.Tensor | None = None) -> torch.Tensor:
    """Simulate min/max quantization; optionally omit exact sidecar channels from the range fit."""
    if x.numel() == 0:
        return x
    shp = x.shape
    d = shp[-1]
    g = group if (group and d % group == 0) else d
    xf = x.float().reshape(*shp[:-1], d // g, g)
    if preserve is None:
        mn, mx = xf.amin(-1, keepdim=True), xf.amax(-1, keepdim=True)
    else:
        fixed = preserve.expand(shp).reshape_as(xf)
        all_fixed = fixed.all(-1, keepdim=True)
        mn = xf.masked_fill(fixed, float("inf")).amin(-1, keepdim=True).masked_fill(all_fixed, 0)
        mx = xf.masked_fill(fixed, -float("inf")).amax(-1, keepdim=True).masked_fill(all_fixed, 0)
    qmax = (1 << bits) - 1
    scale = ((mx - mn) / qmax).clamp_min(1e-8)
    q = torch.round((xf - mn) / scale).clamp_(0, qmax)
    restored = (q * scale + mn).reshape(shp).to(x.dtype)
    return torch.where(preserve, x, restored) if preserve is not None else restored


def fake_quant_fp8(x: torch.Tensor) -> torch.Tensor:
    # e4m3 with unit scale (what vLLM uses for fp8 KV when no calibrated scales are provided)
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).to(x.dtype)


def parse_mode(mode: str):
    """Return the underlying quantizer. Layer selection is handled by CachePolicy."""
    if mode in ("bf16", "auto"):
        return ("none", None, None)
    if mode in ("fp8", "fp8_sim"):
        return ("fp8", 8, None)
    spec = re.fullmatch(r"int([2-8])(?:_g([1-9]\d*))?(?:_(?:skip|only)[kv]?\d+(?:-\d+)*|_kivi|_sinkk|_newq|_histq|_histt|_allt)?", mode)
    if spec:
        bits, group = spec.groups()
        return ("int", int(bits), int(group or 32))
    raise ValueError(mode)


def parse_skip(mode: str):
    """'int3_skip0' / 'int3_g32_skip0-1' -> {0} / {0, 1}: layers whose KV stays in BF16."""
    spec = re.search(r"_skip(\d+(?:-\d+)*)$", mode)
    return set(map(int, spec[1].split("-"))) if spec else set()


@dataclass(frozen=True)
class CachePolicy:
    enabled: bool
    action: str = ""
    tensor: str = ""
    layers: frozenset = frozenset()

    def quantized(self, layer_idx):
        """Return (quantize K, quantize V) for a decoder layer."""
        if not self.enabled:
            return False, False
        if not self.layers:
            return True, True
        if layer_idx < 0:
            raise ValueError("Cannot apply a targeted KV policy without a decoder layer index")
        if self.action == "skip":
            if layer_idx in self.layers:
                return self.tensor == "v", self.tensor == "k"
            return True, True
        if layer_idx in self.layers:
            return self.tensor != "v", self.tensor != "k"
        return False, False


def cache_policy(mode):
    kind, _, _ = parse_mode(mode)
    spec = re.search(r"_(skip|only)([kv]?)(\d+(?:-\d+)*)$", mode)
    if spec is None:
        return CachePolicy(kind != "none")
    action, tensor, layers = spec.groups()
    return CachePolicy(True, action, tensor, frozenset(map(int, layers.split("-"))))


def _layer_idx(layer):
    m = re.search(r"layers\.(\d+)\.", getattr(layer, "layer_name", "") or "")
    return int(m.group(1)) if m else -1


def make_quantizer(mode: str):
    kind, bits, group = parse_mode(mode)
    if kind == "none":
        return None
    if kind == "fp8":
        return fake_quant_fp8
    return lambda x: fake_quant_int(x, bits, group)


def quantize_kv(policy, quantize, layer_idx, key, value):
    quantize_key, quantize_value = policy.quantized(layer_idx)
    if quantize_key and key is not None:
        key = quantize(key)
    if quantize_value and value is not None:
        value = quantize(value)
    return key, value


# ------------------------------------------------------------------------------------------
# Review follow-ups (FLASH_ATTN only):
#   int<b>_kivi  : KIVI-style. Keys per-CHANNEL over 32-token groups = one paged-cache block (run with
#                  block_size=32), quantized in place when the block fills; the incomplete block is a
#                  BF16 residual (<32 tokens). Values per-token g32 as in the main sweep. Same +1 bit of
#                  FP16 scale/zero overhead per element as per-token g32.
#   int<b>_sinkk : main-sweep per-token INT-b everywhere, except the KEYS of sequence position 0
#                  (the attention-sink token) in every layer, which stay BF16.
# Full CUDA graphs are only captured for pure-decode batches (vLLM splits the cache-update op out of
# piecewise graphs), so both hooks use shape-static tensor ops on the decode path.
#   int<b>_newq  : prompt tokens (for landmark runs: prompt + saved BF16 prefix) keep BF16 K/V; tokens
#                  generated in this run are INT-b.  int<b>_histq: the reverse.  "Prompt" is taken from
#                  vLLM's per-request num_prompt_tokens, so recomputation after preemption is labelled correctly.
STATS = {}  # counters for verification: kivi_blocks, sink_tokens, hist_tokens
RUNNER = None  # vLLM GPUModelRunner (in-process), set by set_runner(llm) for newq/histq


def set_runner(llm):
    global RUNNER
    RUNNER = llm.llm_engine.model_executor.driver_worker.worker.model_runner


def split_at_branch(llm):
    """Never schedule a chunk that contains both history positions (< num_prompt_tokens) and the branch position.

    histt/allt transcode the history in place when the step containing position P = num_prompt_tokens writes
    its K/V. On the first pass P is always a decode step after the prefill. After preemption, however, vLLM
    recomputes the whole request with chunked prefill, and a chunk spanning P would let the history queries in
    that chunk attend to already-transcoded history, changing the deeper-layer K/V of those history positions.
    vLLM's scheduler calls _mamba_block_aligned_split on every chunk when this flag is set; we reuse that hook to
    cap such a chunk at P, so recomputed history is again BF16 before the next step writes P and transcodes."""
    sched = llm.llm_engine.engine_core.engine_core.scheduler
    assert not sched.need_mamba_block_aligned_split, "model already needs mamba alignment"

    def split(request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0):
        c = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
        P = request.num_prompt_tokens
        if c < P < c + num_new_tokens:
            STATS["branch_splits"] = STATS.get("branch_splits", 0) + 1
            return P - c
        return num_new_tokens

    sched._mamba_block_aligned_split = split
    sched.need_mamba_block_aligned_split = True


def log_preemptions(llm):
    """Count preemptions per request: STATS["preemptions"][request_id] = [total, after_branch].

    "After branch" means the request had already computed past its prompt (prompt + saved prefix), i.e. the
    recompute will cross the branch position; these are the events kvq.split_at_branch guards."""
    sched = llm.llm_engine.engine_core.engine_core.scheduler
    counts = STATS.setdefault("preemptions", {})
    original = sched._preempt_request

    def preempt(request, timestamp):
        c = counts.setdefault(request.request_id, [0, 0])
        c[0] += 1
        c[1] += int(request.num_computed_tokens > request.num_prompt_tokens)
        return original(request, timestamp)

    sched._preempt_request = preempt


def _step_tokens(layer):
    """(metadata, token->request index, token positions, per-request prompt length) for this step's tokens,
    or None during graph capture / before the runner is registered / on the profiling dummy run."""
    if torch.cuda.is_current_stream_capturing() or RUNNER is None:
        return None
    from vllm.forward_context import get_forward_context
    md = get_forward_context().attn_metadata
    if isinstance(md, dict):
        md = md.get(layer.layer_name)
    if md is None:
        return None
    nr = md.seq_lens.shape[0]
    dev = md.seq_lens.device
    qsl = md.query_start_loc[: nr + 1].long()
    qlen = qsl[1:] - qsl[:-1]
    start = md.seq_lens.long() - qlen
    npt = torch.as_tensor(RUNNER.input_batch.num_prompt_tokens[:nr], device=dev).long()
    tok_req = torch.repeat_interleave(torch.arange(nr, device=dev), qlen)
    pos = start[tok_req] + torch.arange(tok_req.numel(), device=dev) - qsl[:-1][tok_req]
    return md, tok_req, pos, npt


def _transcode_history(md, tok_req, pos, npt, kv_cache, bits, group):
    """For every request whose branch token (position == prompt length) is written in this step, quantize
    its whole history (positions < prompt length; BF16 until now) in place, K and V, in this layer's cache.
    Runs after the step's own write and before this layer's attention reads the cache."""
    hit = tok_req[pos == npt[tok_req]].unique()
    if hit.numel() == 0:
        return
    bt = md.block_table
    flat = kv_cache.view(2, -1, *kv_cache.shape[3:])   # [2, num_blocks*block_size, H, D]; .view raises if not a view
    bs = kv_cache.shape[2]
    for r in hit.tolist():
        n = int(npt[r])
        p = torch.arange(n, device=bt.device)
        slots = bt[r, p // bs].long() * bs + p % bs
        for kv in (0, 1):
            flat[kv].index_copy_(0, slots, fake_quant_int(flat[kv].index_select(0, slots), bits, group))
        if "transcoded_tokens" in STATS:
            STATS["transcoded_tokens"] += n


def _history_mask(layer, n_tokens):
    """Bool mask over this step's tokens: position < request's prompt length. None while capturing
    (pure decode, never history) or before the runner is registered (profiling)."""
    if torch.cuda.is_current_stream_capturing() or RUNNER is None:
        return None
    from vllm.forward_context import get_forward_context
    md = get_forward_context().attn_metadata
    if isinstance(md, dict):
        md = md.get(layer.layer_name)
    if md is None:
        return None
    nr = md.seq_lens.shape[0]
    dev = md.seq_lens.device
    qsl = md.query_start_loc[: nr + 1].long()
    qlen = qsl[1:] - qsl[:-1]
    start = md.seq_lens.long() - qlen
    npt = torch.as_tensor(RUNNER.input_batch.num_prompt_tokens[:nr], device=dev).long()
    tok_req = torch.repeat_interleave(torch.arange(nr, device=dev), qlen)
    pos = start[tok_req] + torch.arange(tok_req.numel(), device=dev) - qsl[:-1][tok_req]
    mask = torch.zeros(n_tokens, dtype=torch.bool, device=dev)
    mask[: tok_req.numel()] = pos < npt[tok_req]
    return mask


def special_mode(mode):
    m = re.fullmatch(r"int[2-8](?:_g\d+)?_(kivi|sinkk|newq|histq|histt|allt)", mode)
    return m[1] if m else None


def _kivi_finalize_blocks(kv_cache, slot_mapping, bits):
    kc = kv_cache.unbind(0)[0]                      # [num_blocks, block_size, H, D], view
    bs = kc.shape[1]
    s = slot_mapping.long()
    done = (s >= 0) & (s % bs == bs - 1)            # this write completed a block
    if torch.cuda.is_current_stream_capturing():
        blk = torch.where(done, s // bs, torch.zeros_like(s))   # others -> null block 0 (never used)
    else:
        blk = (s[done] // bs)
        if blk.numel() == 0:
            return
    grp = kc[blk].float()                           # [n, bs, H, D]
    mn = grp.amin(1, keepdim=True); mx = grp.amax(1, keepdim=True)
    qmax = (1 << bits) - 1
    scale = ((mx - mn) / qmax).clamp_min(1e-8)
    q = (torch.round((grp - mn) / scale).clamp_(0, qmax) * scale + mn).to(kc.dtype)
    kc.index_copy_(0, blk, q)
    if "kivi_blocks" in STATS:
        STATS["kivi_blocks"] += done.sum()


def _sink_positions(layer, n_tokens):
    """Token indices (into this step's key tensor) at sequence position 0; None during graph capture."""
    if torch.cuda.is_current_stream_capturing():
        return None                                  # pure decode: never position 0
    from vllm.forward_context import get_forward_context
    md = get_forward_context().attn_metadata
    if isinstance(md, dict):
        md = md.get(layer.layer_name)
    if md is None:
        return None                                  # profiling/dummy run (no requests)
    nr = md.seq_lens.shape[0]
    qsl = md.query_start_loc[: nr + 1].long()
    qlen = qsl[1:] - qsl[:-1]
    first = (md.seq_lens.long() - qlen == 0) & (qlen > 0)
    idx = qsl[:-1][first]
    return idx[idx < n_tokens]


def _patch_special(kind, mode):
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    _, bits, group = parse_mode(mode)
    qfn = make_quantizer(mode)
    original = FlashAttentionImpl.do_kv_cache_update
    if getattr(original, "_kvq", False):
        raise RuntimeError("KV cache hooks are already patched; use a fresh process for each arm")
    if kind == "kivi":
        if group != 32:
            raise ValueError("kivi mode assumes g32 values")

        def wrapped(self, layer, key, value, kv_cache, slot_mapping, *args, **kwargs):
            out = original(self, layer, key, qfn(value), kv_cache, slot_mapping, *args, **kwargs)
            if key is not None:
                _kivi_finalize_blocks(kv_cache, slot_mapping, bits)
            return out
    elif kind in ("newq", "histq"):
        def wrapped(self, layer, key, value, kv_cache, slot_mapping, *args, **kwargs):
            if key is None:
                return original(self, layer, key, value, kv_cache, slot_mapping, *args, **kwargs)
            hist = _history_mask(layer, key.shape[0])
            if hist is None:            # decode under graph capture / profiling: all tokens are "new"
                if kind == "histq":
                    return original(self, layer, key, value, kv_cache, slot_mapping, *args, **kwargs)
                return original(self, layer, qfn(key), qfn(value), kv_cache, slot_mapping, *args, **kwargs)
            q = hist if kind == "histq" else ~hist
            m = q[:, None, None]
            k2 = torch.where(m, qfn(key), key); v2 = torch.where(m, qfn(value), value)
            if "hist_tokens" in STATS:
                STATS["hist_tokens"] += int(hist.sum())
            return original(self, layer, k2, v2, kv_cache, slot_mapping, *args, **kwargs)
    elif kind in ("histt", "allt"):
        # Transcoded history: the prompt (+ saved prefix) is prefilled with exact BF16 K/V (BF16 reads
        # throughout prefill), then quantized in place when the request's first generated token is written.
        # New writes: BF16 (histt) or INT-b (allt). Requires eager execution and no prefix caching.
        def wrapped(self, layer, key, value, kv_cache, slot_mapping, *args, **kwargs):
            if key is None:
                return original(self, layer, key, value, kv_cache, slot_mapping, *args, **kwargs)
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"{mode} requires enforce_eager=True")
            st = _step_tokens(layer)
            if st is None:                                  # profiling dummy run
                return original(self, layer, key, value, kv_cache, slot_mapping, *args, **kwargs)
            md, tok_req, pos, npt = st
            k2, v2 = key, value
            if kind == "allt":
                n = tok_req.numel()
                new = torch.zeros(key.shape[0], dtype=torch.bool, device=key.device)
                new[:n] = pos >= npt[tok_req]
                m = new[:, None, None]
                k2 = torch.where(m, qfn(key), key); v2 = torch.where(m, qfn(value), value)
            out = original(self, layer, k2, v2, kv_cache, slot_mapping, *args, **kwargs)
            _transcode_history(md, tok_req, pos, npt, kv_cache, bits, group)
            return out
    else:
        def wrapped(self, layer, key, value, kv_cache, slot_mapping, *args, **kwargs):
            if key is None:
                return original(self, layer, key, value, kv_cache, slot_mapping, *args, **kwargs)
            kq = qfn(key)
            idx = _sink_positions(layer, key.shape[0])
            if idx is not None and idx.numel():
                kq[idx] = key[idx]
                if "sink_tokens" in STATS:
                    STATS["sink_tokens"] += idx.numel()
            return original(self, layer, kq, qfn(value), kv_cache, slot_mapping, *args, **kwargs)
    wrapped._kvq = True
    FlashAttentionImpl.do_kv_cache_update = wrapped
    print(f"[kvq] mode={mode} special={kind} patched: ['FlashAttentionImpl.do_kv_cache_update']", flush=True)
    return ["FlashAttentionImpl.do_kv_cache_update"]


def patch_vllm(mode: str, required_backend=None):
    """Monkeypatch vLLM attention backends so new K/V are fake-quantized before caching."""
    kind = special_mode(mode)
    if kind is not None:
        if required_backend not in (None, "FLASH_ATTN"):
            raise ValueError(f"{mode} is implemented for FLASH_ATTN only")
        return _patch_special(kind, mode)
    qfn = make_quantizer(mode)
    policy = cache_policy(mode)
    if qfn is None or mode == "fp8":
        return  # bf16 -> nothing; fp8 -> use vLLM's native fp8 kv cache instead
    import importlib
    patched = []
    backends = {
        "FLASH_ATTN": ("flash_attn", "FlashAttentionImpl"),
        "FLASHINFER": ("flashinfer", "FlashInferImpl"),
        "TRITON_ATTN": ("triton_attn", "TritonAttentionImpl"),
    }
    for backend, (module_name, clsname) in backends.items():
        if required_backend is not None and backend != required_backend:
            continue
        try:
            cls = getattr(importlib.import_module(f"vllm.v1.attention.backends.{module_name}"), clsname)
        except (ImportError, AttributeError):
            if required_backend == backend:
                raise
            continue
        method = "do_kv_cache_update" if hasattr(cls, "do_kv_cache_update") else "forward"
        original = getattr(cls, method)
        if getattr(original, "_kvq", False):
            raise RuntimeError("KV cache hooks are already patched; use a fresh process for each arm")

        if method == "forward":
            def wrapped(self, layer, query, key, value, *args, _original=original, **kwargs):
                key, value = quantize_kv(policy, qfn, _layer_idx(layer), key, value)
                return _original(self, layer, query, key, value, *args, **kwargs)
        else:
            def wrapped(self, layer, key, value, *args, _original=original, **kwargs):
                key, value = quantize_kv(policy, qfn, _layer_idx(layer), key, value)
                return _original(self, layer, key, value, *args, **kwargs)
        wrapped._kvq = True
        setattr(cls, method, wrapped)
        patched.append(f"{clsname}.{method}")
    if not patched:
        raise RuntimeError(f"No KV cache hook was patched for {mode} (backend={required_backend})")
    print(f"[kvq] mode={mode} patched: {patched}", flush=True)
    return patched
