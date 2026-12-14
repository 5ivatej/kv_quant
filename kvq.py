"""Simulated (fake) KV-cache quantization helpers.

INT-b: asymmetric, per-token, per-kv-head, group-wise (group along head_dim), round-to-nearest.
Applied to post-RoPE K and to V *before* they are written to the cache, so every later
attention read (including the current step) sees quantize->dequantize values, exactly as a
real INT4 KV kernel would.
"""
import torch


def fake_quant_int(x: torch.Tensor, bits: int = 4, group: int = 32) -> torch.Tensor:
    if x.numel() == 0:
        return x
    shp = x.shape
    d = shp[-1]
    g = group if (group and d % group == 0) else d
    xf = x.float().reshape(*shp[:-1], d // g, g)
    mn = xf.amin(-1, keepdim=True)
    mx = xf.amax(-1, keepdim=True)
    qmax = (1 << bits) - 1
    scale = ((mx - mn) / qmax).clamp_min(1e-8)
    q = torch.round((xf - mn) / scale).clamp_(0, qmax)
    return (q * scale + mn).reshape(shp).to(x.dtype)


def fake_quant_fp8(x: torch.Tensor) -> torch.Tensor:
    # e4m3 with unit scale (what vLLM uses for fp8 KV when no calibrated scales are provided)
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).to(x.dtype)


def parse_mode(mode: str):
    """'bf16' | 'fp8' | 'int4' | 'int4_g128' | 'int3_g32' ... -> (kind, bits, group)"""
    if mode in ("bf16", "auto"):
        return ("none", None, None)
    if mode.startswith("fp8"):
        return ("fp8", 8, None)
    if mode.startswith("int"):
        parts = mode.split("_")
        bits = int(parts[0][3:])
        gp = [p for p in parts[1:] if p.startswith("g")]
        group = int(gp[0][1:]) if gp else 32
        return ("int", bits, group)
    raise ValueError(mode)


def parse_skip(mode: str):
    """'int3_skip0' / 'int3_g32_skip0-1' -> {0} / {0, 1}: layers whose KV stays in BF16."""
    for p in mode.split("_")[1:]:
        if p.startswith("skip"):
            return {int(i) for i in p[4:].split("-") if i}
    return set()


def _layer_idx(layer):
    import re
    m = re.search(r"layers\.(\d+)\.", getattr(layer, "layer_name", "") or "")
    return int(m.group(1)) if m else -1


def make_quantizer(mode: str):
    kind, bits, group = parse_mode(mode)
    if kind == "none":
        return None
    if kind == "fp8":
        return fake_quant_fp8
    return lambda x: fake_quant_int(x, bits, group)


def patch_vllm(mode: str):
    """Monkeypatch vLLM attention backends so new K/V are fake-quantized before caching."""
    qfn = make_quantizer(mode)
    skip = parse_skip(mode)
    if qfn is None or mode.startswith("fp8"):
        return  # bf16 -> nothing; fp8 -> use vLLM's native fp8 kv cache instead
    import importlib
    patched = []
    for modname, clsname in [
        ("vllm.v1.attention.backends.flash_attn", "FlashAttentionImpl"),
        ("vllm.v1.attention.backends.flashinfer", "FlashInferImpl"),
        ("vllm.v1.attention.backends.triton_attn", "TritonAttentionImpl"),
    ]:
        try:
            cls = getattr(importlib.import_module(modname), clsname)
        except Exception:
            continue
        # Prefer the dedicated cache-write hook (attention then reads K/V back from the cache);
        # fall back to forward() only for backends that write the cache inside forward.
        meths = ["do_kv_cache_update"] if hasattr(cls, "do_kv_cache_update") else ["forward"]
        for meth in meths:
            orig = getattr(cls, meth)
            if getattr(orig, "_kvq", False):
                continue

            if meth == "forward":
                def fwd(self, layer, query, key, value, *a, __orig=orig, **kw):
                    if key is not None and _layer_idx(layer) not in skip:
                        key = qfn(key)
                        value = qfn(value)
                    return __orig(self, layer, query, key, value, *a, **kw)
            else:
                def fwd(self, layer, key, value, *a, __orig=orig, **kw):
                    if _layer_idx(layer) in skip:
                        return __orig(self, layer, key, value, *a, **kw)
                    return __orig(self, layer, qfn(key), qfn(value), *a, **kw)
            fwd._kvq = True
            setattr(cls, meth, fwd)
            patched.append(f"{clsname}.{meth}")
    print(f"[kvq] mode={mode} skip_layers={sorted(skip)} patched: {patched}", flush=True)
    return patched
