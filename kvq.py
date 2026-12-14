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
    spec = re.fullmatch(r"int([2-8])(?:_g([1-9]\d*))?(?:_(?:skip|only)[kv]?\d+(?:-\d+)*)?", mode)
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


def patch_vllm(mode: str, required_backend=None):
    """Monkeypatch vLLM attention backends so new K/V are fake-quantized before caching."""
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
