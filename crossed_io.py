"""Locate and validate one crossed history x new-write run (8 arms = 2 branch points x 4 caches).

All eight arms must come from the same run and contain exactly the requests of the prefix bank, once each: identical generation config (except mode and prefix_len), each config's
mode/prefix_len matching its file, a single model revision and vLLM version in the records, and a prefix bank whose
sha256 equals the prefix_source_sha256 recorded by every arm. With require_guard=True (guarded reruns), every arm
must also have been generated with the recompute guard (split_at_branch for INT3-history arms) and preemption logging.
"""
import hashlib, json, os
from trace_io import read_jsonl

ARCHIVED = "runs/followup/review/crossed"
LENS = (4096, 12288)
ARMS = ["bf16", "int3_newq", "int3_histt", "int3_allt"]
VARYING = {"mode", "prefix_len", "out", "split_at_branch"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve(run_dir=ARCHIVED, prefix=None, require_guard=False):
    """Return (run_dir, prefix_bank_path) after validating the run; raise ValueError on any mismatch."""
    cfgs = {}
    for L in LENS:
        for m in ARMS:
            base = f"{run_dir}/{L}/{m}"
            if not os.path.exists(base + ".jsonl.gz") or not os.path.exists(base + ".config.json"):
                raise ValueError(f"missing arm {base}(.jsonl.gz/.config.json)")
            c = json.load(open(base + ".config.json"))
            if c.get("mode") != m or c.get("prefix_len") != L:
                raise ValueError(f"{base}: config mode/prefix_len {c.get('mode')}/{c.get('prefix_len')} != {m}/{L}")
            cfgs[(L, m)] = c
    ref = {k: v for k, v in cfgs[(LENS[0], ARMS[0])].items() if k not in VARYING}
    for key, c in cfgs.items():
        other = {k: v for k, v in c.items() if k not in VARYING}
        if other != ref:
            diff = sorted(k for k in set(ref) | set(other) if ref.get(k) != other.get(k))
            raise ValueError(f"arm {key} does not match the run's config in {diff}; arms come from different runs")
    if require_guard:
        for (L, m), c in cfgs.items():
            if not c.get("log_preemptions") or (m in ("int3_histt", "int3_allt") and not c.get("split_at_branch")):
                raise ValueError(f"arm {(L, m)} was not generated with the recompute guard and preemption logging")
    if prefix is None:
        prefix = f"{run_dir}/prefix_common.jsonl.gz"
        if not os.path.exists(prefix):
            prefix = f"{ARCHIVED}/prefix_common.jsonl.gz"
    if sha256(prefix) != ref.get("prefix_source_sha256"):
        raise ValueError(f"prefix bank {prefix} does not match the run's prefix_source_sha256")
    bank = [(r["id"], r["sample"]) for r in read_jsonl(prefix)]
    if len(set(bank)) != len(bank):
        raise ValueError(f"prefix bank {prefix} has duplicate requests")
    bank = set(bank)
    seen = set()
    for L in LENS:
        for m in ARMS:
            keys = []
            for r in read_jsonl(f"{run_dir}/{L}/{m}.jsonl.gz"):
                keys.append((r["id"], r["sample"]))
                seen.add((r["model"], r["revision"], r["vllm_version"], r["mode"] == m, r["prefix_tokens"] == L))
            if len(keys) != len(set(keys)) or set(keys) != bank:
                raise ValueError(f"arm ({L}, {m}) has {len(set(keys))} unique of {len(keys)} records; expected exactly "
                                 f"the {len(bank)} requests of the prefix bank (missing {len(bank - set(keys))}, "
                                 f"extra {len(set(keys) - bank)})")
    if len(seen) != 1 or not all(next(iter(seen))[3:]):
        raise ValueError(f"records disagree on model/revision/vLLM version or mode/prefix: {sorted(seen)}")
    return run_dir, prefix


def add_args(ap):
    ap.add_argument("--crossed_dir", default=ARCHIVED, help="crossed run directory (default: archived runs)")
    ap.add_argument("--crossed_prefix", default=None, help="prefix bank (default: <dir>/prefix_common or archived)")
    ap.add_argument("--require_guard", action="store_true", help="require guarded, preemption-logged arms")
