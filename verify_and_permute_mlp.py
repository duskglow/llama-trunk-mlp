#!/usr/bin/env python3
"""Validate offline MLP neuron permutation and non-uniform prefix slicing.

Given neuron importance statistics from `profile_mlp_trunks.py`
(`mlp_profile_stats.npz`), this script:
  1. Loads the causal LM (default: Qwen/Qwen2.5-7B) in eval / no_grad mode.
  2. Permutes each layer's MLP weights (`gate_proj`, `up_proj`, `down_proj`)
     in descending order of `global__weighted_contrib` (hottest neurons first).
  3. Verifies pre-slicing mathematical equivalence against the unpermuted model
     (max abs logit diff and mean KL divergence), failing loudly on drift.
  4. Evaluates non-uniform prefix-slicing schedules (aligned to GGUF K-quant
     super-blocks, default 256) via non-destructive forward pre-hooks across
     4 domain buckets (`english_prose`, `code`, `structured`, `japanese`),
     reporting theoretical MLP bandwidth savings, per-bucket perplexity, and
     mean KL divergence vs baseline.
  5. Optionally exports the un-sliced permuted HF checkpoint + tokenizer and a
     `trunk_schedule.json` ready for `llama.cpp`'s `convert_hf_to_gguf.py`.

Dependencies: torch, transformers, numpy (plus Python stdlib).

Examples:
    # Standard validation on Qwen2.5-7B with profile stats from profile_mlp_trunks.py:
    python verify_and_permute_mlp.py --stats mlp_profile_stats.npz

    # Custom block alignment and export un-sliced permuted checkpoint + schedule:
    python verify_and_permute_mlp.py \\
        --model Qwen/Qwen2.5-7B \\
        --stats mlp_profile_stats.npz \\
        --block-align 256 \\
        --export-dir ./qwen2.5-7b-permuted \\
        --export-schedule bookends_conservative

    # Evaluate on custom held-out .txt / .jsonl buckets:
    python verify_and_permute_mlp.py \\
        --stats mlp_profile_stats.npz \\
        --bucket english_prose=eval/en.jsonl \\
        --bucket code=eval/code.jsonl \\
        --bucket structured=eval/struct.txt \\
        --bucket japanese=eval/ja.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


FALLBACK_JSONL_FIELDS: Tuple[str, ...] = ("text", "content", "code", "prompt", "input", "body")

# Built-in U-shaped prefix-slicing schedules.
# Each schedule maps (early_bookend L0-L2, inner_bookend L3-L5 & last 2 layers, middle layers)
# to retention fractions in (0, 1].
DEFAULT_SCHEDULE_SPECS: Dict[str, Dict[str, float]] = {
    "baseline": {"early": 1.00, "shoulder": 1.00, "middle": 1.00},
    "bookends_conservative": {"early": 0.75, "shoulder": 0.85, "middle": 1.00},
    "bookends_aggressive": {"early": 0.50, "shoulder": 0.75, "middle": 1.00},
    "bookends_plus_mid75": {"early": 0.50, "shoulder": 0.75, "middle": 0.75},
}


# ---------------------------------------------------------------------------
# Held-out 4-bucket evaluation corpus (distinct from profile_mlp_trunks.py)
# ---------------------------------------------------------------------------

def build_heldout_eval_buckets() -> Dict[str, List[str]]:
    """Return 4 held-out domain buckets (8 samples each) for slicing evaluation."""
    english_prose = [
        (
            "Archival cartographers rely on subtle paper watermarks and copperplate wear "
            "patterns to determine which decade a coastal chart was printed. Even when a "
            "publisher reused an engraved plate for thirty years, newly charted sandbars "
            "and harbor lighthouses leave unmistakable edits in the margin."
        ),
        (
            "When an orchestra tunes before a performance, the oboe provides a steady "
            "reference pitch because its double reed holds a narrow, piercing timbre that "
            "carries cleanly across strings and brass alike without wandering sharp as "
            "the hall warms up."
        ),
        (
            "Most alpine huts along the high traverse open only from late June through "
            "mid-September, once avalanche crews clear the supply cableways and meltwater "
            "springs begin flowing reliably into the cisterns."
        ),
        (
            "I left my raincoat on the commuter bus again, which would not have mattered "
            "except that the forecast suddenly shifted from scattered clouds to a steady "
            "downpour five minutes before we reached downtown."
        ),
        (
            "Economists studying municipal transit often observe that predictable five-minute "
            "headways attract far more discretionary riders than faster express routes whose "
            "arrival times swing unpredictably during rush hour."
        ),
        (
            "Glassblowers anneal finished vessels inside a controlled kiln for several hours "
            "so internal thermal stresses relax gradually. Skipping the cooling ramp leaves "
            "a goblet that looks flawless on the shelf yet shatters at the lightest tap."
        ),
        (
            "Before we finalize the quarterly hiring plan, let us verify whether the lab "
            "renovation schedule will delay bench access for the new hardware engineers "
            "starting in October."
        ),
        (
            "Tidal marshes quietly absorb storm surge energy that would otherwise batter "
            "concrete seawalls, while their dense root networks trap suspended silt and "
            "rebuild shoreline elevation year after year."
        ),
    ]

    code = [
        (
            "from typing import Iterator, Sequence, TypeVar\n\n"
            "T = TypeVar('T')\n\n"
            "def batched(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:\n"
            "    if size <= 0:\n"
            "        raise ValueError('batch size must be positive')\n"
            "    for idx in range(0, len(items), size):\n"
            "        yield items[idx : idx + size]\n"
        ),
        (
            "def topological_sort(adj: dict[str, list[str]]) -> list[str]:\n"
            "    indeg = {u: 0 for u in adj}\n"
            "    for u, nbrs in adj.items():\n"
            "        for v in nbrs:\n"
            "            indeg[v] = indeg.get(v, 0) + 1\n"
            "    queue = [u for u, d in indeg.items() if d == 0]\n"
            "    order: list[str] = []\n"
            "    while queue:\n"
            "        node = queue.pop()\n"
            "        order.append(node)\n"
            "        for nxt in adj.get(node, []):\n"
            "            indeg[nxt] -= 1\n"
            "            if indeg[nxt] == 0:\n"
            "                queue.append(nxt)\n"
            "    if len(order) != len(indeg):\n"
            "        raise ValueError('graph contains a cycle')\n"
            "    return order\n"
        ),
        (
            "pub fn lower_bound<T: Ord>(slice: &[T], target: &T) -> usize {\n"
            "    let (mut lo, mut hi) = (0usize, slice.len());\n"
            "    while lo < hi {\n"
            "        let mid = lo + (hi - lo) / 2;\n"
            "        if &slice[mid] < target {\n"
            "            lo = mid + 1;\n"
            "        } else {\n"
            "            hi = mid;\n"
            "        }\n"
            "    }\n"
            "    lo\n"
            "}\n"
        ),
        (
            "#[derive(Debug, Default)]\n"
            "pub struct PrefixSum {\n"
            "    acc: Vec<i64>,\n"
            "}\n\n"
            "impl PrefixSum {\n"
            "    pub fn from_slice(nums: &[i64]) -> Self {\n"
            "        let mut acc = Vec::with_capacity(nums.len() + 1);\n"
            "        acc.push(0);\n"
            "        for &x in nums {\n"
            "            acc.push(acc.last().copied().unwrap_or(0) + x);\n"
            "        }\n"
            "        Self { acc }\n"
            "    }\n\n"
            "    pub fn range_sum(&self, l: usize, r: usize) -> i64 {\n"
            "        self.acc[r] - self.acc[l]\n"
            "    }\n"
            "}\n"
        ),
        (
            "#include <stddef.h>\n"
            "#include <stdint.h>\n\n"
            "uint32_t crc32_update(uint32_t crc, const uint8_t *buf, size_t len) {\n"
            "    crc = ~crc;\n"
            "    for (size_t i = 0; i < len; ++i) {\n"
            "        crc ^= buf[i];\n"
            "        for (int b = 0; b < 8; ++b) {\n"
            "            uint32_t mask = -(crc & 1u);\n"
            "            crc = (crc >> 1) ^ (0xEDB88320u & mask);\n"
            "        }\n"
            "    }\n"
            "    return ~crc;\n"
            "}\n"
        ),
        (
            "#include <stddef.h>\n\n"
            "void matvec_f32(float *y, const float *a, const float *x, size_t rows, size_t cols) {\n"
            "    for (size_t r = 0; r < rows; ++r) {\n"
            "        float sum = 0.0f;\n"
            "        const float *row = a + r * cols;\n"
            "        for (size_t c = 0; c < cols; ++c) {\n"
            "            sum += row[c] * x[c];\n"
            "        }\n"
            "        y[r] = sum;\n"
            "    }\n"
            "}\n"
        ),
        (
            "import math\n\n"
            "def kl_divergence(p: list[float], q: list[float], eps: float = 1e-12) -> float:\n"
            "    total = 0.0\n"
            "    for pi, qi in zip(p, q):\n"
            "        if pi > 0.0:\n"
            "            total += pi * math.log(pi / max(qi, eps))\n"
            "    return total\n"
        ),
        (
            "pub fn snap_to_multiple(value: usize, block: usize, max_val: usize) -> usize {\n"
            "    if block == 0 {\n"
            "        return value.min(max_val);\n"
            "    }\n"
            "    let snapped = ((value + block / 2) / block) * block;\n"
            "    snapped.clamp(block.min(max_val), max_val)\n"
            "}\n"
        ),
    ]

    structured = [
        (
            '{\n'
            '  "artifact": "qwen2.5-7b-q4_k_m.gguf",\n'
            '  "quantization": {"scheme": "Q4_K_M", "super_block_size": 256, "bytes_per_block": 144},\n'
            '  "eval": {"perplexity": 6.42, "tokens_per_sec": 78.4, "vram_mb": 5120}\n'
            '}'
        ),
        (
            '{\n'
            '  "job_id": "eval_20261223_04",\n'
            '  "status": "completed",\n'
            '  "schedule": "bookends_conservative",\n'
            '  "layers": [\n'
            '    {"range": "0-2", "keep_ratio": 0.75, "aligned_k": 14336},\n'
            '    {"range": "3-5", "keep_ratio": 0.85, "aligned_k": 16128},\n'
            '    {"range": "6-25", "keep_ratio": 1.00, "aligned_k": 18944},\n'
            '    {"range": "26-27", "keep_ratio": 0.85, "aligned_k": 16128}\n'
            '  ]\n'
            '}'
        ),
        (
            "runtime:\n"
            "  engine: llama-server\n"
            "  host: 127.0.0.1\n"
            "  port: 8081\n"
            "  threads: 16\n"
            "  ctx_size: 8192\n"
            "  flash_attn: true\n"
            "  kv_cache_type: q8_0\n"
            "  batch_size: 512\n"
        ),
        (
            "apiVersion: batch/v1\n"
            "kind: Job\n"
            "metadata:\n"
            "  name: mlp-trunk-eval\n"
            "  namespace: research\n"
            "spec:\n"
            "  backoffLimit: 1\n"
            "  template:\n"
            "    spec:\n"
            "      restartPolicy: Never\n"
            "      containers:\n"
            "        - name: runner\n"
            "          image: ghcr.io/org/eval-runner:2026.12\n"
            "          resources:\n"
            "            limits:\n"
            "              nvidia.com/gpu: '1'\n"
        ),
        (
            "[model]\n"
            "id = \"Qwen/Qwen2.5-7B\"\n"
            "hidden_size = 3584\n"
            "intermediate_size = 18944\n"
            "num_hidden_layers = 28\n\n"
            "[slicing]\n"
            "block_align = 256\n"
            "align_mode = \"nearest\"\n"
            "schedule = \"bookends_conservative\"\n"
        ),
        (
            "schedule,skip_pct,ppl_en,ppl_code,ppl_structured,ppl_ja,mean_kl\n"
            "baseline,0.00,8.12,3.41,4.88,10.54,0.00000\n"
            "bookends_conservative,5.41,8.17,3.43,4.91,10.61,0.00412\n"
            "bookends_aggressive,10.82,8.39,3.55,5.08,11.02,0.01785\n"
        ),
        (
            '{\n'
            '  "trace_id": "tr_88a1c04f92",\n'
            '  "spans": [\n'
            '    {"name": "tokenize", "ms": 2.4},\n'
            '    {"name": "prefill", "ms": 48.7, "prompt_tokens": 384},\n'
            '    {"name": "decode", "ms": 612.1, "generated_tokens": 64}\n'
            '  ]\n'
            '}'
        ),
        (
            "storage:\n"
            "  checkpoints_bucket: s3://ml-artifacts/qwen25-trunks\n"
            "  compression: zstd\n"
            "  verify_sha256: true\n"
            "  retention_days: 90\n"
        ),
    ]

    japanese = [
        "冬の早朝に窓を開けると、澄みきった冷たい空気が部屋に入り込み、遠くの山の稜線までくっきりと見渡すことができます。",
        "ソフトウェアの性能測定を行う際は、ウォームアップ実行を数回挟んでから計測しないと、初回読み込みの遅延が結果に大きく影響します。",
        "近所の古本屋で絶版になっていた建築の写真集を見つけたので、迷わず購入して帰りの電車の中でじっくりページをめくりました。",
        "量子化モデルをエッジ端末で動かす場合、重みのビット数だけでなくキャッシュ局所性やブロック単位の整列が実効速度を左右します。",
        "来週の出張では大阪と福岡を二日間で回る予定なので、新幹線の指定席とホテルの予約を今日中に済ませておこうと思います。",
        "雨上がりの夕方は空気が洗われて夕焼けがひときわ鮮やかになり、川沿いの遊歩道では立ち止まって写真を撮る人が多く見られます。",
        "会議の冒頭で全体の目的と制約条件を三行ほどに整理して共有しておくと、後半の議論が脱線しにくくなり意思決定も早まります。",
        "出汁を丁寧にとったうどんは、具材がねぎと油揚げだけでも驚くほど深い味わいになり、寒い日の昼食にぴったりです。",
    ]

    return {
        "english_prose": english_prose,
        "code": code,
        "structured": structured,
        "japanese": japanese,
    }


# ---------------------------------------------------------------------------
# Custom bucket loading (.txt / .jsonl)
# ---------------------------------------------------------------------------

def _extract_jsonl_text(record: object, field: str) -> Optional[str]:
    if isinstance(record, str):
        return record
    if not isinstance(record, dict):
        return None
    if field in record and isinstance(record[field], str):
        return record[field]
    for fallback in FALLBACK_JSONL_FIELDS:
        val = record.get(fallback)
        if isinstance(val, str):
            return val
    return None


def load_texts_from_file(path: Path, jsonl_field: str = "text") -> List[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Bucket file not found: {path}")

    suffix = path.suffix.lower()
    raw = path.read_text(encoding="utf-8")

    if suffix == ".jsonl":
        samples: List[str] = []
        for line_no, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            text = _extract_jsonl_text(obj, jsonl_field)
            if text and text.strip():
                samples.append(text)
        return samples

    if suffix == ".txt":
        blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n", raw) if b.strip()]
        if len(blocks) > 1:
            return blocks
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if len(lines) > 1:
            return lines
        return [raw.strip()] if raw.strip() else []

    raise ValueError(f"Unsupported bucket extension '{suffix}' for {path} (expected .txt or .jsonl)")


def load_eval_buckets(
    bucket_specs: Optional[Sequence[str]],
    buckets_dir: Optional[str],
    jsonl_field: str,
    max_samples_per_bucket: Optional[int],
) -> Dict[str, List[str]]:
    buckets: Dict[str, List[str]] = {}

    if buckets_dir:
        d = Path(buckets_dir)
        if not d.is_dir():
            raise FileNotFoundError(f"Buckets directory not found: {d}")
        files = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in {".txt", ".jsonl"})
        if not files:
            raise ValueError(f"No .txt or .jsonl files found in {d}")
        for f in files:
            buckets[f.stem] = load_texts_from_file(f, jsonl_field=jsonl_field)

    if bucket_specs:
        for spec in bucket_specs:
            if "=" not in spec:
                raise ValueError(f"Invalid --bucket '{spec}'. Expected NAME=PATH.")
            name, path_str = spec.split("=", 1)
            name = name.strip()
            path_str = path_str.strip()
            if not name:
                raise ValueError(f"Empty bucket name in --bucket '{spec}'.")
            buckets[name] = load_texts_from_file(Path(path_str), jsonl_field=jsonl_field)

    if not buckets:
        buckets = build_heldout_eval_buckets()

    if max_samples_per_bucket is not None:
        if max_samples_per_bucket <= 0:
            raise ValueError("--eval-samples-per-bucket must be a positive integer.")
        buckets = {k: v[:max_samples_per_bucket] for k, v in buckets.items()}

    for name, texts in buckets.items():
        if not texts:
            raise ValueError(f"Eval bucket '{name}' contains 0 non-empty text samples.")

    return buckets


# ---------------------------------------------------------------------------
# Model loading, profile stats loading, and exact in-place MLP permutation
# ---------------------------------------------------------------------------

def resolve_device_and_dtype(device_arg: str, dtype_arg: str) -> Tuple[torch.device, torch.dtype]:
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    dtype_map = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }

    if dtype_arg == "auto":
        if device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
            if major >= 8 and torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            else:
                dtype = torch.float16
        else:
            dtype = torch.float32
    else:
        dtype = dtype_map[dtype_arg.lower()]

    return device, dtype


def load_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    trust_remote_code: bool = False,
):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.pad_token_id = 0
    tokenizer.padding_side = "right"

    load_kwargs = {"torch_dtype": dtype, "trust_remote_code": trust_remote_code}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    except TypeError:
        load_kwargs.pop("torch_dtype")
        load_kwargs["dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    model.to(device)
    model.eval()
    return model, tokenizer


def get_mlp_modules(model: torch.nn.Module) -> List[torch.nn.Module]:
    layers = None
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "layers"):
        layers = model.layers

    if layers is None or len(layers) == 0:
        raise RuntimeError(
            f"Could not locate transformer layers on {type(model).__name__}. "
            "Expected `model.model.layers[l].mlp`."
        )

    mlps: List[torch.nn.Module] = []
    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            raise RuntimeError(f"Layer {idx} has no `.mlp` attribute.")
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(mlp, proj_name, None)
            if proj is None or not hasattr(proj, "weight"):
                raise RuntimeError(f"Layer {idx}.mlp is missing `{proj_name}.weight`.")
        mlps.append(mlp)
    return mlps


def load_global_weighted_contrib(stats_path: Path, expected_shape: Tuple[int, int]) -> np.ndarray:
    """Load [num_layers, intermediate_size] global weighted_contrib from mlp_profile_stats.npz."""
    if not stats_path.is_file():
        raise FileNotFoundError(f"Profile stats file not found: {stats_path}")

    with np.load(stats_path) as data:
        key = None
        for candidate in ("global__weighted_contrib", "global_weighted_contrib", "weighted_contrib"):
            if candidate in data.files:
                key = candidate
                break
        if key is None:
            raise KeyError(
                f"Could not find global weighted_contrib in {stats_path}. "
                f"Available keys: {data.files}"
            )
        contrib = np.array(data[key], dtype=np.float64, copy=True)

    if contrib.shape != expected_shape:
        raise ValueError(
            f"Profile stats shape mismatch in {stats_path}['{key}']: "
            f"got {contrib.shape}, expected {expected_shape} (num_layers, intermediate_size)."
        )
    if not np.isfinite(contrib).all():
        raise ValueError(f"Non-finite values found in {stats_path}['{key}'].")
    return contrib


def compute_permutations(global_weighted_contrib: np.ndarray) -> np.ndarray:
    """Compute descending neuron permutation per layer: hottest neurons first."""
    num_layers, intermediate_size = global_weighted_contrib.shape
    perms = np.argsort(-global_weighted_contrib, axis=1, kind="stable").astype(np.int64)
    # Sanity-check every layer's permutation is a valid bijection of 0..I-1.
    expected = np.arange(intermediate_size, dtype=np.int64)
    for l_idx in range(num_layers):
        if not np.array_equal(np.sort(perms[l_idx]), expected):
            raise RuntimeError(f"Invalid permutation computed for layer {l_idx}.")
    return perms


def permute_mlp_weights_inplace(
    mlps: Sequence[torch.nn.Module],
    perms: np.ndarray,
    require_no_bias: bool = False,
) -> Dict[str, int]:
    """Permute gate_proj (rows), up_proj (rows), and down_proj (cols) in-place."""
    bias_counts = {"gate_proj": 0, "up_proj": 0, "down_proj": 0}
    with torch.no_grad():
        for l_idx, mlp in enumerate(mlps):
            gate = mlp.gate_proj
            up = mlp.up_proj
            down = mlp.down_proj

            intermediate_size = int(gate.weight.shape[0])
            if up.weight.shape[0] != intermediate_size or down.weight.shape[1] != intermediate_size:
                raise RuntimeError(
                    f"Layer {l_idx} MLP dimension mismatch: "
                    f"gate={tuple(gate.weight.shape)}, up={tuple(up.weight.shape)}, "
                    f"down={tuple(down.weight.shape)}"
                )

            perm_t = torch.from_numpy(perms[l_idx]).to(
                device=gate.weight.device, dtype=torch.long
            )

            # Reorder rows of gate_proj and up_proj
            gate.weight.copy_(gate.weight.index_select(0, perm_t))
            if getattr(gate, "bias", None) is not None:
                if require_no_bias:
                    raise AssertionError(f"Layer {l_idx}.mlp.gate_proj unexpectedly has bias.")
                gate.bias.copy_(gate.bias.index_select(0, perm_t))
                bias_counts["gate_proj"] += 1

            perm_up = perm_t if up.weight.device == perm_t.device else perm_t.to(up.weight.device)
            up.weight.copy_(up.weight.index_select(0, perm_up))
            if getattr(up, "bias", None) is not None:
                if require_no_bias:
                    raise AssertionError(f"Layer {l_idx}.mlp.up_proj unexpectedly has bias.")
                up.bias.copy_(up.bias.index_select(0, perm_up))
                bias_counts["up_proj"] += 1

            # Reorder columns of down_proj (bias, if any, is in hidden_size space and stays untouched)
            perm_down = perm_t if down.weight.device == perm_t.device else perm_t.to(down.weight.device)
            down.weight.copy_(down.weight.index_select(1, perm_down))
            if getattr(down, "bias", None) is not None:
                if require_no_bias:
                    raise AssertionError(f"Layer {l_idx}.mlp.down_proj unexpectedly has bias.")
                bias_counts["down_proj"] += 1

    return bias_counts


# ---------------------------------------------------------------------------
# Logit math: equivalence check, chunked NLL & KL divergence
# ---------------------------------------------------------------------------

def default_equivalence_tolerances(dtype: torch.dtype) -> Tuple[float, float]:
    """Return sensible (max_abs_logit_diff_tol, mean_kl_tol) accounting for GEMM K-order noise."""
    if dtype == torch.float32:
        return 1e-2, 1e-4
    if dtype == torch.float16:
        return 0.25, 5e-3
    # bfloat16 has 7 mantissa bits (~0.4% ULP); permuting K-order across 28 layers produces
    # small ULP rounding on large logits while KL stays very close to 0.
    return 1.0, 2e-2


def collect_valid_logits_cpu(
    model: torch.nn.Module,
    tokenizer,
    prompts: Sequence[str],
    device: torch.device,
    max_length: int,
) -> torch.Tensor:
    """Run a small prompt batch and return valid-token float32 logits [N_tokens, V] on CPU."""
    enc = tokenizer(
        list(prompts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    input_ids = enc["input_ids"].to(device, non_blocking=True)
    attention_mask = enc["attention_mask"].to(device, non_blocking=True)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        mask = attention_mask.to(dtype=torch.bool)
        valid_logits = logits[mask].detach().to(device="cpu", dtype=torch.float32)
    return valid_logits


def verify_permutation_equivalence(
    orig_logits_cpu: torch.Tensor,
    perm_logits_cpu: torch.Tensor,
    max_logit_diff_tol: float,
    mean_kl_tol: float,
    chunk_size: int = 128,
) -> Dict[str, float]:
    """Compare original vs permuted logits in float32 and fail loudly on drift."""
    if orig_logits_cpu.shape != perm_logits_cpu.shape:
        raise RuntimeError(
            f"Logit shape mismatch: orig={tuple(orig_logits_cpu.shape)} vs "
            f"perm={tuple(perm_logits_cpu.shape)}"
        )

    n_tokens = int(orig_logits_cpu.shape[0])
    if n_tokens == 0:
        raise RuntimeError("Equivalence sanity check produced 0 valid tokens.")

    max_abs_diff = 0.0
    sum_abs_diff = 0.0
    total_elems = 0
    kl_sum = 0.0
    top1_matches = 0

    with torch.no_grad():
        for s in range(0, n_tokens, chunk_size):
            o = orig_logits_cpu[s : s + chunk_size]
            p = perm_logits_cpu[s : s + chunk_size]
            diff = (o - p).abs()
            chunk_max = float(diff.max().item())
            if chunk_max > max_abs_diff:
                max_abs_diff = chunk_max
            sum_abs_diff += float(diff.sum().item())
            total_elems += int(diff.numel())

            log_po = F.log_softmax(o, dim=-1)
            log_pp = F.log_softmax(p, dim=-1)
            po = log_po.exp()
            kl_sum += float((po * (log_po - log_pp)).sum().item())

            top1_matches += int((o.argmax(dim=-1) == p.argmax(dim=-1)).sum().item())

    mean_abs_diff = sum_abs_diff / max(total_elems, 1)
    mean_kl = max(0.0, kl_sum / n_tokens)
    top1_agreement = top1_matches / n_tokens

    print(
        f"Permutation equivalence check ({n_tokens} tokens): "
        f"max_abs_logit_diff={max_abs_diff:.6g} (tol={max_logit_diff_tol:.4g}), "
        f"mean_abs_logit_diff={mean_abs_diff:.6g}, "
        f"mean_KL={mean_kl:.6g} (tol={mean_kl_tol:.4g}), "
        f"top1_match={top1_agreement * 100:.2f}%"
    )

    if not math.isfinite(max_abs_diff) or not math.isfinite(mean_kl):
        raise RuntimeError(
            "PERMUTATION EQUIVALENCE FAILED: non-finite logits or KL divergence detected!"
        )
    if max_abs_diff > max_logit_diff_tol or mean_kl > mean_kl_tol:
        raise RuntimeError(
            "PERMUTATION EQUIVALENCE FAILED: permuted model drifted beyond tolerance!\n"
            f"  max_abs_logit_diff = {max_abs_diff:.6g} (limit: {max_logit_diff_tol:.4g})\n"
            f"  mean_KL            = {mean_kl:.6g} (limit: {mean_kl_tol:.4g})\n"
            "Check that mlp_profile_stats.npz matches this exact model and that "
            "gate_proj/up_proj rows and down_proj columns were permuted consistently."
        )

    return {
        "num_tokens": n_tokens,
        "max_abs_logit_diff": max_abs_diff,
        "mean_abs_logit_diff": mean_abs_diff,
        "mean_kl": mean_kl,
        "top1_agreement": top1_agreement,
    }


def compute_nll_and_kl_chunked(
    cand_logits: torch.Tensor,
    targets: torch.Tensor,
    base_logits: Optional[torch.Tensor] = None,
    chunk_size: int = 128,
) -> Tuple[float, float]:
    """Compute exact float32 summed NLL and summed KL(P_base || P_cand) in low-VRAM chunks."""
    n_tokens = int(cand_logits.shape[0])
    nll_sum = 0.0
    kl_sum = 0.0
    compute_device = cand_logits.device

    with torch.no_grad():
        for s in range(0, n_tokens, chunk_size):
            e = min(s + chunk_size, n_tokens)
            c_chunk = cand_logits[s:e].to(dtype=torch.float32)
            t_chunk = targets[s:e].to(device=compute_device, dtype=torch.long)

            cand_log_p = F.log_softmax(c_chunk, dim=-1)
            nll_sum += float(F.nll_loss(cand_log_p, t_chunk, reduction="sum").item())

            if base_logits is not None:
                b_chunk = base_logits[s:e].to(device=compute_device, dtype=torch.float32)
                base_log_p = F.log_softmax(b_chunk, dim=-1)
                base_p = base_log_p.exp()
                kl_sum += float((base_p * (base_log_p - cand_log_p)).sum().item())

    return nll_sum, kl_sum


# ---------------------------------------------------------------------------
# Block-aligned non-uniform prefix-slicing schedules & forward pre-hook
# ---------------------------------------------------------------------------

def snap_active_k(
    ratio: float,
    intermediate_size: int,
    block_align: int,
    align_mode: str = "nearest",
) -> int:
    """Convert a retention ratio in (0, 1] into an active_k snapped to `block_align`."""
    if ratio >= 1.0:
        return intermediate_size
    if ratio <= 0.0:
        raise ValueError(f"Slice retention ratio must be > 0, got {ratio}.")

    raw = intermediate_size * ratio
    if block_align <= 1:
        return max(1, min(intermediate_size, int(round(raw))))

    if align_mode == "nearest":
        snapped = int(round(raw / block_align)) * block_align
    elif align_mode == "floor":
        snapped = int(math.floor(raw / block_align)) * block_align
    elif align_mode == "ceil":
        snapped = int(math.ceil(raw / block_align)) * block_align
    else:
        raise ValueError(f"Unknown align_mode '{align_mode}' (expected nearest|floor|ceil).")

    min_k = min(block_align, intermediate_size)
    return max(min_k, min(intermediate_size, snapped))


def resolve_schedules(
    num_layers: int,
    intermediate_size: int,
    block_align: int,
    align_mode: str,
    custom_schedule_json: Optional[str] = None,
    selected_names: Optional[Sequence[str]] = None,
) -> Dict[str, List[int]]:
    """Build {schedule_name: [active_k_layer_0, ..., active_k_layer_{L-1}]}."""
    schedules: Dict[str, List[int]] = {}

    if custom_schedule_json:
        raw = json.loads(Path(custom_schedule_json).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("--schedule-json must contain a JSON object mapping name -> list or spec.")
        for name, spec in raw.items():
            if isinstance(spec, list):
                if len(spec) != num_layers:
                    raise ValueError(
                        f"Schedule '{name}' has {len(spec)} entries, expected {num_layers}."
                    )
                ks = []
                for val in spec:
                    if isinstance(val, float) and 0.0 < val <= 1.0:
                        ks.append(snap_active_k(val, intermediate_size, block_align, align_mode))
                    else:
                        k_int = int(val)
                        if block_align > 1 and k_int < intermediate_size:
                            k_int = snap_active_k(
                                k_int / intermediate_size, intermediate_size, block_align, align_mode
                            )
                        ks.append(max(1, min(intermediate_size, k_int)))
                schedules[name] = ks
            elif isinstance(spec, dict) and {"early", "shoulder", "middle"} <= set(spec.keys()):
                schedules[name] = _expand_u_shape_spec(
                    spec, num_layers, intermediate_size, block_align, align_mode
                )
            else:
                raise ValueError(
                    f"Unsupported schedule format for '{name}': expected list of length {num_layers} "
                    "or dict with keys {'early', 'shoulder', 'middle'}."
                )
        if "baseline" not in schedules:
            schedules = {"baseline": [intermediate_size] * num_layers, **schedules}
    else:
        for name, spec in DEFAULT_SCHEDULE_SPECS.items():
            schedules[name] = _expand_u_shape_spec(
                spec, num_layers, intermediate_size, block_align, align_mode
            )

    if selected_names:
        filtered: Dict[str, List[int]] = {"baseline": schedules["baseline"]}
        for name in selected_names:
            if name not in schedules:
                raise ValueError(
                    f"Requested schedule '{name}' not found. Available: {list(schedules.keys())}"
                )
            filtered[name] = schedules[name]
        schedules = filtered

    return schedules


def _expand_u_shape_spec(
    spec: Dict[str, float],
    num_layers: int,
    intermediate_size: int,
    block_align: int,
    align_mode: str,
) -> List[int]:
    """Map U-shape ratios: L0-L2 -> early, L3-L5 & last 2 layers -> shoulder, rest -> middle."""
    active_ks: List[int] = []
    for l_idx in range(num_layers):
        if l_idx <= 2:
            ratio = float(spec["early"])
        elif (3 <= l_idx <= 5) or (l_idx >= num_layers - 2):
            ratio = float(spec["shoulder"])
        else:
            ratio = float(spec["middle"])
        active_ks.append(snap_active_k(ratio, intermediate_size, block_align, align_mode))
    return active_ks


def compute_mlp_skip_pct(active_ks: Sequence[int], intermediate_size: int) -> float:
    total = len(active_ks) * intermediate_size
    kept = sum(active_ks)
    return 100.0 * (total - kept) / max(total, 1)


def format_schedule_ranges(active_ks: Sequence[int]) -> str:
    """Compact run-length representation like 'L0-2:14336, L3-5:16128, L6-25:18944, L26-27:16128'."""
    if not active_ks:
        return ""
    runs: List[str] = []
    start = 0
    cur = active_ks[0]
    for i in range(1, len(active_ks) + 1):
        if i == len(active_ks) or active_ks[i] != cur:
            end = i - 1
            label = f"L{start}" if start == end else f"L{start}-{end}"
            runs.append(f"{label}:{cur}")
            if i < len(active_ks):
                start = i
                cur = active_ks[i]
    return ", ".join(runs)


class PrefixSliceSimulator:
    """Non-destructively simulates per-layer `[0:active_k]` MLP slicing via forward pre-hooks."""

    def __init__(self, mlps: Sequence[torch.nn.Module]) -> None:
        self.down_projs = [mlp.down_proj for mlp in mlps]
        self.num_layers = len(self.down_projs)
        self.intermediate_size = int(self.down_projs[0].weight.shape[1])
        self._active_ks: Optional[List[int]] = None
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def set_schedule(self, active_ks: Optional[Sequence[int]]) -> None:
        if active_ks is None:
            self._active_ks = None
        else:
            if len(active_ks) != self.num_layers:
                raise ValueError(f"Expected {self.num_layers} active_k entries, got {len(active_ks)}.")
            self._active_ks = [int(k) for k in active_ks]

    def _make_pre_hook(self, layer_idx: int):
        def pre_hook(_module: torch.nn.Module, args: Tuple[object, ...]):
            if self._active_ks is None or not args or not torch.is_tensor(args[0]):
                return None
            k = self._active_ks[layer_idx]
            x: torch.Tensor = args[0]
            if k >= x.shape[-1]:
                return None
            masked = x.clone()
            masked[..., k:] = 0
            return (masked,) + args[1:]

        return pre_hook

    def __enter__(self) -> "PrefixSliceSimulator":
        self._handles = [
            dp.register_forward_pre_hook(self._make_pre_hook(idx))
            for idx, dp in enumerate(self.down_projs)
        ]
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._active_ks = None
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# Evaluation loop & reporting tables
# ---------------------------------------------------------------------------

def evaluate_schedules(
    model: torch.nn.Module,
    tokenizer,
    mlps: Sequence[torch.nn.Module],
    eval_buckets: Dict[str, List[str]],
    schedules: Dict[str, List[int]],
    device: torch.device,
    max_length: int,
    batch_size: int,
    kl_chunk_size: int = 128,
) -> Dict[str, Dict[str, object]]:
    """Evaluate all schedules with O(single-batch) logit memory via batch-outer looping."""
    bucket_names = list(eval_buckets.keys())
    schedule_names = list(schedules.keys())
    non_baseline_schedules = [s for s in schedule_names if s != "baseline"]
    intermediate_size = int(mlps[0].down_proj.weight.shape[1])

    # Accumulators: [schedule][bucket] -> {nll_sum, kl_sum, tokens}
    acc: Dict[str, Dict[str, Dict[str, float]]] = {
        s: {b: {"nll_sum": 0.0, "kl_sum": 0.0, "tokens": 0} for b in bucket_names}
        for s in schedule_names
    }

    with PrefixSliceSimulator(mlps) as simulator:
        with torch.no_grad():
            for b_idx, b_name in enumerate(bucket_names, start=1):
                texts = eval_buckets[b_name]
                tb0 = time.perf_counter()

                for start in range(0, len(texts), batch_size):
                    batch_texts = texts[start : start + batch_size]
                    enc = tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                    )
                    input_ids = enc["input_ids"].to(device, non_blocking=True)
                    attention_mask = enc["attention_mask"].to(device, non_blocking=True)

                    if input_ids.shape[1] < 2:
                        continue

                    shift_labels = input_ids[:, 1:]
                    shift_mask = attention_mask[:, 1:].to(dtype=torch.bool)
                    if not bool(shift_mask.any().item()):
                        continue

                    valid_targets = shift_labels[shift_mask]
                    n_valid = int(valid_targets.shape[0])

                    # 1. Baseline forward pass (no slicing)
                    simulator.set_schedule(None)
                    base_out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    ).logits
                    base_valid = base_out[:, :-1, :][shift_mask]
                    base_nll, _ = compute_nll_and_kl_chunked(
                        base_valid, valid_targets, base_logits=None, chunk_size=kl_chunk_size
                    )
                    acc["baseline"][b_name]["nll_sum"] += base_nll
                    acc["baseline"][b_name]["tokens"] += n_valid

                    # Stage baseline valid logits on CPU in model dtype to keep GPU VRAM lean
                    # during subsequent schedule forward passes.
                    base_valid_cpu = base_valid.detach().to(device="cpu")
                    del base_out, base_valid

                    # 2. Evaluate each prefix-slicing schedule on the exact same batch
                    for s_name in non_baseline_schedules:
                        simulator.set_schedule(schedules[s_name])
                        cand_out = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        ).logits
                        cand_valid = cand_out[:, :-1, :][shift_mask]
                        cand_nll, cand_kl = compute_nll_and_kl_chunked(
                            cand_valid,
                            valid_targets,
                            base_logits=base_valid_cpu,
                            chunk_size=kl_chunk_size,
                        )
                        acc[s_name][b_name]["nll_sum"] += cand_nll
                        acc[s_name][b_name]["kl_sum"] += cand_kl
                        acc[s_name][b_name]["tokens"] += n_valid
                        del cand_out, cand_valid

                    del base_valid_cpu

                elapsed = time.perf_counter() - tb0
                tok_count = int(acc["baseline"][b_name]["tokens"])
                print(
                    f"  Eval [{b_idx}/{len(bucket_names)}] {b_name:<15s} | "
                    f"samples={len(texts):<3d} | next_tokens={tok_count:<6d} | "
                    f"{len(schedule_names)} schedules in {elapsed:.2f}s"
                )

    # Finalize metrics per schedule
    results: Dict[str, Dict[str, object]] = {}
    for s_name in schedule_names:
        per_bucket: Dict[str, Dict[str, float]] = {}
        total_nll = 0.0
        total_kl = 0.0
        total_tokens = 0
        for b_name in bucket_names:
            st = acc[s_name][b_name]
            toks = max(int(st["tokens"]), 1)
            mean_nll = st["nll_sum"] / toks
            mean_kl = max(0.0, st["kl_sum"] / toks) if s_name != "baseline" else 0.0
            per_bucket[b_name] = {
                "tokens": int(st["tokens"]),
                "nll": mean_nll,
                "ppl": math.exp(min(mean_nll, 80.0)),
                "mean_kl": mean_kl,
            }
            total_nll += st["nll_sum"]
            total_kl += st["kl_sum"]
            total_tokens += int(st["tokens"])

        overall_nll = total_nll / max(total_tokens, 1)
        overall_kl = max(0.0, total_kl / max(total_tokens, 1)) if s_name != "baseline" else 0.0
        results[s_name] = {
            "active_k_per_layer": schedules[s_name],
            "mlp_params_skipped_pct": compute_mlp_skip_pct(schedules[s_name], intermediate_size),
            "per_bucket": per_bucket,
            "overall": {
                "tokens": total_tokens,
                "nll": overall_nll,
                "ppl": math.exp(min(overall_nll, 80.0)),
                "mean_kl": overall_kl,
            },
        }
    return results


def _short_bucket_label(name: str) -> str:
    aliases = {
        "english_prose": "en",
        "code": "code",
        "structured": "struct",
        "japanese": "ja",
    }
    return aliases.get(name, name[:8])


def format_eval_tables(
    model_name: str,
    num_layers: int,
    intermediate_size: int,
    block_align: int,
    align_mode: str,
    bucket_names: Sequence[str],
    results: Dict[str, Dict[str, object]],
) -> str:
    """Format clean terminal tables for aligned schedules, Perplexity, and KL divergence."""
    lines: List[str] = [
        "",
        f"Non-Uniform Prefix-Slicing Evaluation: {model_name} "
        f"(layers={num_layers}, d_ff={intermediate_size}, block_align={block_align} [{align_mode}])",
        "",
        "Aligned active_k schedules:",
    ]
    name_w = max(len("Schedule"), max(len(s) for s in results))
    for s_name, res in results.items():
        ks = res["active_k_per_layer"]
        skip_pct = res["mlp_params_skipped_pct"]
        lines.append(f"  {s_name:<{name_w}}  (skip {skip_pct:5.2f}%)  {format_schedule_ranges(ks)}")

    short_labels = [_short_bucket_label(b) for b in bucket_names]

    # Table 1: Skip%, Per-Bucket PPL, Overall PPL, Overall Mean KL
    headers_ppl = (
        ["Schedule", "Skip%"]
        + [f"PPL:{lbl}" for lbl in short_labels]
        + ["PPL:ALL", "KL(ALL)"]
    )
    widths_ppl = [max(name_w, len("Schedule")), 7] + [max(len(h), 9) for h in headers_ppl[2:]]
    hdr_line_1 = "  ".join(
        f"{h:<{widths_ppl[0]}}" if i == 0 else f"{h:>{w}}"
        for i, (h, w) in enumerate(zip(headers_ppl, widths_ppl))
    )
    rule_1 = "-" * len(hdr_line_1)

    lines.extend(["", rule_1, hdr_line_1, rule_1])
    for s_name, res in results.items():
        cols = [
            f"{s_name:<{widths_ppl[0]}}",
            f"{res['mlp_params_skipped_pct']:>{widths_ppl[1] - 1}.2f}%",
        ]
        for idx, b_name in enumerate(bucket_names):
            w = widths_ppl[2 + idx]
            ppl = res["per_bucket"][b_name]["ppl"]
            cols.append(f"{ppl:>{w}.3f}")
        cols.append(f"{res['overall']['ppl']:>{widths_ppl[-2]}.3f}")
        cols.append(f"{res['overall']['mean_kl']:>{widths_ppl[-1]}.5f}")
        lines.append("  ".join(cols))
    lines.append(rule_1)

    # Table 2: Per-Bucket Delta-PPL% and Per-Bucket Mean KL vs Baseline
    base_res = results["baseline"]
    headers_kl = (
        ["Schedule", "Skip%"]
        + [f"dPPL:{lbl}" for lbl in short_labels]
        + [f"KL:{lbl}" for lbl in short_labels]
    )
    widths_kl = [max(name_w, len("Schedule")), 7] + [max(len(h), 9) for h in headers_kl[2:]]
    hdr_line_2 = "  ".join(
        f"{h:<{widths_kl[0]}}" if i == 0 else f"{h:>{w}}"
        for i, (h, w) in enumerate(zip(headers_kl, widths_kl))
    )
    rule_2 = "-" * len(hdr_line_2)

    lines.extend(["", "Domain Breakdown (relative PPL change & mean KL vs baseline):", rule_2, hdr_line_2, rule_2])
    for s_name, res in results.items():
        cols = [
            f"{s_name:<{widths_kl[0]}}",
            f"{res['mlp_params_skipped_pct']:>{widths_kl[1] - 1}.2f}%",
        ]
        for idx, b_name in enumerate(bucket_names):
            w = widths_kl[2 + idx]
            base_ppl = base_res["per_bucket"][b_name]["ppl"]
            cand_ppl = res["per_bucket"][b_name]["ppl"]
            rel_pct = 100.0 * (cand_ppl - base_ppl) / max(base_ppl, 1e-12)
            cols.append(f"{rel_pct:>+{w - 1}.2f}%")
        for idx, b_name in enumerate(bucket_names):
            w = widths_kl[2 + len(bucket_names) + idx]
            kl_val = res["per_bucket"][b_name]["mean_kl"]
            cols.append(f"{kl_val:>{w}.5f}")
        lines.append("  ".join(cols))
    lines.append(rule_2)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Export permuted HF checkpoint + trunk_schedule.json
# ---------------------------------------------------------------------------

def export_permuted_checkpoint(
    *,
    export_dir: Path,
    model: torch.nn.Module,
    tokenizer,
    model_name: str,
    stats_path: Path,
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    block_align: int,
    align_mode: str,
    selected_schedule: str,
    equivalence_report: Dict[str, float],
    eval_results: Dict[str, Dict[str, object]],
) -> Path:
    """Save un-sliced permuted HF model, tokenizer, and trunk_schedule.json."""
    if selected_schedule not in eval_results:
        raise ValueError(
            f"--export-schedule '{selected_schedule}' not in evaluated schedules: "
            f"{list(eval_results.keys())}"
        )

    export_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving un-sliced permuted model & tokenizer to {export_dir.resolve()} ...")
    model.save_pretrained(export_dir)
    tokenizer.save_pretrained(export_dir)

    schedule_payload = {
        "model": model_name,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "block_align": block_align,
        "align_mode": align_mode,
        "permutation_source": str(stats_path),
        "permutation_order": "descending_global_weighted_contrib",
        "pre_slicing_equivalence": equivalence_report,
        "selected_schedule": selected_schedule,
        "active_k_per_layer": eval_results[selected_schedule]["active_k_per_layer"],
        "mlp_params_skipped_pct": round(
            float(eval_results[selected_schedule]["mlp_params_skipped_pct"]), 4
        ),
        "schedules": {
            s_name: {
                "active_k_per_layer": res["active_k_per_layer"],
                "mlp_params_skipped_pct": round(float(res["mlp_params_skipped_pct"]), 4),
                "overall": {
                    k: round(float(v), 6) if isinstance(v, float) else v
                    for k, v in res["overall"].items()
                },
                "per_bucket": {
                    b: {
                        k: round(float(v), 6) if isinstance(v, float) else v
                        for k, v in b_metrics.items()
                    }
                    for b, b_metrics in res["per_bucket"].items()
                },
            }
            for s_name, res in eval_results.items()
        },
    }

    schedule_path = export_dir / "trunk_schedule.json"
    schedule_path.write_text(
        json.dumps(schedule_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved schedule   : {schedule_path.resolve()}")
    return schedule_path


# ---------------------------------------------------------------------------
# Main CLI driver
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device, dtype = resolve_device_and_dtype(args.device, args.dtype)
    stats_path = Path(args.stats)

    eval_buckets = load_eval_buckets(
        bucket_specs=args.bucket,
        buckets_dir=args.buckets_dir,
        jsonl_field=args.jsonl_field,
        max_samples_per_bucket=args.eval_samples_per_bucket,
    )
    bucket_names = list(eval_buckets.keys())

    # Pick 1 prompt per bucket (up to --sanity-samples) for the pre-slicing equivalence check.
    sanity_prompts: List[str] = []
    idx = 0
    while len(sanity_prompts) < args.sanity_samples:
        added = False
        for b_name in bucket_names:
            if idx < len(eval_buckets[b_name]):
                sanity_prompts.append(eval_buckets[b_name][idx])
                added = True
                if len(sanity_prompts) >= args.sanity_samples:
                    break
        if not added:
            break
        idx += 1

    print(f"Loading model '{args.model}' on {device} ({str(dtype).replace('torch.', '')})...")
    model, tokenizer = load_model_and_tokenizer(
        args.model,
        device=device,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    )
    mlps = get_mlp_modules(model)
    num_layers = len(mlps)
    hidden_size = int(mlps[0].down_proj.weight.shape[0])
    intermediate_size = int(mlps[0].down_proj.weight.shape[1])
    print(
        f"Loaded {num_layers} layers | hidden_size={hidden_size}, "
        f"intermediate_size={intermediate_size}"
    )

    print(f"Loading neuron importance stats from {stats_path} ...")
    global_weighted_contrib = load_global_weighted_contrib(
        stats_path, expected_shape=(num_layers, intermediate_size)
    )
    perms = compute_permutations(global_weighted_contrib)

    # Step 1: Capture original model logits on sanity prompts BEFORE permuting weights.
    print(f"Running pre-permutation reference forward pass ({len(sanity_prompts)} prompts)...")
    orig_logits_cpu = collect_valid_logits_cpu(
        model, tokenizer, sanity_prompts, device=device, max_length=args.sanity_max_length
    )

    # Step 2: Apply exact in-place MLP neuron permutation across all layers.
    print("Applying in-place descending MLP neuron permutation across all layers...")
    bias_counts = permute_mlp_weights_inplace(
        mlps, perms, require_no_bias=args.assert_no_bias
    )
    if any(bias_counts.values()):
        print(f"  Reordered MLP biases present: {bias_counts}")
    else:
        print("  Confirmed all MLP projections (gate_proj, up_proj, down_proj) have bias=None.")

    # Step 3: Verify exact mathematical equivalence BEFORE slicing.
    perm_logits_cpu = collect_valid_logits_cpu(
        model, tokenizer, sanity_prompts, device=device, max_length=args.sanity_max_length
    )
    default_diff_tol, default_kl_tol = default_equivalence_tolerances(dtype)
    diff_tol = args.max_logit_diff_tol if args.max_logit_diff_tol is not None else default_diff_tol
    kl_tol = args.max_kl_tol if args.max_kl_tol is not None else default_kl_tol
    equiv_report = verify_permutation_equivalence(
        orig_logits_cpu,
        perm_logits_cpu,
        max_logit_diff_tol=diff_tol,
        mean_kl_tol=kl_tol,
        chunk_size=args.kl_chunk_size,
    )
    del orig_logits_cpu, perm_logits_cpu

    # Step 4: Evaluate non-uniform prefix-slicing schedules (non-destructive pre-hooks).
    selected_sched_list = (
        [s.strip() for s in args.schedules.split(",") if s.strip()] if args.schedules else None
    )
    schedules = resolve_schedules(
        num_layers=num_layers,
        intermediate_size=intermediate_size,
        block_align=args.block_align,
        align_mode=args.align_mode,
        custom_schedule_json=args.schedule_json,
        selected_names=selected_sched_list,
    )
    print(f"\nEvaluating {len(schedules)} prefix-slicing schedules across {len(bucket_names)} buckets...")
    eval_results = evaluate_schedules(
        model=model,
        tokenizer=tokenizer,
        mlps=mlps,
        eval_buckets=eval_buckets,
        schedules=schedules,
        device=device,
        max_length=args.max_length,
        batch_size=args.batch_size,
        kl_chunk_size=args.kl_chunk_size,
    )

    print(
        format_eval_tables(
            model_name=args.model,
            num_layers=num_layers,
            intermediate_size=intermediate_size,
            block_align=args.block_align,
            align_mode=args.align_mode,
            bucket_names=bucket_names,
            results=eval_results,
        )
    )

    if args.report_out:
        report_path = Path(args.report_out)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_payload = {
            "model": args.model,
            "device": str(device),
            "dtype": str(dtype).replace("torch.", ""),
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "block_align": args.block_align,
            "align_mode": args.align_mode,
            "stats_path": str(stats_path),
            "equivalence": equiv_report,
            "schedules": eval_results,
        }
        report_path.write_text(
            json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved eval report: {report_path.resolve()}")

    # Step 5: Optional export of un-sliced permuted HF model + tokenizer + trunk_schedule.json.
    if args.export_dir:
        export_permuted_checkpoint(
            export_dir=Path(args.export_dir),
            model=model,
            tokenizer=tokenizer,
            model_name=args.model,
            stats_path=stats_path,
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            block_align=args.block_align,
            align_mode=args.align_mode,
            selected_schedule=args.export_schedule,
            equivalence_report=equiv_report,
            eval_results=eval_results,
        )

    print(f"\nDone in {time.perf_counter() - t0:.2f}s.")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Permute MLP neurons by profiled importance, verify equivalence, and evaluate prefix slicing."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-7B",
        help="Hugging Face model ID or local path (default: Qwen/Qwen2.5-7B).",
    )
    parser.add_argument(
        "--stats",
        type=str,
        default="mlp_profile_stats.npz",
        help="Path to mlp_profile_stats.npz from profile_mlp_trunks.py (default: mlp_profile_stats.npz).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32", "bf16", "fp16", "fp32"],
        help="Model precision (default: auto -> bf16 on Ampere+, fp16 on V100/older CUDA, fp32 on CPU).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device, e.g. 'cuda', 'cuda:0', 'cpu', or 'auto' (default: auto).",
    )
    parser.add_argument(
        "--block-align",
        type=int,
        default=256,
        help="Snap active_k to a multiple of this block size for GGUF K-quant compatibility (default: 256).",
    )
    parser.add_argument(
        "--align-mode",
        type=str,
        default="nearest",
        choices=["nearest", "floor", "ceil"],
        help="Rounding mode when snapping active_k to --block-align (default: nearest).",
    )
    parser.add_argument(
        "--schedules",
        type=str,
        default=None,
        help="Comma-separated subset of schedule names to evaluate (baseline is always included).",
    )
    parser.add_argument(
        "--schedule-json",
        type=str,
        default=None,
        help="Optional JSON file defining custom schedules ({name: [k_or_ratio_per_layer]} or {name: {early,shoulder,middle}}).",
    )
    parser.add_argument(
        "--bucket",
        action="append",
        default=None,
        metavar="NAME=PATH",
        help="Custom eval bucket (.txt or .jsonl). Repeatable, e.g. --bucket code=eval_code.jsonl.",
    )
    parser.add_argument(
        "--buckets-dir",
        type=str,
        default=None,
        help="Optional directory of .txt / .jsonl eval files.",
    )
    parser.add_argument(
        "--jsonl-field",
        type=str,
        default="text",
        help="JSON key to read from .jsonl eval files (default: text).",
    )
    parser.add_argument(
        "--eval-samples-per-bucket",
        type=int,
        default=None,
        help="Optional cap on number of eval samples per bucket.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length for eval tokenization (default: 512).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size per forward pass during slicing evaluation (default: 2).",
    )
    parser.add_argument(
        "--sanity-samples",
        type=int,
        default=4,
        help="Number of prompts used for pre-slicing permutation equivalence check (default: 4).",
    )
    parser.add_argument(
        "--sanity-max-length",
        type=int,
        default=128,
        help="Max token length for equivalence sanity check prompts (default: 128).",
    )
    parser.add_argument(
        "--max-logit-diff-tol",
        type=float,
        default=None,
        help="Override max absolute logit diff failure threshold for permutation check.",
    )
    parser.add_argument(
        "--max-kl-tol",
        type=float,
        default=None,
        help="Override mean KL divergence failure threshold for permutation check.",
    )
    parser.add_argument(
        "--kl-chunk-size",
        type=int,
        default=128,
        help="Token chunk size for float32 log_softmax / KL computation (default: 128).",
    )
    parser.add_argument(
        "--assert-no-bias",
        action="store_true",
        help="Fail loudly if any MLP projection unexpectedly has a bias parameter.",
    )
    parser.add_argument(
        "--report-out",
        type=str,
        default=None,
        help="Optional JSON path to save full evaluation metrics.",
    )
    parser.add_argument(
        "--export-dir",
        type=str,
        default=None,
        help="Optional directory to save the un-sliced permuted HF model, tokenizer, and trunk_schedule.json.",
    )
    parser.add_argument(
        "--export-schedule",
        type=str,
        default="bookends_conservative",
        help="Schedule name recorded as `selected_schedule` in trunk_schedule.json (default: bookends_conservative).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True to AutoTokenizer/AutoModelForCausalLM.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
