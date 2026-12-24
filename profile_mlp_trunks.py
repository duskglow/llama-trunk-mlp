#!/usr/bin/env python3
"""Profile per-neuron MLP activity and weighted output contribution across layers.

Measures whether intermediate MLP neurons in Qwen2.5 (and similar SwiGLU decoder
models) concentrate into a packable "hot trunk" vs. a "cold tail", and whether
distinct input domains share the same hot trunk or activate separate subsets.

Dependencies: torch, transformers, numpy (plus Python stdlib).

Examples:
    # Out-of-the-box smoke test with built-in 4-bucket synthetic calibration set:
    python profile_mlp_trunks.py

    # Run on a larger Qwen2.5 checkpoint with custom threshold and batch size:
    python profile_mlp_trunks.py --model Qwen/Qwen2.5-7B --batch-size 2 --threshold 0.05

    # Run with custom .txt / .jsonl calibration buckets:
    python profile_mlp_trunks.py \\
        --bucket english_prose=data/en.jsonl \\
        --bucket code=data/code.jsonl \\
        --bucket structured=data/config.txt \\
        --bucket japanese=data/ja.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


TOP_K_FRACTIONS: Tuple[float, ...] = (0.10, 0.25, 0.50, 0.75)
JACCARD_FRACTIONS: Tuple[float, ...] = (0.10, 0.25, 0.50)
FALLBACK_JSONL_FIELDS: Tuple[str, ...] = ("text", "content", "code", "prompt", "input", "body")


# ---------------------------------------------------------------------------
# Built-in 4-bucket synthetic calibration corpus (for out-of-the-box testing)
# ---------------------------------------------------------------------------

def build_synthetic_buckets() -> Dict[str, List[str]]:
    """Return 4 domain-distinct calibration buckets for quick smoke tests."""
    english_prose = [
        (
            "When we think about how cities evolve over centuries, the street grid often "
            "outlasts every building standing beside it. Merchants rebuild storefronts, "
            "warehouses become apartments, and transit lines tunnel beneath old markets, "
            "yet pedestrians still follow the same curves that carts carved generations ago."
        ),
        (
            "I met an old friend at the train station yesterday afternoon, and we ended up "
            "talking for two hours over lukewarm coffee. Neither of us had expected the "
            "conversation to drift back to our summer jobs at the coastal bookstore, where "
            "rainy Tuesdays always brought in the most interesting readers."
        ),
        (
            "Ocean currents act as a planetary conveyor belt that redistributes thermal energy "
            "from equatorial latitudes toward the poles. Small shifts in salinity and surface "
            "temperature can alter the depth at which dense water sinks, creating measurable "
            "downstream effects on regional rainfall and winter storms."
        ),
        (
            "Learning a musical instrument as an adult feels different from learning as a child. "
            "You bring more patience for deliberate practice and a clearer sense of how phrases "
            "fit together, even though your fingers initially resist the unfamiliar spacing of "
            "chords and scales."
        ),
        (
            "A reliable bread recipe depends far more on fermentation temperature and hydration "
            "than on rigid clock times. On a humid July morning, dough can double in volume "
            "forty minutes faster than it does in a drafty kitchen during January, so bakers "
            "learn to read the texture with their fingertips."
        ),
        (
            "During the nineteenth century, standardized time zones were introduced primarily "
            "to keep railway schedules coherent across long distances. Before that, every town "
            "set its public clock by local solar noon, forcing conductors to carry conversion "
            "tables between neighboring stations."
        ),
        (
            "Could you check whether the conference room projector has an HDMI adapter before "
            "the afternoon review starts? Last week we spent ten minutes hunting through storage "
            "drawers while everyone on the video call waited for the slides to appear."
        ),
        (
            "Migratory birds navigate across thousands of kilometers using an overlapping suite "
            "of sensory cues, including star patterns, polarized twilight, coastal landmarks, and "
            "sensitivity to Earth's magnetic field. Redundancy ensures that overcast skies rarely "
            "derail an entire flock."
        ),
        (
            "Good technical writing removes friction between an idea and its reader. Rather than "
            "hiding simple conclusions behind ornate vocabulary, strong authors state the core "
            "claim early, present concrete evidence in sequence, and acknowledge the boundaries "
            "where an assumption stops holding."
        ),
        (
            "By late October, the mountain trail clears out and the aspen groves turn pale gold "
            "against the granite cliffs. The air stays crisp even at midday, and every footstep "
            "crunches through thin frost along the shaded switchbacks."
        ),
        (
            "Public libraries remain one of the few indoor spaces where anyone can sit quietly "
            "without being expected to buy anything. Beyond lending books, they serve as study "
            "halls, archives of local newspapers, and community hubs for workshops and tutoring."
        ),
        (
            "Why do some historical inventions spread within a decade while others sit idle for "
            "a century? Often the bottleneck is not the core breakthrough itself, but the cost "
            "of complementary infrastructure such as standardized fasteners, reliable power, "
            "or trained repair technicians."
        ),
        (
            "The museum curator explained how conservators examine oil paintings under infrared "
            "light to reveal charcoal underdrawings hidden beneath layers of varnish. Occasionally "
            "they uncover an abandoned composition that the artist painted over to save canvas."
        ),
        (
            "After three weeks of steady rain, the river rose high enough to flood the lower "
            "footbridge near the mill. Volunteers spent Saturday morning stacking sandbags along "
            "the boat ramp and clearing tangled branches from the culvert grates."
        ),
        (
            "In behavioral economics, people frequently value an object more highly the moment "
            "they own it than they were willing to pay to acquire it minutes earlier. This "
            "endowment effect shapes everything from housing negotiations to subscription trials."
        ),
        (
            "If you plan to drive across the desert plateau in August, pack extra drinking water, "
            "inspect the spare tire pressure before sunrise, and refuel whenever the gauge drops "
            "below half. Service stations can be separated by more than a hundred miles."
        ),
        (
            "Acoustic engineers design concert halls by balancing early reflections with gradual "
            "reverberation decay. If sound absorbs too quickly, an orchestra feels dry and distant; "
            "if echoes linger too long, rapid passages blur into an indistinct wash."
        ),
        (
            "Honestly, the easiest way to keep a long project moving is to break each ambiguous "
            "milestone into a deliverable you can finish before lunch. Momentum comes from seeing "
            "concrete progress rather than staring at a sprawling checklist."
        ),
        (
            "Botanical gardens catalog seeds from endangered regional flora so that ecosystems "
            "damaged by wildfire or invasive species can be restored with locally adapted plants "
            "instead of generic commercial turf mixes."
        ),
        (
            "When the ferry pulled away from the harbor, gulls hovered effortlessly in the updraft "
            "behind the stern while passengers leaned against the railing to watch the lighthouse "
            "shrink into the evening mist."
        ),
        (
            "Sleep researchers distinguish between slow-wave deep sleep, which supports physical "
            "recovery and metabolic regulation, and rapid eye movement sleep, which plays a major "
            "role in emotional processing and consolidating complex memories."
        ),
        (
            "The neighborhood bakery opens its shutters at five thirty every morning, filling two "
            "blocks with the smell of toasted sesame and cardamom. Regulars barely need to speak "
            "their orders before paper bags slide across the counter."
        ),
        (
            "Although maps look objective at first glance, every flat projection of a sphere must "
            "trade off area, shape, distance, or direction. Choosing a projection therefore means "
            "deciding which distortions matter least for the question at hand."
        ),
        (
            "Thank you for sending over the draft agenda so quickly. I added a short section on "
            "budget contingencies at the end, and I think we can trim the status updates to ten "
            "minutes so there is plenty of time for open discussion."
        ),
    ]

    code = [
        (
            "from collections import defaultdict\n"
            "from typing import Dict, Iterable, List, Tuple\n\n"
            "def group_anagrams(words: Iterable[str]) -> List[List[str]]:\n"
            "    buckets: Dict[Tuple[str, ...], List[str]] = defaultdict(list)\n"
            "    for word in words:\n"
            "        key = tuple(sorted(word.lower()))\n"
            "        buckets[key].append(word)\n"
            "    return sorted(buckets.values(), key=len, reverse=True)\n"
        ),
        (
            "import heapq\n\n"
            "def dijkstra(graph: dict[int, list[tuple[int, float]]], start: int) -> dict[int, float]:\n"
            "    dist = {start: 0.0}\n"
            "    pq: list[tuple[float, int]] = [(0.0, start)]\n"
            "    while pq:\n"
            "        d, u = heapq.heappop(pq)\n"
            "        if d > dist.get(u, float('inf')):\n"
            "            continue\n"
            "        for v, w in graph.get(u, []):\n"
            "            nd = d + w\n"
            "            if nd < dist.get(v, float('inf')):\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(pq, (nd, v))\n"
            "    return dist\n"
        ),
        (
            "import threading\n"
            "from collections import OrderedDict\n\n"
            "class ThreadSafeLRUCache:\n"
            "    def __init__(self, capacity: int = 128) -> None:\n"
            "        self.capacity = max(1, capacity)\n"
            "        self._store: OrderedDict = OrderedDict()\n"
            "        self._lock = threading.Lock()\n\n"
            "    def get(self, key):\n"
            "        with self._lock:\n"
            "            if key not in self._store:\n"
            "                return None\n"
            "            self._store.move_to_end(key)\n"
            "            return self._store[key]\n\n"
            "    def put(self, key, value) -> None:\n"
            "        with self._lock:\n"
            "            self._store[key] = value\n"
            "            self._store.move_to_end(key)\n"
            "            if len(self._store) > self.capacity:\n"
            "                self._store.popitem(last=False)\n"
        ),
        (
            "import numpy as np\n\n"
            "def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:\n"
            "    a_norm = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), eps)\n"
            "    b_norm = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), eps)\n"
            "    return a_norm @ b_norm.T\n"
        ),
        (
            "from dataclasses import dataclass\n"
            "from pathlib import Path\n\n"
            "@dataclass(frozen=True)\n"
            "class FileStats:\n"
            "    path: Path\n"
            "    line_count: int\n"
            "    byte_size: int\n\n"
            "def scan_python_files(root: Path) -> list[FileStats]:\n"
            "    results = []\n"
            "    for p in sorted(root.rglob('*.py')):\n"
            "        data = p.read_bytes()\n"
            "        results.append(FileStats(p, data.count(b'\\n') + 1, len(data)))\n"
            "    return results\n"
        ),
        (
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))\n"
            "    merged = [ordered[0]]\n"
            "    for start, end in ordered[1:]:\n"
            "        prev_start, prev_end = merged[-1]\n"
            "        if start <= prev_end:\n"
            "            merged[-1] = (prev_start, max(prev_end, end))\n"
            "        else:\n"
            "            merged.append((start, end))\n"
            "    return merged\n"
        ),
        (
            "import asyncio\n\n"
            "async def bounded_gather(tasks, limit: int = 8):\n"
            "    sem = asyncio.Semaphore(limit)\n"
            "    async def run(coro):\n"
            "        async with sem:\n"
            "            return await coro\n"
            "    return await asyncio.gather(*(run(t) for t in tasks))\n"
        ),
        (
            "def binary_search_left(arr: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(arr)\n"
            "    while lo < hi:\n"
            "        mid = lo + (hi - lo) // 2\n"
            "        if arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid\n"
            "    return lo\n"
        ),
        (
            "use std::collections::HashMap;\n\n"
            "pub fn word_frequencies(input: &str) -> Vec<(String, usize)> {\n"
            "    let mut counts: HashMap<String, usize> = HashMap::new();\n"
            "    for token in input.split(|c: char| !c.is_alphanumeric()) {\n"
            "        if !token.is_empty() {\n"
            "            *counts.entry(token.to_lowercase()).or_insert(0) += 1;\n"
            "        }\n"
            "    }\n"
            "    let mut pairs: Vec<_> = counts.into_iter().collect();\n"
            "    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));\n"
            "    pairs\n"
            "}\n"
        ),
        (
            "#[derive(Debug, Clone)]\n"
            "pub struct RingBuffer<T> {\n"
            "    buf: Vec<Option<T>>,\n"
            "    head: usize,\n"
            "    len: usize,\n"
            "}\n\n"
            "impl<T> RingBuffer<T> {\n"
            "    pub fn with_capacity(cap: usize) -> Self {\n"
            "        assert!(cap > 0, \"capacity must be positive\");\n"
            "        let mut buf = Vec::with_capacity(cap);\n"
            "        buf.resize_with(cap, || None);\n"
            "        Self { buf, head: 0, len: 0 }\n"
            "    }\n\n"
            "    pub fn push(&mut self, item: T) -> Option<T> {\n"
            "        let cap = self.buf.len();\n"
            "        let idx = (self.head + self.len) % cap;\n"
            "        let displaced = self.buf[idx].replace(item);\n"
            "        if self.len < cap { self.len += 1; } else { self.head = (self.head + 1) % cap; }\n"
            "        displaced\n"
            "    }\n"
            "}\n"
        ),
        (
            "use std::fs::File;\n"
            "use std::io::{self, BufRead, BufReader};\n"
            "use std::path::Path;\n\n"
            "pub fn count_matching_lines(path: &Path, needle: &str) -> io::Result<usize> {\n"
            "    let file = File::open(path)?;\n"
            "    let reader = BufReader::new(file);\n"
            "    let mut matches = 0usize;\n"
            "    for line in reader.lines() {\n"
            "        if line?.contains(needle) {\n"
            "            matches += 1;\n"
            "        }\n"
            "    }\n"
            "    Ok(matches)\n"
            "}\n"
        ),
        (
            "#[derive(Debug, PartialEq)]\n"
            "pub enum ParseError {\n"
            "    EmptyInput,\n"
            "    InvalidDigit(char),\n"
            "    Overflow,\n"
            "}\n\n"
            "pub fn parse_u64_hex(s: &str) -> Result<u64, ParseError> {\n"
            "    let trimmed = s.strip_prefix(\"0x\").unwrap_or(s);\n"
            "    if trimmed.is_empty() {\n"
            "        return Err(ParseError::EmptyInput);\n"
            "    }\n"
            "    let mut acc: u64 = 0;\n"
            "    for ch in trimmed.chars() {\n"
            "        let d = ch.to_digit(16).ok_or(ParseError::InvalidDigit(ch))? as u64;\n"
            "        acc = acc.checked_mul(16).and_then(|v| v.checked_add(d)).ok_or(ParseError::Overflow)?;\n"
            "    }\n"
            "    Ok(acc)\n"
            "}\n"
        ),
        (
            "pub trait MetricAccumulator {\n"
            "    fn update(&mut self, value: f64);\n"
            "    fn mean(&self) -> f64;\n"
            "}\n\n"
            "pub struct WelfordStats {\n"
            "    n: u64,\n"
            "    mean: f64,\n"
            "    m2: f64,\n"
            "}\n\n"
            "impl MetricAccumulator for WelfordStats {\n"
            "    fn update(&mut self, value: f64) {\n"
            "        self.n += 1;\n"
            "        let delta = value - self.mean;\n"
            "        self.mean += delta / self.n as f64;\n"
            "        self.m2 += delta * (value - self.mean);\n"
            "    }\n"
            "    fn mean(&self) -> f64 { self.mean }\n"
            "}\n"
        ),
        (
            "pub fn dot_product_f32(a: &[f32], b: &[f32]) -> f32 {\n"
            "    assert_eq!(a.len(), b.len());\n"
            "    a.chunks_exact(4).zip(b.chunks_exact(4)).fold(0.0f32, |acc, (x, y)| {\n"
            "        acc + x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3]\n"
            "    }) + a.chunks_exact(4).remainder().iter()\n"
            "        .zip(b.chunks_exact(4).remainder().iter())\n"
            "        .map(|(x, y)| x * y)\n"
            "        .sum::<f32>()\n"
            "}\n"
        ),
        (
            "pub fn top_k_indices(scores: &[f32], k: usize) -> Vec<usize> {\n"
            "    let mut idx: Vec<usize> = (0..scores.len()).collect();\n"
            "    idx.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));\n"
            "    idx.truncate(k);\n"
            "    idx\n"
            "}\n"
        ),
        (
            "#[cfg(test)]\n"
            "mod tests {\n"
            "    use super::*;\n\n"
            "    #[test]\n"
            "    fn handles_empty_slice() {\n"
            "        let empty: Vec<f32> = Vec::new();\n"
            "        assert_eq!(top_k_indices(&empty, 5), Vec::<usize>::new());\n"
            "    }\n"
            "}\n"
        ),
        (
            "#include <stddef.h>\n"
            "#include <stdint.h>\n\n"
            "uint32_t fnv1a_32(const uint8_t *data, size_t len) {\n"
            "    uint32_t hash = 2166136261u;\n"
            "    for (size_t i = 0; i < len; ++i) {\n"
            "        hash ^= (uint32_t)data[i];\n"
            "        hash *= 16777619u;\n"
            "    }\n"
            "    return hash;\n"
            "}\n"
        ),
        (
            "#include <stdlib.h>\n"
            "#include <string.h>\n\n"
            "typedef struct {\n"
            "    float *data;\n"
            "    size_t len;\n"
            "    size_t cap;\n"
            "} FloatVec;\n\n"
            "int float_vec_push(FloatVec *v, float x) {\n"
            "    if (v->len == v->cap) {\n"
            "        size_t new_cap = v->cap ? v->cap * 2 : 16;\n"
            "        float *next = (float *)realloc(v->data, new_cap * sizeof(float));\n"
            "        if (!next) return -1;\n"
            "        v->data = next;\n"
            "        v->cap = new_cap;\n"
            "    }\n"
            "    v->data[v->len++] = x;\n"
            "    return 0;\n"
            "}\n"
        ),
        (
            "#include <stdint.h>\n"
            "#include <stddef.h>\n\n"
            "void transpose_f32(const float *src, float *dst, size_t rows, size_t cols) {\n"
            "    const size_t tile = 16;\n"
            "    for (size_t i = 0; i < rows; i += tile) {\n"
            "        for (size_t j = 0; j < cols; j += tile) {\n"
            "            size_t imax = (i + tile < rows) ? i + tile : rows;\n"
            "            size_t jmax = (j + tile < cols) ? j + tile : cols;\n"
            "            for (size_t r = i; r < imax; ++r) {\n"
            "                for (size_t c = j; c < jmax; ++c) {\n"
            "                    dst[c * rows + r] = src[r * cols + c];\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}\n"
        ),
        (
            "#include <stdint.h>\n\n"
            "static inline uint64_t rotl64(uint64_t x, int k) {\n"
            "    return (x << k) | (x >> (64 - k));\n"
            "}\n\n"
            "uint64_t splitmix64_next(uint64_t *state) {\n"
            "    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);\n"
            "    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;\n"
            "    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;\n"
            "    return z ^ (z >> 31);\n"
            "}\n"
        ),
        (
            "#include <stdio.h>\n"
            "#include <string.h>\n\n"
            "int parse_kv_line(const char *line, char *key, size_t klen, char *val, size_t vlen) {\n"
            "    const char *eq = strchr(line, '=');\n"
            "    if (!eq) return -1;\n"
            "    size_t kl = (size_t)(eq - line);\n"
            "    if (kl == 0 || kl >= klen) return -1;\n"
            "    memcpy(key, line, kl);\n"
            "    key[kl] = '\\0';\n"
            "    snprintf(val, vlen, \"%s\", eq + 1);\n"
            "    return 0;\n"
            "}\n"
        ),
        (
            "#include <math.h>\n"
            "#include <stddef.h>\n\n"
            "void rms_norm(float *out, const float *x, const float *weight, size_t n, float eps) {\n"
            "    float ss = 0.0f;\n"
            "    for (size_t i = 0; i < n; ++i) {\n"
            "        ss += x[i] * x[i];\n"
            "    }\n"
            "    float inv_rms = 1.0f / sqrtf(ss / (float)n + eps);\n"
            "    for (size_t i = 0; i < n; ++i) {\n"
            "        out[i] = x[i] * inv_rms * weight[i];\n"
            "    }\n"
            "}\n"
        ),
        (
            "#include <stdbool.h>\n"
            "#include <stddef.h>\n\n"
            "bool is_power_of_two(size_t n) {\n"
            "    return n != 0 && (n & (n - 1)) == 0;\n"
            "}\n\n"
            "size_t align_up(size_t n, size_t alignment) {\n"
            "    return (n + alignment - 1) & ~(alignment - 1);\n"
            "}\n"
        ),
        (
            "def softmax_stable(logits: list[float]) -> list[float]:\n"
            "    import math\n"
            "    m = max(logits)\n"
            "    exps = [math.exp(x - m) for x in logits]\n"
            "    total = sum(exps)\n"
            "    return [e / total for e in exps]\n"
        ),
    ]

    structured = [
        (
            '{\n'
            '  "service": "inference-gateway",\n'
            '  "version": "2.4.1",\n'
            '  "region": "us-central1",\n'
            '  "limits": {"max_batch_size": 32, "timeout_ms": 15000, "max_tokens": 4096},\n'
            '  "features": {"prefix_caching": true, "speculative_decoding": false, "fp8_kv": true}\n'
            '}'
        ),
        (
            '{\n'
            '  "event_id": "evt_94827104",\n'
            '  "timestamp": "2026-11-18T14:22:09.412Z",\n'
            '  "level": "WARN",\n'
            '  "component": "scheduler.queue",\n'
            '  "metrics": {"pending_jobs": 142, "p95_wait_ms": 384.6, "active_workers": 16},\n'
            '  "tags": ["gpu-pool-a", "autoscale", "backpressure"]\n'
            '}'
        ),
        (
            '{\n'
            '  "model_config": {\n'
            '    "architecture": "Qwen2ForCausalLM",\n'
            '    "hidden_size": 896,\n'
            '    "intermediate_size": 4864,\n'
            '    "num_hidden_layers": 24,\n'
            '    "num_attention_heads": 14,\n'
            '    "num_key_value_heads": 2,\n'
            '    "rms_norm_eps": 1e-6,\n'
            '    "rope_theta": 1000000.0\n'
            '  }\n'
            '}'
        ),
        (
            '{\n'
            '  "order_id": "ORD-2026-8831",\n'
            '  "customer": {"id": "cus_5129", "tier": "enterprise", "tax_exempt": false},\n'
            '  "line_items": [\n'
            '    {"sku": "NVME-4TB", "qty": 4, "unit_price_usd": 289.50},\n'
            '    {"sku": "SFP28-DAC-2M", "qty": 8, "unit_price_usd": 24.00}\n'
            '  ],\n'
            '  "currency": "USD",\n'
            '  "subtotal_usd": 1350.00\n'
            '}'
        ),
        (
            '{\n'
            '  "type": "object",\n'
            '  "required": ["id", "status", "updated_at"],\n'
            '  "properties": {\n'
            '    "id": {"type": "string", "pattern": "^[a-z0-9_-]{8,32}$"},\n'
            '    "status": {"type": "string", "enum": ["queued", "running", "succeeded", "failed"]},\n'
            '    "retries": {"type": "integer", "minimum": 0, "maximum": 5},\n'
            '    "updated_at": {"type": "string", "format": "date-time"}\n'
            '  }\n'
            '}'
        ),
        (
            '{\n'
            '  "pipeline": "nightly-benchmark",\n'
            '  "stages": [\n'
            '    {"name": "build", "status": "passed", "duration_sec": 84},\n'
            '    {"name": "unit_tests", "status": "passed", "duration_sec": 41},\n'
            '    {"name": "quant_eval", "status": "passed", "duration_sec": 312},\n'
            '    {"name": "publish_report", "status": "skipped", "duration_sec": 0}\n'
            '  ]\n'
            '}'
        ),
        (
            '{\n'
            '  "http_status": 429,\n'
            '  "error": {\n'
            '    "code": "RATE_LIMIT_EXCEEDED",\n'
            '    "retry_after_seconds": 12,\n'
            '    "quota_group": "embeddings-v2",\n'
            '    "request_id": "req_01J9ZK4X8Q2M7N"\n'
            '  }\n'
            '}'
        ),
        (
            '{\n'
            '  "cluster": "prod-eu-west",\n'
            '  "nodes": [\n'
            '    {"host": "gpu-01", "gpus": 8, "mem_gb": 512, "healthy": true},\n'
            '    {"host": "gpu-02", "gpus": 8, "mem_gb": 512, "healthy": true},\n'
            '    {"host": "gpu-03", "gpus": 8, "mem_gb": 512, "healthy": false}\n'
            '  ]\n'
            '}'
        ),
        (
            "apiVersion: apps/v1\n"
            "kind: Deployment\n"
            "metadata:\n"
            "  name: model-router\n"
            "  namespace: ml-serving\n"
            "  labels:\n"
            "    app: model-router\n"
            "    tier: edge\n"
            "spec:\n"
            "  replicas: 3\n"
            "  selector:\n"
            "    matchLabels:\n"
            "      app: model-router\n"
            "  template:\n"
            "    spec:\n"
            "      containers:\n"
            "        - name: router\n"
            "          image: registry.internal/model-router:1.8.4\n"
            "          ports:\n"
            "            - containerPort: 8080\n"
        ),
        (
            "name: ci-verification\n"
            "on:\n"
            "  push:\n"
            "    branches: [main, release/*]\n"
            "  pull_request:\n"
            "    branches: [main]\n"
            "jobs:\n"
            "  test:\n"
            "    runs-on: ubuntu-24.04\n"
            "    strategy:\n"
            "      matrix:\n"
            "        python-version: ['3.10', '3.11', '3.12']\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "      - run: pytest -q tests/\n"
        ),
        (
            "server:\n"
            "  host: 0.0.0.0\n"
            "  port: 9000\n"
            "  tls:\n"
            "    enabled: true\n"
            "    cert_path: /etc/certs/server.pem\n"
            "    key_path: /etc/certs/server.key\n"
            "logging:\n"
            "  level: info\n"
            "  format: json\n"
            "  sampling_rate: 0.25\n"
        ),
        (
            "database:\n"
            "  primary:\n"
            "    engine: postgres\n"
            "    host: db-primary.internal\n"
            "    port: 5432\n"
            "    pool_min: 4\n"
            "    pool_max: 32\n"
            "  replicas:\n"
            "    - host: db-read-1.internal\n"
            "      weight: 50\n"
            "    - host: db-read-2.internal\n"
            "      weight: 50\n"
        ),
        (
            "prometheus:\n"
            "  scrape_interval: 15s\n"
            "  evaluation_interval: 30s\n"
            "  scrape_configs:\n"
            "    - job_name: vllm-workers\n"
            "      metrics_path: /metrics\n"
            "      static_configs:\n"
            "        - targets: ['10.24.0.11:8000', '10.24.0.12:8000']\n"
        ),
        (
            "training:\n"
            "  seed: 42\n"
            "  optimizer: adamw\n"
            "  learning_rate: 3.0e-4\n"
            "  weight_decay: 0.1\n"
            "  warmup_steps: 500\n"
            "  lr_schedule: cosine\n"
            "  precision: bf16\n"
            "  gradient_clip_norm: 1.0\n"
        ),
        (
            "routes:\n"
            "  - path: /v1/chat/completions\n"
            "    upstream: llm-pool-primary\n"
            "    timeout: 60s\n"
            "    retry_on: [502, 503, 504]\n"
            "  - path: /v1/embeddings\n"
            "    upstream: embed-pool\n"
            "    timeout: 10s\n"
            "    retry_on: [503]\n"
        ),
        (
            "backup_policy:\n"
            "  schedule: '0 3 * * *'\n"
            "  retention:\n"
            "    daily: 14\n"
            "    weekly: 8\n"
            "    monthly: 12\n"
            "  encryption:\n"
            "    algorithm: AES-256-GCM\n"
            "    kms_key_alias: alias/prod-backups\n"
        ),
        (
            "[package]\n"
            "name = \"trunk-profiler\"\n"
            "version = \"0.3.0\"\n"
            "edition = \"2021\"\n\n"
            "[dependencies]\n"
            "serde = { version = \"1.0\", features = [\"derive\"] }\n"
            "serde_json = \"1.0\"\n"
            "rayon = \"1.10\"\n\n"
            "[profile.release]\n"
            "lto = \"thin\"\n"
            "codegen-units = 1\n"
        ),
        (
            "[tool.pytest.ini_options]\n"
            "minversion = \"8.0\"\n"
            "addopts = \"-ra -q --strict-markers\"\n"
            "testpaths = [\"tests\"]\n\n"
            "[tool.ruff]\n"
            "line-length = 100\n"
            "target-version = \"py311\"\n"
            "select = [\"E\", \"F\", \"I\", \"W\"]\n"
        ),
        (
            "[cache]\n"
            "backend = redis\n"
            "host = 127.0.0.1\n"
            "port = 6379\n"
            "default_ttl_sec = 900\n"
            "max_memory_mb = 2048\n"
            "eviction_policy = allkeys-lru\n"
        ),
        (
            "layer,neurons,top10_pct,top25_pct,top50_pct,mean_fire_freq\n"
            "0,4864,0.341,0.582,0.814,0.412\n"
            "1,4864,0.318,0.556,0.793,0.389\n"
            "2,4864,0.305,0.541,0.781,0.365\n"
            "3,4864,0.299,0.533,0.774,0.351\n"
        ),
        (
            "ENV_NAME=staging\n"
            "LOG_LEVEL=debug\n"
            "WORKERS=4\n"
            "METRICS_ENABLED=true\n"
            "CACHE_DIR=/var/cache/models\n"
            "REQUEST_TIMEOUT_SEC=30\n"
            "MAX_CONCURRENT_STREAMS=64\n"
        ),
        (
            "2026-12-01T08:14:02Z level=info service=indexer shard=04 docs_processed=12800 elapsed_ms=942\n"
            "2026-12-01T08:14:03Z level=info service=indexer shard=05 docs_processed=12800 elapsed_ms=918\n"
            "2026-12-01T08:14:05Z level=warn service=indexer shard=06 retries=2 reason=io_timeout\n"
            "2026-12-01T08:14:06Z level=info service=indexer shard=06 docs_processed=12800 elapsed_ms=1480\n"
        ),
        (
            "service_mesh:\n"
            "  mtls: strict\n"
            "  circuit_breaker:\n"
            "    consecutive_5xx: 5\n"
            "    interval_sec: 10\n"
            "    base_ejection_sec: 30\n"
            "    max_ejection_percent: 50\n"
        ),
        (
            '{\n'
            '  "experiment": "mlp_prefix_slice_v1",\n'
            '  "hardware": {"gpu": "A100-80GB", "cuda": "12.4", "driver": "550.90"},\n'
            '  "hyperparams": {"threshold": 0.05, "max_length": 512, "buckets": 4},\n'
            '  "artifacts": ["mlp_profile_stats.npz", "mlp_profile_summary.json"]\n'
            '}'
        ),
    ]

    japanese = [
        "今朝は少し冷え込みましたが、空がよく晴れていて気持ちのよい通勤時間でした。駅前の銀杏並木もすっかり黄色く色づいています。",
        "新しいノートパソコンを設定する際は、まずシステム更新を適用してから、必要な開発ツールとバックアップ環境を整えるようにしています。",
        "週末に京都の古い喫茶店を訪れ、深煎りのブレンドコーヒーと厚焼き玉子サンドを楽しみました。静かな音楽が流れていて、つい長居してしまいました。",
        "大規模言語モデルの推論速度を改善するためには、計算量だけでなくメモリ帯域幅の制約を正確に把握することが重要です。",
        "電車の乗り換え時間が五分しかないので、改札を抜けたらすぐ右側の階段を下りて、三番線ホームへ向かいましょう。",
        "日本の気象庁が発表する天気予報では、降水確率が五十パーセント以上になると傘を持ち歩く人が急に増えると言われています。",
        "昨日の会議で決まった仕様変更について、関係するチーム全員へ共有する議事録を午後三時までにまとめる予定です。",
        "図書館の郷土資料コーナーには、百年前の地図や当時の新聞記事が丁寧に保存されており、地域の変遷を詳しく調べることができます。",
        "みそ汁を作るときは、煮立たせすぎないように火を弱めてから味噌を溶き入れると、香りが飛ばずに美味しく仕上がります。",
        "分散システムでは、単一障害点をなくすためにデータを複数のノードに複製し、障害発生時にも自動で切り替えられる設計が求められます。",
        "来月の連休は北海道へ旅行する計画を立てています。札幌でラーメンを食べたあと、小樽の運河沿いをゆっくり散歩したいです。",
        "おはようございます。先ほどお送りいただいた設計書を確認しました。第三章の図表がとても分かりやすく、大きな修正点は見当たりません。",
        "春の初めには桜の開花予想が毎日のニュースで取り上げられ、公園や川沿いでは多くの家族連れがお花見の準備を始めます。",
        "プログラミングの学習では、教科書を読むだけで終わらせず、小さなツールでも実際に手を動かして作ってみることが上達への近道です。",
        "山道を登るときは、最初から速いペースで歩くのではなく、呼吸が乱れない一定の速度を保つことで後半の疲労を大きく減らせます。",
        "最新の半導体製造プロセスでは、微細化だけでなくチップレット技術や三次元実装によって消費電力あたりの性能を引き上げています。",
        "近所の商店街にあるパン屋さんは、夕方になると焼きたてのフランスパンが並ぶので、仕事帰りに立ち寄るのが毎週の楽しみになっています。",
        "音声認識の精度はここ数年で飛躍的に向上しましたが、騒音の多い環境や専門用語が飛び交う会議ではまだ改善の余地があります。",
        "引っ越しの手続きでは、住民票の異動や郵便物の転送届だけでなく、電気やガス、インターネット回線の契約変更も忘れずに確認しましょう。",
        "海辺の町で育ったせいか、波の音を聞くだけで心が落ち着きます。特に夕暮れ時の静かな砂浜は、何度見ても飽きることがありません。",
        "データベースのインデックスを適切に設計すると検索処理は大幅に高速化されますが、更新時の書き込みコストとのバランスを考える必要があります。",
        "昨日の夕方から降り続いた雨は夜半に上がり、今朝は庭の紫陽花の葉にたくさんの水滴が光っていました。",
        "この資料の翻訳作業は半分ほど終わりました。専門用語の表記ゆれを統一してから、明日の午前中に最終版を提出いたします。",
        "美術館の企画展では、江戸時代の浮世絵から現代のデジタルアートまで幅広い作品が展示されており、色の使い方の違いがとても興味深かったです。",
    ]

    return {
        "english_prose": english_prose,
        "code": code,
        "structured": structured,
        "japanese": japanese,
    }


# ---------------------------------------------------------------------------
# Custom bucket loading (.txt and .jsonl)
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
    """Load calibration text samples from a .txt or .jsonl file."""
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
        # Prefer paragraph blocks separated by blank lines so multi-line snippets stay intact;
        # fall back to non-empty lines if the file has no blank lines.
        blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n", raw) if b.strip()]
        if len(blocks) > 1:
            return blocks
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if len(lines) > 1:
            return lines
        return [raw.strip()] if raw.strip() else []

    raise ValueError(f"Unsupported bucket file extension '{suffix}' for {path} (expected .txt or .jsonl)")


def load_buckets(
    bucket_specs: Optional[Sequence[str]],
    buckets_dir: Optional[str],
    jsonl_field: str,
    max_samples_per_bucket: Optional[int],
) -> Dict[str, List[str]]:
    """Load custom buckets from CLI flags, or return built-in synthetic buckets."""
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
                raise ValueError(f"Invalid --bucket '{spec}'. Expected format NAME=PATH.")
            name, path_str = spec.split("=", 1)
            name = name.strip()
            path_str = path_str.strip()
            if not name:
                raise ValueError(f"Empty bucket name in --bucket '{spec}'.")
            buckets[name] = load_texts_from_file(Path(path_str), jsonl_field=jsonl_field)

    if not buckets:
        buckets = build_synthetic_buckets()

    if max_samples_per_bucket is not None:
        if max_samples_per_bucket <= 0:
            raise ValueError("--max-samples-per-bucket must be a positive integer.")
        buckets = {k: v[:max_samples_per_bucket] for k, v in buckets.items()}

    for name, texts in buckets.items():
        if not texts:
            raise ValueError(f"Bucket '{name}' contains 0 non-empty text samples.")

    return buckets


# ---------------------------------------------------------------------------
# Model inspection & streaming forward pre-hook profiler
# ---------------------------------------------------------------------------

def resolve_device_and_dtype(device_arg: str, dtype_arg: str) -> Tuple[torch.device, torch.dtype]:
    """Select execution device and precision (BF16 on Ampere+, FP16 on older GPUs like V100)."""
    if device_arg == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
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
            # SM >= 8.0 (Ampere/Ada/Hopper) has native BF16; SM 7.x (V100/T4) uses FP16.
            if major >= 8 and torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            else:
                dtype = torch.float16
        else:
            dtype = torch.float32
    else:
        dtype = dtype_map[dtype_arg.lower()]

    return device, dtype


def get_mlp_down_projections(model: torch.nn.Module) -> List[torch.nn.Module]:
    """Locate `layer.mlp.down_proj` across all transformer decoder layers."""
    layers = None
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "layers"):
        layers = model.layers

    if layers is None or len(layers) == 0:
        raise RuntimeError(
            f"Could not find transformer layers on model class {type(model).__name__}. "
            "Expected `model.model.layers[i].mlp.down_proj`."
        )

    down_projs: List[torch.nn.Module] = []
    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        down_proj = getattr(mlp, "down_proj", None) if mlp is not None else None
        if down_proj is None or not hasattr(down_proj, "weight"):
            raise RuntimeError(
                f"Layer {idx} ({type(layer).__name__}) does not expose `mlp.down_proj.weight`."
            )
        down_projs.append(down_proj)
    return down_projs


def compute_down_proj_col_norms(down_projs: Sequence[torch.nn.Module]) -> np.ndarray:
    """Compute float32 L2 norms of columns W_down[:, i] once per layer.

    `nn.Linear.weight` has shape [hidden_size, intermediate_size], so dim=0 is
    the column vector for each intermediate neuron i.
    """
    norms = []
    with torch.no_grad():
        for dp in down_projs:
            w_fp32 = dp.weight.detach().to(dtype=torch.float32)
            col_norm = torch.linalg.vector_norm(w_fp32, ord=2, dim=0)
            norms.append(col_norm.cpu().numpy().astype(np.float32, copy=False))
    return np.stack(norms, axis=0)


class StreamingMLPProfiler:
    """Registers forward pre-hooks on `layer.mlp.down_proj` and streams float32 stats."""

    def __init__(self, down_projs: Sequence[torch.nn.Module], threshold: float) -> None:
        self.down_projs = list(down_projs)
        self.num_layers = len(self.down_projs)
        self.intermediate_size = int(self.down_projs[0].weight.shape[1])
        self.hidden_size = int(self.down_projs[0].weight.shape[0])
        self.threshold = float(threshold)

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._current_mask: Optional[torch.Tensor] = None
        self._sum_abs: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self._fire_count: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self._token_counts: List[int] = [0] * self.num_layers

    def reset_accumulators(self) -> None:
        self._sum_abs = [None] * self.num_layers
        self._fire_count = [None] * self.num_layers
        self._token_counts = [0] * self.num_layers

    def set_batch_mask(self, attention_mask: Optional[torch.Tensor]) -> None:
        if attention_mask is None:
            self._current_mask = None
        else:
            self._current_mask = attention_mask.to(dtype=torch.bool)

    def _make_pre_hook(self, layer_idx: int):
        def pre_hook(_module: torch.nn.Module, args: Tuple[object, ...]) -> None:
            if not args or not torch.is_tensor(args[0]):
                return
            x: torch.Tensor = args[0]  # [batch, seq_len, intermediate_size]
            mask = self._current_mask

            if mask is not None:
                if mask.device != x.device:
                    mask = mask.to(device=x.device, non_blocking=True)
                if x.ndim == 3 and mask.shape == x.shape[:2]:
                    active = x[mask]
                elif x.ndim == 2 and mask.numel() == x.shape[0]:
                    active = x[mask.reshape(-1)]
                else:
                    active = x.reshape(-1, x.shape[-1])
            else:
                active = x.reshape(-1, x.shape[-1])

            n_tokens = int(active.shape[0])
            if n_tokens == 0:
                return

            # Convert to float32 before thresholding and summation to avoid precision drift.
            abs_act = active.detach().to(dtype=torch.float32).abs()
            batch_sum = abs_act.sum(dim=0, dtype=torch.float32)
            batch_fires = (abs_act > self.threshold).sum(dim=0, dtype=torch.int64)

            if self._sum_abs[layer_idx] is None:
                self._sum_abs[layer_idx] = batch_sum
                self._fire_count[layer_idx] = batch_fires
            else:
                self._sum_abs[layer_idx].add_(batch_sum)
                self._fire_count[layer_idx].add_(batch_fires)
            self._token_counts[layer_idx] += n_tokens

        return pre_hook

    def __enter__(self) -> "StreamingMLPProfiler":
        self._handles = [
            dp.register_forward_pre_hook(self._make_pre_hook(idx))
            for idx, dp in enumerate(self.down_projs)
        ]
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._current_mask = None
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def harvest_bucket(self, bucket_name: str) -> Tuple[np.ndarray, np.ndarray, int]:
        """Return (sum_abs [L, I] float32, fire_count [L, I] int64, total_tokens)."""
        if any(t is None for t in self._sum_abs):
            raise RuntimeError(f"Bucket '{bucket_name}' produced no activations on one or more layers.")

        unique_counts = set(self._token_counts)
        if len(unique_counts) != 1:
            print(
                f"  [warn] Bucket '{bucket_name}' saw varying token counts across layers: "
                f"min={min(unique_counts)}, max={max(unique_counts)}",
                file=sys.stderr,
            )

        sum_abs_np = np.stack(
            [t.detach().cpu().numpy().astype(np.float32, copy=False) for t in self._sum_abs],
            axis=0,
        )
        fire_count_np = np.stack(
            [t.detach().cpu().numpy().astype(np.int64, copy=False) for t in self._fire_count],
            axis=0,
        )
        if not np.isfinite(sum_abs_np).all():
            print(
                f"  [warn] Non-finite activations detected in bucket '{bucket_name}'. "
                "Consider running with --dtype bfloat16 or --dtype float32.",
                file=sys.stderr,
            )
        return sum_abs_np, fire_count_np, self._token_counts[0]


# ---------------------------------------------------------------------------
# Metrics, rankings, overlap, and reporting
# ---------------------------------------------------------------------------

def top_k_count(num_neurons: int, fraction: float) -> int:
    return max(1, min(num_neurons, int(round(num_neurons * fraction))))


def compute_bucket_metrics(
    sum_abs: np.ndarray,
    fire_count: np.ndarray,
    total_tokens: int,
    w_down_col_norm: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute per-layer per-neuron metrics and descending rank order."""
    denom = float(max(total_tokens, 1))
    mean_abs_act = (sum_abs / denom).astype(np.float32, copy=False)
    fire_freq = (fire_count.astype(np.float64) / denom).astype(np.float32, copy=False)
    weighted_contrib = (mean_abs_act * w_down_col_norm).astype(np.float32, copy=False)

    # Descending order by weighted_contrib (stable sort for deterministic ties).
    rank_order = np.argsort(-weighted_contrib, axis=1, kind="stable").astype(np.int32, copy=False)

    return {
        "mean_abs_act": mean_abs_act,
        "fire_freq": fire_freq,
        "weighted_contrib": weighted_contrib,
        "rank_order": rank_order,
    }


def contrib_capture_for_layer(
    weighted_contrib_row: np.ndarray,
    rank_order_row: np.ndarray,
    fractions: Sequence[float] = TOP_K_FRACTIONS,
) -> Dict[str, float]:
    """Return fraction of total weighted_contrib captured by top-k% neurons."""
    total = float(np.sum(weighted_contrib_row, dtype=np.float64))
    n = int(weighted_contrib_row.shape[0])
    sorted_vals = weighted_contrib_row[rank_order_row].astype(np.float64, copy=False)
    cumsum = np.cumsum(sorted_vals)

    out: Dict[str, float] = {}
    for frac in fractions:
        key = f"top_{int(round(frac * 100))}pct"
        if total <= 0.0:
            out[key] = 0.0
        else:
            k = top_k_count(n, frac)
            out[key] = float(cumsum[k - 1] / total)
    return out


def jaccard_top_k(rank_a: np.ndarray, rank_b: np.ndarray, k: int) -> float:
    """Compute Jaccard similarity |A cap B| / |A cup B| for top-k neuron index sets."""
    top_a = rank_a[:k]
    top_b = rank_b[:k]
    inter = int(np.intersect1d(top_a, top_b, assume_unique=True).size)
    union = 2 * k - inter
    return float(inter / union) if union > 0 else 0.0


def build_summary(
    *,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    threshold: float,
    max_length: int,
    batch_size: int,
    bucket_names: Sequence[str],
    bucket_sample_counts: Dict[str, int],
    bucket_token_counts: Dict[str, int],
    global_token_count: int,
    reference_bucket: str,
    global_metrics: Dict[str, np.ndarray],
    bucket_metrics: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, object]:
    """Assemble the human-readable summary dictionary for JSON output and terminal display."""
    other_buckets = [b for b in bucket_names if b != reference_bucket]
    k25 = top_k_count(intermediate_size, 0.25)

    per_layer_rows: List[Dict[str, object]] = []
    # Accumulators for model-wide averages across layers.
    pairwise_layer_vals: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        f"top_{int(round(f * 100))}pct": {
            b1: {b2: [] for b2 in bucket_names} for b1 in bucket_names
        }
        for f in JACCARD_FRACTIONS
    }

    for layer_idx in range(num_layers):
        g_cap = contrib_capture_for_layer(
            global_metrics["weighted_contrib"][layer_idx],
            global_metrics["rank_order"][layer_idx],
        )
        b_caps = {
            b: contrib_capture_for_layer(
                bucket_metrics[b]["weighted_contrib"][layer_idx],
                bucket_metrics[b]["rank_order"][layer_idx],
            )
            for b in bucket_names
        }

        ref_rank = bucket_metrics[reference_bucket]["rank_order"][layer_idx]
        j25_vs_ref = {
            b: jaccard_top_k(ref_rank, bucket_metrics[b]["rank_order"][layer_idx], k25)
            for b in other_buckets
        }

        pairwise_top25: Dict[str, Dict[str, float]] = {}
        for f in JACCARD_FRACTIONS:
            fkey = f"top_{int(round(f * 100))}pct"
            kf = top_k_count(intermediate_size, f)
            for b1 in bucket_names:
                r1 = bucket_metrics[b1]["rank_order"][layer_idx]
                for b2 in bucket_names:
                    val = 1.0 if b1 == b2 else jaccard_top_k(r1, bucket_metrics[b2]["rank_order"][layer_idx], kf)
                    pairwise_layer_vals[fkey][b1][b2].append(val)
                    if f == 0.25:
                        pairwise_top25.setdefault(b1, {})[b2] = round(val, 6)

        g_fire = global_metrics["fire_freq"][layer_idx]
        mean_fire = float(np.mean(g_fire, dtype=np.float64))
        dead_frac = float(np.mean(g_fire == 0.0, dtype=np.float64))
        top10_ids = [int(i) for i in global_metrics["rank_order"][layer_idx][:10]]

        per_layer_rows.append(
            {
                "layer": layer_idx,
                "global_contrib_capture": {k: round(v, 6) for k, v in g_cap.items()},
                "bucket_contrib_capture": {
                    b: {k: round(v, 6) for k, v in caps.items()} for b, caps in b_caps.items()
                },
                "top25_jaccard_vs_reference": {b: round(v, 6) for b, v in j25_vs_ref.items()},
                "pairwise_jaccard_top25": pairwise_top25,
                "global_mean_fire_freq": round(mean_fire, 6),
                "global_dead_neuron_frac": round(dead_frac, 6),
                "global_top10_neuron_ids": top10_ids,
            }
        )

    cap_keys = [f"top_{int(round(f * 100))}pct" for f in TOP_K_FRACTIONS]
    avg_global_cap = {
        k: round(float(np.mean([row["global_contrib_capture"][k] for row in per_layer_rows])), 6)
        for k in cap_keys
    }
    avg_bucket_cap = {
        b: {
            k: round(float(np.mean([row["bucket_contrib_capture"][b][k] for row in per_layer_rows])), 6)
            for k in cap_keys
        }
        for b in bucket_names
    }
    avg_j25_vs_ref = {
        b: round(float(np.mean([row["top25_jaccard_vs_reference"][b] for row in per_layer_rows])), 6)
        for b in other_buckets
    }
    avg_pairwise = {
        fkey: {
            b1: {b2: round(float(np.mean(vals)), 6) for b2, vals in row_map.items()}
            for b1, row_map in mat.items()
        }
        for fkey, mat in pairwise_layer_vals.items()
    }
    avg_fire = round(float(np.mean([row["global_mean_fire_freq"] for row in per_layer_rows])), 6)
    avg_dead = round(float(np.mean([row["global_dead_neuron_frac"] for row in per_layer_rows])), 6)

    return {
        "model": model_name,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "threshold": threshold,
        "max_length": max_length,
        "batch_size": batch_size,
        "global_num_tokens": global_token_count,
        "reference_bucket": reference_bucket,
        "buckets": {
            b: {
                "num_samples": bucket_sample_counts[b],
                "num_tokens": bucket_token_counts[b],
            }
            for b in bucket_names
        },
        "model_average": {
            "global_contrib_capture": avg_global_cap,
            "bucket_contrib_capture": avg_bucket_cap,
            "top25_jaccard_vs_reference": avg_j25_vs_ref,
            "pairwise_jaccard": avg_pairwise,
            "global_mean_fire_freq": avg_fire,
            "global_dead_neuron_frac": avg_dead,
        },
        "per_layer": per_layer_rows,
    }


def format_terminal_table(summary: Dict[str, object]) -> str:
    """Format a clean terminal summary table of global trunk capture and domain overlap."""
    ref_bucket = str(summary["reference_bucket"])
    per_layer = summary["per_layer"]
    model_avg = summary["model_average"]
    other_buckets = list(model_avg["top25_jaccard_vs_reference"].keys())

    # Build column headers and widths.
    headers = ["Layer", "Top10%", "Top25%", "Top50%", "Top75%", "Fire%"]
    j_headers = [f"J25:{b[:10]}" for b in other_buckets]
    all_headers = headers + j_headers

    col_widths = [max(len(h), 7) for h in all_headers]
    col_widths[0] = 5  # "Layer" / "AVG"

    def fmt_row(label: str, g_cap: Dict[str, float], fire: float, j_map: Dict[str, float]) -> str:
        vals = [
            f"{label:>{col_widths[0]}}",
            f"{g_cap['top_10pct'] * 100:>{col_widths[1] - 1}.1f}%",
            f"{g_cap['top_25pct'] * 100:>{col_widths[2] - 1}.1f}%",
            f"{g_cap['top_50pct'] * 100:>{col_widths[3] - 1}.1f}%",
            f"{g_cap['top_75pct'] * 100:>{col_widths[4] - 1}.1f}%",
            f"{fire * 100:>{col_widths[5] - 1}.1f}%",
        ]
        for idx, b in enumerate(other_buckets):
            w = col_widths[len(headers) + idx]
            vals.append(f"{j_map[b]:>{w}.3f}")
        return "  ".join(vals)

    header_line = "  ".join(f"{h:>{w}}" for h, w in zip(all_headers, col_widths))
    rule = "-" * len(header_line)

    lines = [
        "",
        f"MLP Trunk Profile: {summary['model']} "
        f"(layers={summary['num_layers']}, d_ff={summary['intermediate_size']}, "
        f"d_model={summary['hidden_size']}, dtype={summary['dtype']}, "
        f"threshold={summary['threshold']})",
        f"TopX% = % of total global weighted_contrib captured by top X% neurons | "
        f"J25:<bucket> = Jaccard(top-25% {ref_bucket}, top-25% <bucket>)",
        rule,
        header_line,
        rule,
    ]

    for row in per_layer:
        lines.append(
            fmt_row(
                f"L{row['layer']:02d}",
                row["global_contrib_capture"],
                row["global_mean_fire_freq"],
                row["top25_jaccard_vs_reference"],
            )
        )

    lines.append(rule)
    lines.append(
        fmt_row(
            "AVG",
            model_avg["global_contrib_capture"],
            model_avg["global_mean_fire_freq"],
            model_avg["top25_jaccard_vs_reference"],
        )
    )
    lines.append(rule)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main profiling driver
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    trust_remote_code: bool = False,
):
    """Load tokenizer and causal LM with minimal dependencies."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.pad_token_id = 0
    # Right padding keeps real tokens at standard 0..L-1 RoPE positions;
    # padded positions are masked out in the down_proj forward pre-hook.
    tokenizer.padding_side = "right"

    load_kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": trust_remote_code,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    except TypeError:
        # Compatibility fallback for future transformers versions renaming torch_dtype -> dtype.
        load_kwargs.pop("torch_dtype")
        load_kwargs["dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    model.to(device)
    model.eval()
    return model, tokenizer


def run_profiling(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    device, dtype = resolve_device_and_dtype(args.device, args.dtype)
    buckets = load_buckets(
        bucket_specs=args.bucket,
        buckets_dir=args.buckets_dir,
        jsonl_field=args.jsonl_field,
        max_samples_per_bucket=args.max_samples_per_bucket,
    )
    bucket_names = list(buckets.keys())

    if args.reference_bucket is not None:
        if args.reference_bucket not in buckets:
            raise ValueError(
                f"--reference-bucket '{args.reference_bucket}' not found in buckets: {bucket_names}"
            )
        reference_bucket = args.reference_bucket
    elif "english_prose" in buckets:
        reference_bucket = "english_prose"
    else:
        reference_bucket = bucket_names[0]

    print(f"Loading model '{args.model}' on {device} ({str(dtype).replace('torch.', '')})...")
    model, tokenizer = load_model_and_tokenizer(
        args.model,
        device=device,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    )

    down_projs = get_mlp_down_projections(model)
    num_layers = len(down_projs)
    hidden_size = int(down_projs[0].weight.shape[0])
    intermediate_size = int(down_projs[0].weight.shape[1])
    print(
        f"Hooked {num_layers} layers | hidden_size={hidden_size}, "
        f"intermediate_size={intermediate_size}, threshold={args.threshold}"
    )

    print("Computing down_proj column L2 norms in float32...")
    w_down_col_norm = compute_down_proj_col_norms(down_projs)

    bucket_sum_abs: Dict[str, np.ndarray] = {}
    bucket_fire_count: Dict[str, np.ndarray] = {}
    bucket_token_counts: Dict[str, int] = {}
    bucket_sample_counts: Dict[str, int] = {b: len(texts) for b, texts in buckets.items()}

    with StreamingMLPProfiler(down_projs, threshold=args.threshold) as profiler:
        with torch.no_grad():
            for b_idx, b_name in enumerate(bucket_names, start=1):
                texts = buckets[b_name]
                profiler.reset_accumulators()
                tb0 = time.perf_counter()
                total_samples = len(texts)

                for start in range(0, total_samples, args.batch_size):
                    batch_texts = texts[start : start + args.batch_size]
                    enc = tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=args.max_length,
                    )
                    input_ids = enc["input_ids"].to(device, non_blocking=True)
                    attention_mask = enc["attention_mask"].to(device, non_blocking=True)

                    profiler.set_batch_mask(attention_mask)
                    try:
                        model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        )
                    finally:
                        profiler.set_batch_mask(None)

                sum_abs, fire_count, n_tokens = profiler.harvest_bucket(b_name)
                bucket_sum_abs[b_name] = sum_abs
                bucket_fire_count[b_name] = fire_count
                bucket_token_counts[b_name] = n_tokens

                elapsed = time.perf_counter() - tb0
                print(
                    f"  [{b_idx}/{len(bucket_names)}] {b_name:<16s} | "
                    f"samples={total_samples:<4d} | tokens={n_tokens:<7d} | {elapsed:.2f}s"
                )

    # Aggregate global statistics across all tokens from all buckets.
    global_token_count = int(sum(bucket_token_counts.values()))
    global_sum_abs = np.sum(
        [bucket_sum_abs[b].astype(np.float64) for b in bucket_names], axis=0
    ).astype(np.float32)
    global_fire_count = np.sum(
        [bucket_fire_count[b] for b in bucket_names], axis=0, dtype=np.int64
    )

    global_metrics = compute_bucket_metrics(
        global_sum_abs, global_fire_count, global_token_count, w_down_col_norm
    )
    bucket_metrics = {
        b: compute_bucket_metrics(
            bucket_sum_abs[b], bucket_fire_count[b], bucket_token_counts[b], w_down_col_norm
        )
        for b in bucket_names
    }

    summary = build_summary(
        model_name=args.model,
        device=device,
        dtype=dtype,
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        threshold=args.threshold,
        max_length=args.max_length,
        batch_size=args.batch_size,
        bucket_names=bucket_names,
        bucket_sample_counts=bucket_sample_counts,
        bucket_token_counts=bucket_token_counts,
        global_token_count=global_token_count,
        reference_bucket=reference_bucket,
        global_metrics=global_metrics,
        bucket_metrics=bucket_metrics,
    )

    # Save raw numpy arrays to mlp_profile_stats.npz and summary to mlp_profile_summary.json.
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "mlp_profile_stats.npz"
    json_path = out_dir / "mlp_profile_summary.json"

    npz_payload: Dict[str, np.ndarray] = {
        "bucket_names": np.array(bucket_names, dtype=str),
        "bucket_token_counts": np.array([bucket_token_counts[b] for b in bucket_names], dtype=np.int64),
        "global_token_count": np.array(global_token_count, dtype=np.int64),
        "threshold": np.array(args.threshold, dtype=np.float32),
        "w_down_col_norm": w_down_col_norm,
        "global__mean_abs_act": global_metrics["mean_abs_act"],
        "global__fire_freq": global_metrics["fire_freq"],
        "global__weighted_contrib": global_metrics["weighted_contrib"],
        "global__rank_order": global_metrics["rank_order"],
    }
    for b in bucket_names:
        m = bucket_metrics[b]
        npz_payload[f"bucket__{b}__mean_abs_act"] = m["mean_abs_act"]
        npz_payload[f"bucket__{b}__fire_freq"] = m["fire_freq"]
        npz_payload[f"bucket__{b}__weighted_contrib"] = m["weighted_contrib"]
        npz_payload[f"bucket__{b}__rank_order"] = m["rank_order"]

    np.savez(npz_path, **npz_payload)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(format_terminal_table(summary))
    total_elapsed = time.perf_counter() - t_start
    print(f"\nSaved raw stats : {npz_path.resolve()}")
    print(f"Saved summary   : {json_path.resolve()}")
    print(f"Total tokens    : {global_token_count:,} across {len(bucket_names)} buckets in {total_elapsed:.2f}s")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile per-neuron MLP activation & weighted contribution across transformer layers."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-0.5B",
        help="Hugging Face model ID or local path (default: Qwen/Qwen2.5-0.5B).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="Absolute activation threshold for fire_freq (default: 0.05).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length for tokenization (default: 512).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size per forward pass (default: 4).",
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
        "--bucket",
        action="append",
        default=None,
        metavar="NAME=PATH",
        help="Custom calibration bucket (.txt or .jsonl). Repeatable, e.g. --bucket code=code.jsonl.",
    )
    parser.add_argument(
        "--buckets-dir",
        type=str,
        default=None,
        help="Optional directory of .txt / .jsonl files (filename stem used as bucket name).",
    )
    parser.add_argument(
        "--jsonl-field",
        type=str,
        default="text",
        help="JSON key to extract from .jsonl files (default: text, with common fallbacks).",
    )
    parser.add_argument(
        "--max-samples-per-bucket",
        type=int,
        default=None,
        help="Optional cap on number of text samples processed per bucket.",
    )
    parser.add_argument(
        "--reference-bucket",
        type=str,
        default=None,
        help="Bucket used as reference for terminal J25 overlap columns (default: english_prose or first bucket).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Directory to write mlp_profile_stats.npz and mlp_profile_summary.json (default: current directory).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True to AutoTokenizer/AutoModelForCausalLM.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_profiling(args)


if __name__ == "__main__":
    main()
