# MLP Trunk Slicing for `llama.cpp`

**Offline MLP weight permutation + zero-copy `ggml_view_2d` prefix slicing + opt-in single-token confidence fallback for memory-bandwidth-bound LLM inference.**

---

## Thesis

Single-token autoregressive decoding (`tg`) in dense decoder LLMs is memory-bandwidth bound, and ~79% of the weights streamed per token in `Qwen2.5-7B-Q4_K_M` (`3.45 GB` of `4.37 GB` streamed per step) live inside the three SwiGLU MLP projections (`gate_proj`, `up_proj`, `down_proj`).

Because SwiGLU MLPs are invariant to simultaneous permutation of intermediate neurons (`gate_proj` rows, `up_proj` rows, and `down_proj` columns), we can:

1. **Profile** each intermediate neuron's output-weighted contribution (`mean(|a_i|) * ||W_down[:, i]||_2`) offline across calibration domains.
2. **Permute** each layer's MLP weights once offline so the highest-contribution ("hot trunk") neurons sit in the contiguous prefix `[0 .. active_k)` and the lowest-contribution ("cold tail") neurons sit in `[active_k .. n_ff)`, snapped to GGUF K-quant super-block boundaries (`256`).
3. **Slice with zero-copy `ggml_view_2d` in stock `llama.cpp`** — skipping the cold tail bytes entirely during matmul without changing GGUF file formats, tensor layouts, or CUDA/CPU matmul kernels — achieving near-1:1 scaling against the theoretical memory-bandwidth ceiling.
4. **Keep the cold tail intact in memory** behind `active_k`, enabling an opt-in single-token **confidence fallback** (`LLAMA_TRUNK_FALLBACK_PROB`): if top-1 softmax probability drops below a threshold on an uncertain token, roll back that single KV-cache position and re-run that token through the full unsliced `n_ff` weights.

---

## Model Compatibility

Because simultaneous permutation of the intermediate MLP dimension (`d_ff`) is a structural property of the feed-forward block, this technique applies generally to any dense decoder LLM using a SwiGLU / gated MLP (`gate_proj`, `up_proj`, `down_proj` — e.g., Llama 3.x, Qwen 2.5/3, Mistral, Gemma 2/3, DeepSeek dense models, Yi):

- **Tested end-to-end:** `Qwen/Qwen2.5-7B` (`28` layers, `d_ff = 18944`, `Q4_K_M`) is the only model profiled, permuted, quantized, and benchmarked end-to-end so far.
- **Other dense SwiGLU models:** Any dense model whose Hugging Face checkpoint exposes `model.layers[i].mlp.{gate_proj,up_proj,down_proj}` and whose `llama.cpp` graph passes `ffn_gate`, `ffn_up`, and `ffn_down` through `build_ffn` with `LLM_FFN_PAR` is expected to work directly, though none have been benchmarked yet.
- **Two-matrix MLPs & MoE:** Standard two-matrix GELU/ReLU FFNs share the same permutation invariance on `up_proj` rows and `down_proj` columns, and MoE models share the same property per expert — however, the scripts and `llama.cpp` patch in this repository target dense SwiGLU models only.

---

## Numerical Precision Note

Permuting `gate_proj` rows, `up_proj` rows, and `down_proj` columns is **mathematically invariant under exact arithmetic**, but **not bit-identical ("lossless")** under IEEE-754 floating point because reordering `down_proj` columns changes the reduction order of `n_ff` products inside GEMM/GEMV kernels.

Measured on `Qwen/Qwen2.5-7B` before any slicing (`verify_and_permute_mlp.py`, 264 tokens across 4 domains, FP32):

- `max_abs_logit_diff`: `1.38e-4`
- `mean_abs_logit_diff`: `3.82e-6`
- `mean_KL(P_orig || P_perm)`: `9.22e-10`
- `top1_agreement`: `100.0%`

---

## Observed Sparsity Structure (`Qwen/Qwen2.5-7B`)

Profiling `Qwen/Qwen2.5-7B` (`28` layers, `d_ff = 18944`, `threshold = 0.05`, 7,126 tokens across `english_prose`, `code`, `structured`, and `japanese`) revealed a strong **U-shaped concentration profile**:

- **Early bookends (L0–L2):** `20.9%–40.7%` completely dead neurons (`|a_i| <= 0.05` across the calibration set). Layer 1 alone has `40.7%` dead neurons, with the top 50% capturing `93.9%` of weighted contribution and the top 75% capturing `100.0%`.
- **Shoulders (L3–L5, L26–L27):** Heavily skewed (`L03` top-50% = `80.0%`, `L27` top-50% = `82.1%`).
- **Middle layers (L6–L25):** Flatter globally (`L14` top-50% = `58.5%`, top-75% = `80.7%`) with strong domain specialization (model-wide mean top-25% Jaccard overlap: `code` vs. `structured` = `0.508`, `english_prose` vs. `japanese` = `0.363`, `english_prose` vs. `code` = `0.287`).

---

## Benchmarks

### 1. Static Prefix-Slicing Throughput (`llama-bench`, `Qwen2.5-7B-Q4_K_M`, `-p 512 -n 128`)

All runs use the exact same permuted GGUF (`qwen2.5-7b-permuted-q4_k_m.gguf`, `4.37 GB` streamed per decode token excluding `token_embd`, of which `3.45 GB` / `79.0%` is MLP weights) with `LLAMA_TRUNK_FALLBACK_PROB=0.0`.

- **GPU:** NVIDIA GeForce RTX 4070 Ti SUPER (16 GB GDDR6X), CUDA 13.5 (`-ngl 99 -r 3`)
- **CPU:** Intel Core i9-14900KS, AVX2/FMA/F16C (`-ngl 0 --repack 0 -nopo 1 -r 2` — un-repacked on both baseline and sliced for strict kernel parity)

| Schedule | Layer `active_k` (256-aligned) | MLP Skipped | Streamed Bytes Skipped | Theoretical BW Ceiling | GPU `tg128` (t/s) | GPU `pp512` (t/s) | CPU `tg128` (t/s) | CPU `pp512` (t/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | `L0-27: 18944` | `0.00%` | `0.00%` (`0.00 GB`) | `+0.00%` | `119.21 ± 0.44` (`+0.00%`) | `7229.2 ± 194.8` | `15.16 ± 0.12` (`+0.00%`) | `119.85 ± 0.26` |
| `bookends_conservative` | `L0-2: 14336`, `L3-5/26-27: 16128`, `L6-25: 18944` | `5.26%` | `4.33%` (`0.19 GB`) | `+4.53%` | `123.44 ± 1.98` (**`+3.55%`**) | `7368.3 ± 291.5` | `15.79 ± 0.01` (**`+4.15%`**) | `126.29 ± 0.64` |
| `bookends_aggressive` | `L0-2: 9472`, `L3-5/26-27: 14336`, `L6-25: 18944` | `9.70%` | `8.01%` (`0.35 GB`) | `+8.71%` | `126.54 ± 1.24` (**`+6.15%`**) | `7827.9 ± 106.6` | `16.38 ± 0.09` (**`+8.09%`**) | `130.99 ± 0.77` |
| `bookends_plus_mid75` | `L0-2: 9472`, `L3-27: 14336` | `27.08%` | `21.55%` (`0.94 GB`) | `+27.46%` | `145.91 ± 2.36` (**`+22.40%`**) | `8841.1 ± 158.2` | `18.87 ± 0.00` (**`+24.47%`**) | `156.13 ± 0.40` |

Across all three schedules, stock `ggml_view_2d` slicing captures **89%–93%** of the theoretical bandwidth ceiling on CPU and **71%–82%** on GPU without any custom sparse kernels.

#### Cross-Hardware Validation (`bookends_plus_mid75`, `27.08%` MLP / `21.55%` streamed bytes skipped, `+27.46%` BW ceiling)

Validated across 4 memory subsystems (`llama-bench -p 512 -n 128`, same `qwen2.5-7b-permuted-q4_k_m.gguf` checkpoint; CPU runs use `-ngl 0 --repack 0 -nopo 1`):

| Hardware (Memory / Arch) | Baseline `tg128` | Sliced `tg128` | `tg128` Speedup | Baseline `pp512` | Sliced `pp512` | `pp512` Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 4070 Ti SUPER** (16 GB GDDR6X, SM 8.9) | `119.21 ± 0.44` | `145.91 ± 2.36` | **`+22.40%`** | `7229.2 ± 194.8` | `8841.1 ± 158.2` | **`+22.30%`** |
| **Tesla V100-PCIE-32GB** (32 GB HBM2, SM 7.0) | `112.13 ± 0.07` | `133.86 ± 0.09` | **`+19.38%`** | `2646.5 ± 66.3` | `3397.1 ± 41.5` | **`+28.36%`** |
| **Intel Core i9-14900KS** (DDR5, AVX2) | `15.16 ± 0.12` | `18.87 ± 0.00` | **`+24.47%`** | `119.85 ± 0.26` | `156.13 ± 0.40` | **`+30.27%`** |
| **AMD Ryzen 9 5900X** (DDR4, AVX2) | `6.88 ± 0.19` | `8.17 ± 0.23` | **`+18.75%`** | `105.62 ± 2.37` | `132.48 ± 12.42` | **`+25.43%`** |

*(On Volta SM 7.0, `pp512` runs via cuBLAS FP16 Tensor Cores using the patch's strided `QK_K` dequantizer in `convert.cu`, while `tg128` runs via DP4A `mmvq`.)*

#### Held-Out Quality vs. Skip Rate (`verify_and_permute_mlp.py`, FP32 pre-quantization)

| Schedule | MLP Skipped | Overall PPL | `code` PPL | `structured` PPL | `english_prose` PPL | `japanese` PPL | Mean KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | `0.00%` | `5.74` | `1.89` | `6.23` | `44.97` | `11.66` | `0.000` |
| `bookends_conservative` | `5.26%` | `6.01` | `1.91` | `6.53` | `51.94` | `12.11` | `0.039` |
| `bookends_aggressive` | `9.70%` | `6.28` | `1.92` | `6.65` | `56.62` | `14.14` | `0.077` |
| `bookends_plus_mid75` | `27.08%` | `7.12` | `2.02` | `7.34` | `83.64` | `16.06` | `0.228` |

---

### 2. Confidence Fallback Smoke Test (`--trunk-fallback-prob 0.5`)

Tested on `qwen2.5-7b-permuted-q4_k_m.gguf` (`bookends_plus_mid75`, RTX 4070 Ti SUPER, `-ngl 99 -no-cnv --temp 0 -n 96`, wall-clock eval timing includes all fallback retries):

| Prompt Domain | Mode | Decode Speed | Telemetry (`stderr`) | Output Behavior |
| --- | --- | ---: | --- | --- |
| **English prose** | 1. Static full baseline | `119.46 t/s` (`8.37 ms/tok`) | — | Coherent explanation of water vs. air specific heat |
| **English prose** | 2. Static sliced (`fallback=0.0`) | `146.29 t/s` (`6.84 ms/tok`, `+22.5%`) | — | Degenerated into a 7× repetition loop |
| **English prose** | 3. Sliced + fallback (`0.5`) | `97.59 t/s` (`10.25 ms/tok`, `-18.3%`) | `total=95 fast=67 (70.5%) fallback=28 (29.5%) threshold=0.5000` | **Broke repetition loop**; coherent water vs. air heat capacity prose |
| **Python code** | 1. Static full baseline | `119.52 t/s` (`8.37 ms/tok`) | — | Clean `merged = []`, `i, j = 0, 0`, `while` merge |
| **Python code** | 2. Static sliced (`fallback=0.0`) | `144.90 t/s` (`6.90 ms/tok`, `+21.2%`) | — | Working merge, slightly more verbose (`n, m, result`) |
| **Python code** | 3. Sliced + fallback (`0.5`) | **`128.65 t/s`** (`7.77 ms/tok`, **`+7.6%`**) | `total=95 fast=92 (96.8%) fallback=3 (3.2%) threshold=0.5000` | **Recovered baseline's clean `merged`/`i, j` code** while staying net faster than full baseline |

---

## Prior Art & How This Differs

This work builds directly on insights from contextual activation sparsity and structured pruning, with a different systems trade-off:

- **Contextual / Activation Sparsity — Deja Vu (Liu et al., 2023), CATS (Lee et al., 2024), PowerInfer (Song et al., 2024):** Predict active neurons per token using auxiliary MLP predictors or activation thresholds, then execute sparse matmuls or hybrid CPU/GPU placement. These can achieve high per-token sparsity in middle layers, but require training/storing predictor networks and maintaining custom sparse/gather kernels (and break standard contiguous K-quant super-block access patterns).
- **Structured Pruning (e.g., SliceGPT, ShortGPT, LLM-Pruner):** Permanently deletes width or layers offline (often followed by recovery fine-tuning). Fast at inference, but the pruned capacity is gone forever when the model hits an out-of-distribution or high-entropy token.
- **This Approach (Offline Permutation + Zero-Copy Prefix Slicing + Intact Tail Fallback):**
  - **Zero custom kernels or format changes:** Because hot neurons are packed contiguously at `[0 .. active_k)` aligned to 256, stock `ggml_view_2d` + stock `llama.cpp` CUDA (`mmvq`/`mmq`/`mmq-few`) and CPU (`vec_dot`) kernels skip cold-tail memory reads directly.
  - **No predictors or fine-tuning:** A single offline profiling + permutation pass produces a standard Hugging Face checkpoint and GGUF file.
  - **Non-destructive fallback:** Because the cold tail stays intact in memory behind `active_k`, uncertain tokens can dynamically widen back to `n_ff` without reloading weights.

---

## Limitations & Next Steps

1. **Retry-cost trade-off on high-entropy prose:** Under `LLAMA_TRUNK_FALLBACK_PROB=0.5`, each fallback token pays both the sliced pass (`~6.8 ms`) and the full retry (`~8.4 ms`) plus a graph switch. With a `+22%` fast-path speedup, break-even occurs around `~15%–18%` fallback. On code (`3.2%` fallback), net throughput stays `+7.6%` above baseline; on English prose (`29.5%` fallback), quality recovers cleanly from repetition loops, but net throughput drops below baseline (`97.6` vs. `119.5 t/s`).
2. **Calibration token imbalance in this PoC:** In the built-in 4-bucket smoke calibration (`7,126` tokens total), `code` (`2,834`) + `structured` (`2,247`) accounted for **71.3%** of tokens, while `english_prose` (`1,081`) + `japanese` (`964`) were only **28.7%**. The token-weighted global sort therefore prioritized code/structured neurons over prose neurons.
3. **CPU `CPU_REPACK` compatibility:** `llama.cpp`'s `CPU_REPACK` interleaves quantized blocks across 4–8 rows and cannot take strided `ggml_view_2d` views. Our patch automatically keeps CPU-resident sliced FFN tensors in standard host buffers (leaving GPU layers untouched).
4. **Next steps:**
   - **Macro-balanced per-bucket calibration** (equal token weight per domain) and larger multi-domain corpora (WikiText-2, HumanEval, Multilingual).
   - **Pre-layer / early-exit routing** (predicting whether a token needs full width from the residual stream before running all 28 sliced layers) to eliminate the double-pass cost of post-hoc fallback.
   - **Larger models & additional memory architectures** (14B/32B dense models, HBM3 datacenter GPUs, and Apple Silicon unified memory).

---

## Repository Layout

```text
.
├── profile_mlp_trunks.py                      # Streaming FP32 MLP activation & weighted_contrib profiler
├── verify_and_permute_mlp.py                  # Offline permutation, equivalence check, slicing eval & HF export
├── patches/
│   └── llama-cpp-mlp-trunk-slicing.patch      # Clean patch against llama.cpp commit 1d113fe07
├── schedules/
│   ├── qwen2.5-7b_bookends_conservative.json  # 5.26% MLP skipped (256-aligned)
│   ├── qwen2.5-7b_bookends_aggressive.json    # 9.70% MLP skipped (256-aligned)
│   └── qwen2.5-7b_bookends_plus_mid75.json    # 27.08% MLP skipped (256-aligned)
├── requirements.txt                           # Minimal Python deps (torch, transformers, numpy)
└── README.md
```

---

## Reproduction Guide

### 1. Install Python dependencies
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Profile, Permute, and Export HF Checkpoint + `trunk_schedule.json`
```bash
# Profile per-neuron MLP contribution across 4 calibration buckets
python profile_mlp_trunks.py --model Qwen/Qwen2.5-7B

# Permute offline, verify pre-slicing numerical equivalence, evaluate schedules,
# and export un-sliced permuted HF checkpoint + trunk_schedule.json
python verify_and_permute_mlp.py \
  --model Qwen/Qwen2.5-7B \
  --stats mlp_profile_stats.npz \
  --block-align 256 \
  --export-dir ./qwen2.5-7b-permuted \
  --export-schedule bookends_plus_mid75
```

### 3. Patch and Build `llama.cpp`
```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 1d113fe07
git apply ../patches/llama-cpp-mlp-trunk-slicing.patch

# CUDA build (set CMAKE_CUDA_ARCHITECTURES to match your GPU, e.g., 89 for RTX 40-series)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --target llama-bench llama-cli llama-completion llama-quantize -j
cd ..
```

### 4. Convert Permuted Checkpoint to `Q4_K_M` GGUF
```bash
python ./llama.cpp/convert_hf_to_gguf.py ./qwen2.5-7b-permuted \
  --outtype f16 \
  --outfile ./qwen2.5-7b-permuted-f16.gguf

./llama.cpp/build/bin/llama-quantize \
  ./qwen2.5-7b-permuted-f16.gguf \
  ./qwen2.5-7b-permuted-q4_k_m.gguf \
  Q4_K_M
```

### 5. Run `llama-bench` (Static Slicing)
```bash
# GPU baseline vs. sliced (RTX 4070 Ti SUPER)
LLAMA_TRUNK_SCHEDULE="" \
  ./llama.cpp/build/bin/llama-bench -m ./qwen2.5-7b-permuted-q4_k_m.gguf -ngl 99 -p 512 -n 128

LLAMA_TRUNK_SCHEDULE="./schedules/qwen2.5-7b_bookends_plus_mid75.json" \
  ./llama.cpp/build/bin/llama-bench -m ./qwen2.5-7b-permuted-q4_k_m.gguf -ngl 99 -p 512 -n 128

# CPU-only baseline vs. sliced (apples-to-apples un-repacked, no CUDA op-offload)
LLAMA_TRUNK_SCHEDULE="" \
  ./llama.cpp/build/bin/llama-bench -m ./qwen2.5-7b-permuted-q4_k_m.gguf -ngl 0 --repack 0 -nopo 1 -p 512 -n 128

LLAMA_TRUNK_SCHEDULE="./schedules/qwen2.5-7b_bookends_plus_mid75.json" \
  ./llama.cpp/build/bin/llama-bench -m ./qwen2.5-7b-permuted-q4_k_m.gguf -ngl 0 --repack 0 -nopo 1 -p 512 -n 128
```

### 6. Run Generation with Confidence Fallback
```bash
# Base model completion via llama-completion (or use llama-cli for instruct/chat models)
LLAMA_TRUNK_SCHEDULE="./schedules/qwen2.5-7b_bookends_plus_mid75.json" \
LLAMA_TRUNK_FALLBACK_PROB=0.5 \
  ./llama.cpp/build/bin/llama-completion \
  -m ./qwen2.5-7b-permuted-q4_k_m.gguf \
  -ngl 99 -no-cnv --temp 0 -n 96 \
  -p "def merge_sorted_lists(a: list[int], b: list[int]) -> list[int]:"

# Or pass CLI flags directly (overrides env vars):
./llama.cpp/build/bin/llama-cli \
  -m ./qwen2.5-7b-permuted-q4_k_m.gguf \
  --trunk-schedule ./schedules/qwen2.5-7b_bookends_plus_mid75.json \
  --trunk-fallback-prob 0.5 \
  -ngl 99
```

### Generating a Schedule for a Different Model

The bundled JSON files under `schedules/` are specific to `Qwen/Qwen2.5-7B` (`28` layers, `d_ff = 18944`) and will fail startup validation on models with a different layer count or `n_ff`. To generate a permuted checkpoint and matching schedule for another dense SwiGLU model on Hugging Face:

```bash
# 1. Profile per-layer dead neurons and top-k weighted contribution
python profile_mlp_trunks.py \
  --model <hf-org/model-name> \
  --output-dir ./profile_out

# 2. Permute, verify pre-slicing equivalence, evaluate built-in (or custom) schedules, and export
python verify_and_permute_mlp.py \
  --model <hf-org/model-name> \
  --stats ./profile_out/mlp_profile_stats.npz \
  --block-align 256 \
  --export-dir ./model-permuted \
  --export-schedule bookends_conservative
```

- **Block alignment (`--block-align`):** Keep `--block-align 256` for GGUF K-quants (`Q4_K_M`, `Q5_K_M`, `Q6_K`), or set `--block-align 32` for legacy 32-element block quants (`Q4_0`, `Q8_0`) and `--block-align 1` for unquantized `F16`/`BF16`. (Note: `llama.cpp` logs a warning if `active_k % 256 != 0` and enforces divisibility by `ggml_blck_size(ffn_down->type)` at load time.)
- **Picking per-layer `active_k`:** Inspect the per-layer `Top10%` / `Top25%` / `Top50%` / `Top75%` capture table from `profile_mlp_trunks.py` (and `global_dead_neuron_frac` in `mlp_profile_summary.json`), plus the per-bucket PPL/KL table from `verify_and_permute_mlp.py`. To test a custom curve tailored to your model's sparsity profile, pass `--schedule-json my_schedules.json` (mapping a schedule name to either an explicit `n_layer`-length list of `active_k` values/ratios or `{"early", "shoulder", "middle"}` ratios) and export with `--export-schedule <name>`.
