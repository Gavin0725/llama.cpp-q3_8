# [RFC] Add `Q3_8` (3.5625 bpw), `Q3_16` (3.3125 bpw), `Q2_8` (2.5625 bpw) & `Q2_16` (2.3125 bpw) Quantization Formats

## Summary

This RFC proposes a four-tier family of hardware-friendly, zero-bias asymmetric mirror-codebook micro-block quantization formats (`QK = 256`, `2× SoA`, 2-byte aligned, no `IQ` lookup-table dependency):

| Format | `GGML_TYPE` | `LLAMA_FTYPE` | Block Layout (`QK = 256`) | Size / Block | bpw | Mirror Codebook (`cb0`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| **`Q3_8`** | `44` | `43` | `ue4m4[2]` + `scales[16]` (32× 4-bit) + `qs[96]` | `114 B` | `3.5625` | `{-86, -53, -24, 0, 23, 48, 81, 127}` |
| **`Q3_16`** | `47` | `46` | `ue4m4[2]` + `scales[8]` (16× 4-bit) + `qs[96]` | `106 B` | `3.3125` | `{-86, -53, -24, 0, 23, 48, 81, 127}` |
| **`Q2_8`** | `45` | `44` | `ue4m4[2]` + `scales[16]` (32× 4-bit) + `qs[64]` | `82 B` | `2.5625` | `{-64, 0, 44, 127}` |
| **`Q2_16`** | `46` | `45` | `ue4m4[2]` + `scales[8]` (16× 4-bit) + `qs[64]` | `74 B` | `2.3125` | `{-79, 0, 53, 127}` |

### Why These Formats?
1. **Tiny, uniform, register-resident decode**: Each 4-bit sub-scale packs a 3-bit magnitude scale and a 1-bit codebook mirror flip (`cb1 = -reverse(cb0)`). With `QK = 256` `2× SoA` (2-byte aligned, zero padding), all four formats share the same UE4M4 super-scale and mirror-codebook primitives, eliminating large `IQ` grid tables and avoiding unaligned loads.
2. **Faster than `IQ` / `K`-quants across CPU & GPU**:
   - **CPU**: AVX2 `vec_dot`, **AVX2 Tiled GEMM** (`tiled.cpp` / `tiled-kernel.cpp` with `Q8_0` activation unpacker — **3.5×–5.6× pure CPU prefill speedup**), **ARM64 NEON SIMD** (`arch/arm/quants.c`), portable scalar C, and a **runtime-dispatched AVX2+FMA quantizer** (**2.6×–4.0×** faster than scalar, outpacing `Q2_K`, `IQ2_M`, and `IQ3_S` quantization time).
   - **CUDA / HIP**: Pure-register `ggml_cuda_byte_perm` + `dp4a` MMVQ and L1-LUT INT8 Tensor Core MMQ (`STACK: 0`, `LOCAL: 0`, `LDG.E.U8: 0`, reaching **`28.17–28.22 TFLOPS`** on RTX 4060 `sm_89`).
   - **Vulkan**: Full compute backend (`dequant`, `mul_mat_vec`, unified `mul_mm`, `get_rows`, and `coopmat2`).
3. **Strong quality & stability (with or without `imatrix`, Non-QAT and QAT)**:
   - Works cleanly **without `imatrix`** (unlike `IQ2_M` / `IQ2_S`) and benefits strongly when an `imatrix` is supplied.
   - Integrates with both static mixed-precision rules (zero `IQ` kernel dependencies) and PR #15550 (`--target-bpw` / `--target-size`) Pareto candidate selection.
   - Remains 100% numerically stable on Google's `Gemma-4-12B-It` QAT `Q4_0` checkpoint where upstream `IQ3_S` collapses (`PPL 10¹⁰–10¹¹`).

## Key Benchmark Highlights

Full tables (PPL, Mean/p99 KLD, Top-1 agreement, CPU/CUDA TPS across 230M, 1.8B, 9B, and 12B Non-QAT/QAT models): **[BENCHMARK_REPORT.md](https://github.com/Gavin0725/llama.cpp-q3_8/blob/master/BENCHMARK_REPORT.md)**

- **`Qwen3.5-9B` (Pure 0-Protection, 50 chunks vs `Q4_K_S` `7.5640`, RTX 4060 CUDA)**:
  - **`Q3_8`** (`4.18 GiB`): PPL **`7.7986`**, Mean KLD **`0.0689`** (`1805.4 / 47.86 t/s`)
  - **`Q3_16`** (`3.98 GiB`, smaller than `Q3_K` & `IQ3_S` `4.08 GiB`): PPL **`7.9501`**, Mean KLD **`0.0890`** — beats `IQ3_S` (`8.0684` PPL) with `+70% / +29%` throughput and crushes `Q3_K` (`8.5682 / 0.1250`) at **`1824.3 / 50.82 t/s`**
  - **`Q2_8`** (`3.38 GiB`): PPL **`9.8215`**, Mean KLD **`0.3236`** (`-15.6%` KLD vs `IQ2_S`/`IQ2_XS`, **`1893.5 / 53.49 t/s`**)
  - **`Q2_16`** (`3.18 GiB`): PPL **`11.2164`**, **#1 overall throughput `1898.5 / 55.86 t/s`**
- **`HY-MT1.5-1.8B` (Pure 0-Protection, 100 chunks vs `Q6_K`)**:
  - **`Q3_16`** (`803.6 MiB`) beats both `IQ3_S` & `Q3_K` (`826.6 MiB`) on Mean KLD (`0.3609` vs `0.3756` / `0.4171`), p99 KLD, and Top-1 (`72.20%`); CPU Tiled `pp128` reaches `92.3 t/s` (`3.5×–4.5×` speedup across all 4 formats).
- **`Gemma-4-12B-It` (Non-QAT `IQ4_XS` vs QAT `Q4_0`, Chat-Aligned 30 chunks, RTX 4060 CUDA)**:
  - **Non-QAT Default (`+im`)**: **`Q3_8`** (`5.42 GiB`, `21.36 / 0.3006 / 81.96%`, `1185.8 / 32.48 t/s`), **`Q3_16`** (`5.02 GiB`, `22.82 / 0.4476`, `1191.8 / 34.66 t/s`), **`Q2_8`** (`4.14 GiB`, `34.74 / 1.1433` vs `IQ2_M` `52.18 / 1.3385`), **`Q2_16`** (`3.87 GiB`, `74.94 / 1.8517` vs `IQ2_S` `83.19 / 1.9089`, `1307.2 / 39.37 t/s`). At equal size (`4.04 GiB`), `pure Q2_8` halves PPL vs `pure IQ2_S` (`52.88` vs `108.24`).
  - **QAT**: **`Q2_16`** improves by **`-22.07 PPL` & `-32.7% KLD`** (`74.94 → 52.87`, `1.8517 → 1.2453`, `57.20%` Top-1); no-imatrix **`Q3_8`** (`5.42 GiB`, `23.50 / 0.3072`) beats larger `Q3_K_M` (`5.67 GiB`, `24.88 / 0.3187`); PR #15550 `--target-size 4.5gib` selects **`272×Q3_16` (82.7% of all 329 tensors)** and `85.7%` new formats overall.
- **`LFM2.5-230M` (PR #15550 Pareto test)**: At `--target-size 100.5mib`, auto-selection picks `35×Q3_16 + 34×Q3_8 + 14×IQ4_XS` and cuts Mean KLD **-60.8%** vs Unsloth `UD-IQ2_M`.

## Sample GGUF Models (HuggingFace)

- `LFM2.5-230M`: https://huggingface.co/Gavin-chen/LFM2.5-230M-Q3_8-Q2_8-GGUF (`Q3_8`, `Q3_16`, `Q2_8`, `Q2_16`)
- `Qwen3.5-9B`: https://huggingface.co/Gavin-chen/Qwen3.5-9B-Q3_8-Q2_8-GGUF (`Q3_8`, `Q3_16`, `Q2_8`, `Q2_16`)
- `Gemma-4-12B-It-QAT`: https://huggingface.co/Gavin-chen/gemma-4-12B-it-qat-Q3_8-Q2_8-GGUF (`Q3_8`, `Q3_16`, `Q2_8`, `Q2_16`)

## Proposed 3-PR Split Plan (Rebased on `master` @ `b13710` / `5090ef2`)

Per `CONTRIBUTING.md`, the implementation is already cleanly split into single-backend branches in my fork and independently built/tested:

1. **PR 1 — Core + CPU + `llama-quantize` + `gguf-py`** ([`pr-1-cpu`](https://github.com/Gavin0725/llama.cpp-q3_8/tree/pr-1-cpu)): `26 files (+3,569 / -15)` — zero CUDA/Vulkan changes.
2. **PR 2 — CUDA / HIP Backend** ([`pr-2-cuda`](https://github.com/Gavin0725/llama.cpp-q3_8/tree/pr-2-cuda), based on `pr-1-cpu`): `28 files (+1,841 / -9)` — `ggml/src/ggml-cuda/*` only.
3. **PR 3 — Vulkan Backend** ([`pr-3-vulkan`](https://github.com/Gavin0725/llama.cpp-q3_8/tree/pr-3-vulkan), based on `pr-1-cpu`, parallel to PR 2): `17 files (+968 / -4)` — `ggml/src/ggml-vulkan/*` only.

## Verification Checklist

- [x] **Clang 14 (`-Wall -Wextra -Wpedantic`)**: **0 warnings** in modified files; `test-quantize-fns` **42/42 PASS**; `test-backend-ops -b CPU` **440/440 PASS**
- [x] **GCC AVX2 + Tiled GEMM & Pure Scalar CPU (`-DGGML_AVX2=OFF -DGGML_AVX=OFF`)**: `test-quantize-fns` **42/42 PASS**; `test-backend-ops -b CPU` **440/440 PASS**
- [x] **ARM64 NEON cross-compile (`-march=armv8.2-a+dotprod+fp16`) under `qemu-aarch64`**: `test-quantize-fns` **42/42 PASS**; `test-backend-ops -b CPU` **440/440 PASS**
- [x] **CUDA (`pr-2-cuda`, RTX 4060 `sm_89`)**: `test-backend-ops -b CUDA0 -p "q3_8|q3_16|q2_8|q2_16"` **284/284 PASS**; `generate_cu_files.py` verified **0 diff**
- [x] **Vulkan (`pr-3-vulkan`, `llvmpipe` Vulkan 1.3)**: `test-backend-ops -b Vulkan0 -p "q3_8|q3_16|q2_8|q2_16"` **284/284 PASS**
- [x] **`gguf-py`**: `test_quants.py` vs C `libggml-base.so` **4/4 bit-exact match**; new `test_q3_8_q2_8.py` unit tests (**28 passed, 3 skipped** via `pytest`); `flake8` (incl. `flake8-no-print`) **0 errors**; `mypy` **0 issues**
- [ ] **Hardware-GPU Vulkan (`coopmat2` / subgroup paths) & Windows MSVC**: Not available locally; will verify via GitHub Actions / community CI on the respective PRs

## Questions for Maintainers

1. **Format Scope**: Would you prefer landing all 4 tiers together (since they share identical `QK=256 2× SoA` / `UE4M4` / mirror-codebook machinery) or starting with a 2-format core subset (e.g., `Q3_16` + `Q2_8`)?
2. **Enum IDs**: Are `GGML_TYPE` `44–47` and `LLAMA_FTYPE` `43–46` acceptable, or are other IDs preferred?
3. **PR Sequence**: Does the `PR 1 (CPU/Core/gguf-py)` → parallel `PR 2 (CUDA/HIP)` & `PR 3 (Vulkan)` split match your preferred review workflow?

## AI Usage Disclosure

The quantization format design (asymmetric mirror codebooks, `QK=256` micro-block layouts, and scale/flip encoding), experiment direction, and empirical evaluation were human-directed. The C/C++/CUDA/Vulkan/Python implementation, SIMD/GPU kernel optimizations, and test/benchmark scripts were primarily written by Antigravity (Google DeepMind) and verified against the automated test suites and cross-scale model benchmarks above.

_Written with Antigravity_
