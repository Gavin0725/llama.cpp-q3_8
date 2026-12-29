# `Q3_8`, `Q3_16`, `Q2_8` & `Q2_16` Native `llama.cpp` Integration — Engineering & Benchmark Report

- **Upstream Base**: `ggml-org/llama.cpp` (`d5805a3`)
- **Fork Repository**: [`Gavin0725/llama.cpp-q3_8`](https://github.com/Gavin0725/llama.cpp-q3_8) (`master` with docs, `feat/q3_8-q2_8` pure code commits)
- **Sample GGUFs (HuggingFace)**:
  - [`Gavin-chen/LFM2.5-230M-Q3_8-Q2_8-GGUF`](https://huggingface.co/Gavin-chen/LFM2.5-230M-Q3_8-Q2_8-GGUF) (`Q3_8 / Q3_16 / Q2_8 / Q2_16`)
  - [`Gavin-chen/Qwen3.5-9B-Q3_8-Q2_8-GGUF`](https://huggingface.co/Gavin-chen/Qwen3.5-9B-Q3_8-Q2_8-GGUF) (`Q3_8 / Q3_16 / Q2_8 / Q2_16`)
  - [`Gavin-chen/gemma-4-12B-it-qat-Q3_8-Q2_8-GGUF`](https://huggingface.co/Gavin-chen/gemma-4-12B-it-qat-Q3_8-Q2_8-GGUF) (`Q3_8 / Q3_16 / Q2_8 / Q2_16`, Gemma 4 12B Instruct QAT)
- **Test Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `sm_89`, CUDA 12.4) + Intel Core i7-12650H x86_64 AVX2 CPU (8 threads)

---

## 1. Format & Memory Layout (`QK = 256`, `2× SoA`, 2-Byte Aligned)

All four formats pack two 128-weight halves into a single `256`-weight (`QK_K`) 2-byte-aligned block (`114 B` for `Q3_8`, `106 B` for `Q3_16` — 3.6% smaller than `Q3_K`/`IQ3_S`, `82 B` for `Q2_8` matching `block_iq2_s`, `74 B` for `Q2_16` matching `block_iq2_xs`), enabling 2-byte-aligned `get_int_b2` + `uint16_t` loads (zero `LDG.E.U8` on CUDA), AVX2 CPU Tiled GEMM (`tiled.cpp`), ARM64 NEON SIMD (`arch/arm/quants.c`), PR #15550 (`--target-bpw` / `--target-size`) Pareto optimization, and bit-exact `gguf-py` NumPy compatibility:

| Format | `ggml_type` | `llama_ftype` | Block Size | Weights / Block | Effective BPW | Layout (all fields 2-byte aligned) |
|---|---:|---:|---:|---:|---:|---|
| **`Q3_8`** | `44` | `43` | **114 B** | 256 | **3.5625 bpw** | `ue4m4[2]` (2 B) + `scales[16]` (32×4-bit: 3b `k∈[0..7]` + 1b flip) + `qs[96]` (32×24-bit) |
| **`Q3_16`** | `47` | `46` | **106 B** | 256 | **3.3125 bpw** | `ue4m4[2]` (2 B) + `scales[8]` (16×4-bit: 3b `k∈[0..7]` + 1b flip) + `qs[96]` (16×48-bit) |
| **`Q2_8`** | `45` | `44` | **82 B** | 256 | **2.5625 bpw** | `ue4m4[2]` (2 B) + `scales[16]` (32×4-bit: 3b E2M1 + 1b flip) + `qs[64]` (32×16-bit) |
| **`Q2_16`** | `46` | `45` | **74 B** | 256 | **2.3125 bpw** | `ue4m4[2]` (2 B) + `scales[8]` (16×4-bit: 3b E2M1 + 1b flip) + `qs[64]` (16×32-bit) |

- **Asymmetric Mirror Codebooks (zero bias term `m = 0`)**:
  - `Q3_8` / `Q3_16`: `cb0 = {-86, -53, -24, 0, 23, 48, 81, 127}`, `cb1 = -reverse(cb0)`
  - `Q2_8`: `cb0 = {-64, 0, 44, 127}`, `cb1 = -reverse(cb0)`
  - `Q2_16`: `cb0 = {-79, 0, 53, 127}`, `cb1 = -reverse(cb0)`
- **Importance-Matrix Quantizers (per-format cross-scale ablated)**:
  - `Q3_8`: RMS-damped `sqrt(im) + 0.05 * mean`
  - `Q3_16` / `Q2_8`: Capped linear Hessian `min(im, 64 * mean) + 0.02 * mean` (preserves full linear Hessian gains on 230M/1.8B while preventing `816×–3093×` imatrix outlier spikes on 9B+ models)
  - `Q2_16`: `llama.cpp` IQ-style `(im + 0.005 * mean) * sqrt(sigma2 + w^2)`

---

## 2. Correctness, Cross-Platform & Parity Verification

| Test Suite | Scope | Result |
|---|---|---|
| `test-quantize-fns` (CUDA + AVX2) | All 42 `ggml_type`s (incl. `q3_8`, `q3_16`, `q2_8`, `q2_16`) | **42/42 PASS (0 failures)** |
| `test-quantize-fns` (Pure Scalar CPU, `-DGGML_AVX2=OFF -DGGML_AVX=OFF -DGGML_CUDA=OFF`) | Portable C fallback (`_generic`) | **42/42 PASS (0 failures, 0 warnings)** |
| `test-backend-ops` (`CPU` all ops) | **AVX2 Tiled GEMM** (`MUL_MAT` + `MUL_MAT_ID`), `vec_dot`, `SET_ROWS`, `GET_ROWS`, `CPY`, `MUL_MAT_FUSION` | **440/440 PASS (0 failures)** |
| `test-backend-ops` (`CUDA0` vs `CPU`) | `MUL_MAT` (`MMVQ` + `MMQ`), `MUL_MAT_ID`, `GET_ROWS`, `CPY`, `MUL_MAT_FUSION` | **284/284 PASS (0 failures)** |
| `test-backend-ops` (`Vulkan0` vs `CPU`, `llvmpipe` Vulkan 1.3 + `shaderc`) | `dequant_*`, `mul_mat_vec_*`, unified `mul_mm`, `MUL_MAT_ID`, `GET_ROWS`, `CPY`, `MUL_MAT_FUSION` | **284/284 PASS (0 failures)** |
| ARM64 NEON Cross-Compile + QEMU (`aarch64-linux-gnu-gcc -march=armv8.2-a+dotprod+fp16`) | `test-quantize-fns` (**42/42 PASS**) + `test-backend-ops CPU` (**440/440 PASS**) under `qemu-aarch64` | **42/42 + 440/440 PASS (0 warnings)** |
| `gguf-py` NumPy `dequantize_blocks` vs C `libggml-base.so` | Random `Q3_8`, `Q3_16`, `Q2_8`, `Q2_16` blocks (`32 × 256` w) | **`max_err = 0.000e+00` (bit-exact)** |
| CUDA MMQ SASS & Register Audit (`J=128`, `sm_89`) | `mmq-instance-q3_8/q3_16/q2_8/q2_16.cu.o` | `STACK: 0`, `LOCAL: 0`, `LDL/STL: 0`, `LDG.E.U8: 0` |

---

## 3. Complete PPL, KL Divergence & Throughput Benchmarks

### 3.1 `LFM2.5-230M` — Native `F16` Baseline (Full WikiText-2 PPL + 100-chunk KLD + Pure CPU Tiled & CUDA TPS)

> **PPL**: 100% full `wikitext2_test.txt` (all chunks). **KLD**: 100 chunks (`51,200` tokens) vs native `F16` logits. All formats quantized with `imatrix`.

#### A. Default Static Mixed-Precision (`llama-quantize --imatrix`, zero IQ dependencies)

| Format | File Size | Full WikiText-2 PPL | Mean KLD vs `F16` | 99% KLD | Same Top-1 | Pure CPU Tiled `pp512 / tg128` (`-t 8`) | RTX 4060 CUDA `pp512 / tg128` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `F16` (native) | 440.49 MiB | `37.13 ± 0.30` | `0.0000` | `0.000` | `100.00%` | `529.4 / 72.7 t/s` | `33,067 / 318.3 t/s` |
| `Q4_0` | 142.33 MiB | `39.70 ± 0.32` | `0.1235 ± 0.0007` | `0.557` | `79.60%` | `1144.6 / 210.4 t/s` | `50,169 / 773.8 t/s` |
| `Q3_K_M` | 127.56 MiB | `40.42 ± 0.32` | `0.2166 ± 0.0013` | `1.015` | `73.65%` | `1287.7 / 190.9 t/s` | `47,431 / 726.0 t/s` |
| **`Q3_8`** | **124.95 MiB** | **`37.75 ± 0.30`** | **`0.2249 ± 0.0014`** | **`1.062`** | **`72.80%`** | **`897.8 / 94.2 t/s`** *(5.6× vs untiled)* | **`49,322 / 772.2 t/s`** |
| `IQ3_S` | 121.59 MiB | `42.55 ± 0.34` | `0.2690 ± 0.0015` | `1.165` | `71.38%` | `1157.4 / 107.3 t/s` | `43,120 / 648.1 t/s` |
| `Q3_K_S` | 121.59 MiB | `46.07 ± 0.36` | `0.3621 ± 0.0019` | `1.534` | `67.21%` | `1177.4 / 192.5 t/s` | `48,585 / 763.6 t/s` |
| **`Q3_16`** | **119.42 MiB** | **`45.47 ± 0.37`** | **`0.2925 ± 0.0017`** | **`1.348`** | **`68.75%`** | **`859.6 / 100.3 t/s`** | **`49,914 / 779.5 t/s`** |
| `IQ3_XXS` | 105.54 MiB | `70.12 ± 0.57` | `0.5275 ± 0.0028` | `2.351` | `61.20%` | — | — |
| `IQ2_M` | 97.40 MiB | `81.72 ± 0.66` | `0.8228 ± 0.0040` | `3.283` | `52.30%` | `1106.3 / 154.0 t/s` | `50,347 / 727.2 t/s` |
| **`Q2_8`** | **97.89 MiB** | **`81.07 ± 0.68`** | **`0.8416 ± 0.0044`** | **`3.511`** | **`51.94%`** | **`955.5 / 130.3 t/s`** *(4.4× vs untiled)* | **`51,352 / 859.7 t/s`** |
| `IQ2_S` | 92.91 MiB | `149.88 ± 1.22` | `1.3182 ± 0.0058` | `4.846` | `41.73%` | `1158.1 / 152.5 t/s` | `48,934 / 748.7 t/s` |
| `IQ2_XS` | 91.51 MiB | `134.44 ± 1.07` | `1.3832 ± 0.0058` | `4.917` | `40.96%` | `1075.1 / 153.5 t/s` | `46,239 / 764.1 t/s` |
| **`Q2_16`** | **93.48 MiB** | **`109.88 ± 0.89`** | **`1.1663 ± 0.0054`** | **`4.327`** | **`45.20%`** | **`950.6 / 138.3 t/s`** *(3.9× vs untiled)* | **`51,192 / 911.0 t/s`** |

#### B. Pure Uniform 0-Protection (`--pure --leave-output-tensor --token-embedding-type F16`)

| Format | File Size | Full WikiText-2 PPL | Mean KLD vs `F16` | 99% KLD | Same Top-1 |
|---|---:|---:|---:|---:|---:|
| `pure Q4_0` | 217.68 MiB | `39.06 ± 0.31` | `0.1247 ± 0.0007` | `0.562` | `79.43%` |
| **`pure Q3_8`** | **199.51 MiB** | **`40.01 ± 0.32`** | **`0.2424 ± 0.0014`** | **`1.060`** | **`70.83%`** |
| `pure IQ3_S` | 197.09 MiB | `41.86 ± 0.33` | `0.2726 ± 0.0015` | `1.187` | `71.22%` |
| `pure Q3_K` | 197.09 MiB | `46.02 ± 0.36` | `0.3607 ± 0.0019` | `1.523` | `67.25%` |
| **`pure Q3_16`** | **194.67 MiB** | **`42.81 ± 0.34`** | **`0.2981 ± 0.0017`** | **`1.344`** | **`69.02%`** |
| **`pure Q2_8`** | **180.14 MiB** | **`98.19 ± 0.83`** | **`1.0770 ± 0.0052`** | **`4.080`** | **`48.31%`** |
| **`pure Q2_16`** | **175.29 MiB** | **`148.46 ± 1.21`** | **`1.5205 ± 0.0063`** | **`5.058`** | **`40.41%`** |
| `pure IQ2_S` / `IQ2_XS` | 175.29 MiB | `181.74 ± 1.48` | `1.5626 ± 0.0064` | `5.348` | `39.10%` |

#### C. Dynamic Mixed-Precision: PR #15550 (`--target-size`) & Unsloth Dynamic (`UD-Q3_K_XL` / `UD-IQ2_M`)

> Comparing automatic PR #15550 Pareto selection (`--target-size` with `Q3_8 / Q3_16 / Q2_8 / Q2_16` in `quant_types[]`) and exact Unsloth per-tensor protection maps from native `F16` + `imatrix`.

| Strategy / Variant | File Size | Tensor Mix (non-`F32`) | Full WikiText-2 PPL | Mean KLD vs `F16` | 99% KLD | Same Top-1 |
|---|---:|---|---:|---:|---:|---:|
| **`Unsloth UD-Q3_K_XL`** (official) | 133.22 MiB | `26×Q3_K, 10×IQ3_S, 4×IQ3_XXS, 33×Q4_K, 6×Q5_K, 4×Q6_K` | `40.76 ± 0.33` | `0.1607 ± 0.0010` | `0.800` | `76.54%` |
| **`PR #15550 --target-size 133mib`** | **132.94 MiB** | `51×Q5_K, 31×IQ4_XS, 1×Q4_K` | **`38.95 ± 0.32`** | **`0.0534 ± 0.0004`** | **`0.265`** | **`85.34%`** |
| **`Q3_8` (`UD-Q3_K_XL` prot, matched)** | **134.45 MiB** | `36×Q3_8, 4×IQ3_XXS, 33×Q4_K, 6×Q5_K, 4×Q6_K` | **`39.11 ± 0.31`** | **`0.1289 ± 0.0008`** | **`0.629`** | **`78.34%`** |
| **`Q3_8` (`UD-Q3_K_XL` prot, no IQ)** | **134.64 MiB** | `40×Q3_8, 33×Q4_K, 6×Q5_K, 4×Q6_K` | **`38.66 ± 0.31`** | **`0.1231 ± 0.0008`** | **`0.599`** | **`78.80%`** |
| **`Unsloth UD-IQ2_M`** (official) | 100.57 MiB | `46×IQ2_S, 2×IQ2_XS, 16×IQ3_XXS, 18×IQ3_S, 1×Q5_K` | `73.07 ± 0.59` | `0.7153 ± 0.0037` | `3.029` | `55.36%` |
| **`PR #15550 --target-size 100.5mib`** | **100.49 MiB** | **`35×Q3_16, 34×Q3_8, 14×IQ4_XS`** *(83% new formats!)* | **`43.75 ± 0.35`** | **`0.2801 ± 0.0016`** | **`1.209`** | **`69.16%`** |
| **`Q2_8 + Q3_8` (`UD-IQ2_M` matched)** | **100.98 MiB** | `48×Q2_8, 16×IQ3_XXS, 18×Q3_8, 1×Q5_K` | **`72.83 ± 0.59`** | **`0.7141 ± 0.0038`** | **`3.074`** | **`55.52%`** |
| **`Q2_8 + Q3_8` (`UD-IQ2_M` no IQ)** | **102.83 MiB** | `48×Q2_8, 34×Q3_8, 1×Q5_K` | **`66.61 ± 0.54`** | **`0.6567 ± 0.0036`** | **`2.904`** | **`57.00%`** |
| `UD-IQ2_XS` (`2.3125 bpw` ref) | 97.43 MiB | `48×IQ2_XS, 16×IQ3_XXS, 18×IQ3_S, 1×Q5_K` | `108.56 ± 0.90` | `1.0426 ± 0.0050` | `4.121` | `46.91%` |
| **`Q2_16` (`UD-IQ2_M` 2-bit swap)** | **97.43 MiB** | `48×Q2_16, 16×IQ3_XXS, 18×IQ3_S, 1×Q5_K` | **`97.26 ± 0.77`** | **`0.9753 ± 0.0048`** | **`3.856`** | **`49.86%`** |

> **Key Takeaways**:
> - **PR #15550 Pareto Solver (`--target-size 100.5mib`)**: Automatically chooses **`35×Q3_16 + 34×Q3_8 + 14×IQ4_XS`** (picking zero `Q3_K`, zero `IQ3_S`, zero `IQ2_S`), cutting Mean KLD by **-60.8%** (`0.7153 → 0.2801`) and Full PPL by **-29.32** (`73.07 → 43.75`) vs Unsloth `UD-IQ2_M` at identical `100.5 MiB`!
> - **Default static mixed-precision**: **`Q3_8`** (`124.95 MiB`) hits `37.75` Full PPL, **`Q3_16`** (`119.42 MiB`) cuts KLD `-19.2%` vs `Q3_K_S` while 2.2 MiB smaller, **`Q2_8`** (`97.89 MiB`) improves `-17.2 PPL` to `81.07` (matching `IQ2_M`), and **`Q2_16`** (`93.48 MiB`) improves `-39.6 PPL` to `109.88` (beating `IQ2_XS` & `IQ2_S`).

---

### 3.2 `HY-MT1.5-1.8B` — Standard Dense Transformer (100-chunk KLD vs `Q6_K`, Pure CPU Tiled & CUDA TPS)

> Pure 0-protection (`--pure --leave-output-tensor --token-embedding-type Q6_K`, with `imatrix`). KLD evaluated over 100 chunks (`51,200` tokens) vs `Q6_K`.

| Format | Model Size | PPL (60c) | Mean KLD vs `Q6_K` | 99% KLD | Same Top-1 | Pure CPU Tiled `pp128 / tg64` (`-t 8`) | RTX 4060 CUDA `pp512 / tg128` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q6_K` (base) | 1.37 GiB | — | `0.0000` | `0.000` | `100.00%` | — | `6492.6 / 121.00 t/s` |
| `Q4_0` | 1022.1 MiB | `27.45` | `0.1715 ± 0.0020` | `1.473` | `80.05%` | `125.0 / 28.17 t/s` | `7406.8 / 160.48 t/s` |
| `IQ4_XS` | 976.1 MiB | `28.44` | `0.1216 ± 0.0016` | `1.137` | `83.18%` | `114.2 / 28.32 t/s` | `8163.6 / 162.32 t/s` |
| **`Q3_8`** | **849.6 MiB** | **`28.01`** | **`0.2951 ± 0.0032`** | **`2.466`** | **`74.79%`** | **`74.3 / 12.94 t/s`** *(4.5× vs untiled)* | **`7035.7 / 171.36 t/s`** |
| `Q3_K` | 826.6 MiB | `28.10` | `0.4171 ± 0.0039` | `3.073` | `70.04%` | `140.5 / 31.90 t/s` | `6862.7 / 163.82 t/s` |
| `IQ3_S` | 826.6 MiB | `31.79` | `0.3756 ± 0.0038` | `2.951` | `71.49%` | `131.4 / 15.99 t/s` | `6804.7 / 138.90 t/s` |
| **`Q3_16`** | **803.6 MiB** | **`30.22`** | **`0.3609 ± 0.0037`** | **`2.937`** | **`72.20%`** | **`92.3 / 13.89 t/s`** | **`6984.3 / 149.26 t/s`** |
| **`Q2_8`** | **665.6 MiB** | **`44.92`** | **`1.1097 ± 0.0078`** | **`5.988`** | **`53.49%`** | **`85.7 / 16.87 t/s`** *(4.0× vs untiled)* | **`7498.0 / 184.77 t/s`** |
| **`Q2_16`** | **619.6 MiB** | **`84.89`** | **`1.8287 ± 0.0104`** | **`7.898`** | **`42.03%`** | **`84.3 / 19.96 t/s`** *(3.5× vs untiled)* | **`7477.6 / 194.17 t/s`** |
| `IQ2_S` / `IQ2_XS` | 619.6 MiB | `116.10` | `2.2489 ± 0.0117` | `8.845` | `36.25%` | `139.6 / 23.66 t/s` | `7076.8 / 157.44 t/s` |

> **Highlights on 1.8B**:
> - **`Q3_16`** (`803.6 MiB`, **23 MiB smaller** than `Q3_K` & `IQ3_S`) beats **both `IQ3_S` (`0.3756` / `71.49%` / `31.79`) AND `Q3_K` (`0.4171` / `70.04%`)** on Mean KLD (`0.3609`), p99 KLD (`2.937`), and Top-1 (`72.20%`)!
> - **`Q3_8`** cuts Mean KLD **-21.4% vs `IQ3_S`** and **-29.2% vs `Q3_K`**; **`Q2_8`** cuts Mean KLD **-50.7%** vs `IQ2_S/IQ2_XS` (`+17.24%` Top-1!).
> - **Pure CPU Tiled GEMM** boosts `pp128` by **3.5×–4.5×** across all 4 formats (`16.5 → 74.3`, `Q3_16 = 92.3`, `21.4 → 85.7`, `24.3 → 84.3 t/s`).

---

### 3.3 `Qwen3.5-9B` — 9B Flagship Model (50-chunk PPL & KLD vs `Q4_K_S`, RTX 4060 CUDA TPS)

> Pure 0-protection (`--pure --leave-output-tensor --token-embedding-type Q4_K`, with `imatrix`). Evaluated over 50 chunks (`25,600` tokens) on RTX 4060 8 GB (`-ngl 99`).

| Format | Model Size | WikiText-2 PPL (50c) | Mean KLD vs `Q4_K_S` | 99% KLD | Same Top-1 | CUDA `pp512` | CUDA `tg128` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_S` (base) | 5.01 GiB | `7.5640 ± 0.1705` | `0.0000` | `0.000` | `100.00%` | `1759.1 t/s` | `40.39 t/s` |
| **`Q3_8`** | **4.18 GiB** | **`7.7986 ± 0.1766`** | **`0.0689 ± 0.0024`** | **`0.559`** | **`88.75%`** | **`1805.4 t/s`** | **`47.86 t/s`** |
| `IQ3_S` | 4.08 GiB | `8.0684 ± 0.1812` | `0.0740 ± 0.0025` | `0.587` | `87.98%` | `1072.9 t/s` | `39.27 t/s` |
| `Q3_K` | 4.08 GiB | `8.5682 ± 0.2006` | `0.1250 ± 0.0027` | `0.992` | `84.65%` | `1661.6 t/s` | `48.47 t/s` |
| **`Q3_16`** | **3.98 GiB** | **`7.9501 ± 0.1809`** | **`0.0890 ± 0.0027`** | **`0.672`** | **`87.29%`** | **`1824.3 t/s`** | **`50.82 t/s`** |
| **`Q2_8`** | **3.38 GiB** | **`9.8215 ± 0.2318`** | **`0.3236 ± 0.0051`** | **`2.397`** | **`75.43%`** | **`1893.5 t/s`** | **`53.49 t/s`** |
| `IQ2_XS` / `IQ2_S` | 3.18 GiB | `10.5245 ± 0.2410` | `0.3834 ± 0.0051` | `2.652` | `72.76%` | `1719.0 t/s` | `47.80 t/s` |
| **`Q2_16`** | **3.18 GiB** | **`11.2164 ± 0.2654`** | **`0.4386 ± 0.0060`** | **`3.107`** | **`70.49%`** | **`1898.5 t/s`** | **`55.86 t/s`** |

> **Highlights on 9B**:
> - **`Q3_16` (`3.98 GiB`, 100 MiB smaller than `Q3_K` & `IQ3_S`)**: Hits **`7.9501` PPL** — **beats `IQ3_S` (`8.0684`) by `-0.118 PPL` with `+70%` faster `pp512` (`1824.3` vs `1072.9`) and `+29%` faster `tg128` (`50.82` vs `39.27`)**, and **crushes `Q3_K` (`8.5682` / `0.1250`) by `-0.618 PPL` & `-28.8% KLD`** while faster on BOTH prefill and decode!
> - **`Q3_8` (`4.18 GiB`)**: Cuts Mean KLD **-44.9% vs `Q3_K`** and **-6.9% vs `IQ3_S`**, with **`1805.4 / 47.86 t/s`**.
> - **`Q2_8` (`3.38 GiB`, `cap64` imatrix)**: Cuts Mean KLD **-15.6% vs `IQ2_S/IQ2_XS`** (`0.3236` vs `0.3834`, PPL `9.82` vs `10.52`) at **`1893.5 / 53.49 t/s`**.
> - **`Q2_16` (`3.18 GiB`)**: Sets **#1 overall throughput** (`1898.5 / 55.86 t/s`, `+10.4% / +16.9%` vs `IQ2_XS`, `+38.3%` decode vs `Q4_K_S`).

---

### 3.4 `Gemma-4-12B-It` — Non-QAT (`IQ4_XS`) vs QAT (`UD-Q4_K_XL` / `Q4_0`) (Chat-Template-Aligned 30-chunk PPL & KLD, RTX 4060 CUDA TPS)

> Evaluated with exact Gemma 4 chat-template-aligned WikiText-2 (`30` chunks, `c=512`, `-ngl 99`). Non-QAT base: `gemma-4-12b-it-IQ4_XS.gguf` (`5.92 GiB`, PPL `19.64 ± 0.93`, `1353.1 / 31.86 t/s`). QAT base: Unsloth `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf` (`6.26 GiB`, 329/329 `Q4_0` Google QAT weights, PPL `20.53 ± 0.94`). Importance matrix: Unsloth `imatrix_unsloth.gguf_file` (note: QAT has no dedicated UD imatrix, so QAT is benchmarked both **without imatrix** and **reusing non-QAT imatrix**).

#### A. Default Static Mixed-Precision (`--allow-requantize`)

| Format | Size | **Non-QAT (+im)** PPL / Mean KLD / p99 / Top-1 | **QAT (no im)** PPL / Mean KLD / p99 / Top-1 | **QAT (+non-QAT im)** PPL / Mean KLD / p99 / Top-1 | RTX 4060 CUDA `pp512 / tg128` |
|---|---:|---|---|---|---|
| `Q3_K_M` | 5.67 GiB | `21.15` / `0.2961` / `3.486` / `81.69%` | `24.88` / `0.3187` / `2.810` / `78.71%` | `22.21` / `0.2365` / `2.209` / `82.05%` | `1109.5 / 29.88 t/s` |
| **`Q3_8`** | **5.42 GiB** | **`21.36` / `0.3006` / `3.673` / `81.96%`** | **`23.50` / `0.3072` / `2.788` / `78.29%`** | **`22.69` / `0.2617` / `2.402` / `80.28%`** | **`1185.8 / 32.48 t/s`** |
| `IQ3_S` | 5.15 GiB | `22.47` / `0.3737` / `4.301` / `79.65%` | `6.09×10¹¹` / `26.02` / `0.00%` *(collapsed)* | `6.59×10¹⁰` / `23.48` / `0.00%` *(collapsed)* | `1154.9 / 28.02 t/s` |
| **`Q3_16`** | **5.02 GiB** | **`22.82` / `0.4476` / `5.017` / `76.90%`** | **`25.64` / `0.4294` / `3.498` / `75.02%`** | **`25.31` / `0.3640` / `3.086` / `77.03%`** | **`1191.8 / 34.66 t/s`** |
| **`Q2_8`** | **4.14 GiB** | **`34.74` / `1.1433` / `7.987` / `60.92%`** | **`54.02` / `1.1985` / `7.799` / `59.57%`** | **`45.95` / `1.0913` / `7.399` / `59.62%`** | **`1260.3 / 37.02 t/s`** |
| `IQ2_M` | 4.07 GiB | `52.18` / `1.3385` / `9.226` / `60.25%` | *refused (requires imatrix)* | `3.15×10¹¹` / `25.32` / `0.00%` *(collapsed)* | — |
| **`Q2_16`** | **3.87 GiB** | **`74.94` / `1.8517` / `10.731` / `51.63%`** | **`85.06` / `1.7620` / `9.586` / `50.77%`** | **`52.87` / `1.2453` / `7.271` / `57.20%`** | **`1307.2 / 39.37 t/s`** |
| `IQ2_S` | 3.80 GiB | `83.19` / `1.9089` / `10.848` / `50.72%` | *refused (requires imatrix)* | `3.05×10⁹` / `20.44` / `0.00%` *(collapsed)* | `1168.9 / 32.75 t/s` |

> **Diagnostic Note on `IQ3_S` QAT Collapse**: Upstream `GGML_TYPE_IQ3_S` collapses to `10¹⁰–10¹¹` PPL (`0.00%` Top-1) on Google's `Q4_0` QAT checkpoint **even without imatrix** (`6.09×10¹¹`) and **even with `--token-embedding-type Q6_K`** (`6.59×10¹⁰`), taking down default `IQ3_S`, `IQ2_M`, and `IQ2_S` (which all use `IQ3_S` on protected or body layers). All four `Q3_8 / Q3_16 / Q2_8 / Q2_16` formats remain 100% stable both with and without imatrix.

#### B. Equal-Size Pure Body 0-Protection (`--pure --leave-output-tensor --token-embedding-type Q6_K`, + `imatrix`)

> Note: in upstream `llama.cpp` `src/llama-quant.cpp`, `LLAMA_FTYPE_MOSTLY_IQ2_S` maps its pure body type to `GGML_TYPE_IQ2_XS` (`2.3125 bpw`, `3.72 GiB`), while `LLAMA_FTYPE_MOSTLY_IQ2_M` maps to `GGML_TYPE_IQ2_S` (`2.5625 bpw`, `4.04 GiB`). Both exact size-matched pairs are reported below.

| BPW Tier | Format | Size | **Non-QAT** PPL / Mean KLD / p99 / Top-1 | **QAT** PPL / Mean KLD / p99 / Top-1 |
|---|---|---:|---|---|
| `3.3125 bpw` | **`pure Q3_16`** | **4.99 GiB** | **`23.44` / `0.4857` / `5.295` / `75.94%`** | **`26.87` / `0.4139` / `3.539` / `75.52%`** |
| `3.4375 bpw` | `pure Q3_K` | 5.15 GiB | `27.74` / `0.6501` / `6.661` / `73.27%` | `26.60` / `0.4114` / `3.124` / `74.86%` |
| `2.5625 bpw` | **`pure Q2_8`** | **4.04 GiB** | **`52.88` / `1.6393` / `9.878` / `52.84%`** | **`92.37` / `1.7295` / `10.231` / `51.16%`** |
| `2.5625 bpw` | `pure IQ2_S` (`--pure IQ2_M`) | 4.04 GiB | `108.24` / `2.1267` / `12.184` / `50.92%` | — |
| `2.3125 bpw` | `pure IQ2_XS` (`--pure IQ2_S`) | 3.72 GiB | `207.97` / `3.0236` / `14.154` / `41.11%` | `841.42` / `4.1388` / `14.820` / `24.50%` |
| `2.3125 bpw` | **`pure Q2_16`** | **3.72 GiB** | `297.77` / `3.4247` / `14.705` / `32.37%` | — |

#### C. PR #15550 `--target-size 4.5gib` Pareto Optimization (`329` quantized tensors)

| Model Variant | Actual Size | PPL30c | Mean KLD | 99% KLD | Same Top-1 | PR #15550 Selected Mix |
|---|---:|---:|---:|---:|---:|---|
| **Non-QAT** | 4.50 GiB | `25.77` | `0.4966` | `5.108` | `76.26%` | **`153×Q3_16 + 63×Q3_8`** *(66%)* + `99×IQ3_XXS + 8×IQ3_S + 3×Q2_8 + 3×Q2_K`, `token_embd=Q3_8` |
| **QAT** | 4.50 GiB | `29.31` | `0.5126` | **`4.183`** | `73.36%` | **`272×Q3_16` *(82.7% alone!)* + `3×Q3_8 + 6×Q2_8 + 1×Q2_16`** *(85.7% total)* + `43×IQ3_XXS + 4×Q2_K`, `token_embd=Q3_16` |

> **Highlights on Gemma 4 12B**:
> - **QAT unleashes `Q2_16` (`3.87 GiB`, `39.37 t/s`)**: Cuts PPL by **`-22.07`** (`74.94 → 52.87`) and Mean KLD by **`-32.7%`** (`1.8517 → 1.2453`, Top-1 `51.63% → 57.20%`) as QAT suppresses intra-group outliers for `g=16` micro-blocks.
> - **Tail KLD (`99% KLD`) plunges `32%–39%` on QAT**: `Q3_8` (`3.673 → 2.402`), `Q3_16` (`5.017 → 3.086`), `Q2_16` (`10.731 → 7.271`).
> - **No-imatrix `Q3_8` (`5.42 GiB`) beats larger `Q3_K_M` (`5.67 GiB`) on QAT**: `23.50 / 0.3072` vs `24.88 / 0.3187` while 250 MiB smaller and faster (`+6.9% pp512`, `+8.7% tg128`).
> - **Equal-size `pure Q2_8` (`4.04 GiB`) halves PPL vs `pure IQ2_S` (`4.04 GiB`)**: `52.88 / 1.6393` vs `108.24 / 2.1267` (`-22.9%` Mean KLD). On `2.3125 bpw`, `pure Q2_16` trails `pure IQ2_XS` under 0-protection (`297.77` vs `207.97`) but flips ahead once default protection is enabled (`74.94` vs `83.19` non-QAT, `52.87` QAT).
> - **PR #15550 `Q2_K` outlier analysis**: On the 4 super-outlier layers where PR #15550 retained `Q2_K` (`blk.3/9/10.ffn_down`, `blk.11.attn_output`, with `152×–11,234×` imatrix spikes carrying `35%–77%` of channel mass), `Q2_8` wins unweighted MSE by `~20%` (`0.072` vs `0.091`) while `Q2_K`'s dual FP16 `d/dmin` + 4-bit `scale/min` + uncapped imatrix wins weighted `IM_rMSE` by `11%–43%`.

---

## 4. Kernel Optimization Breakdown

- **Pure `MUL_MAT(4096, 512, 14336)` (RTX 4060 `sm_89`, `test-backend-ops perf`)**:
  - **`Q3_8`**: **`28.17 TFLOPS`** (beats `Q3_K` `26.36` & `IQ3_S` `26.23`!)
  - **`Q2_8`**: **`25.80–28.22 TFLOPS`** | **`Q2_16`**: **`25.41 TFLOPS`** | **`Q3_16`**: **`20.61 TFLOPS`**
- **CPU AVX2 Tiled GEMM (`ggml/src/ggml-cpu/tiled/tiled.cpp`, `tiled-kernel.cpp`)**:
  - `tiled_matmul_dispatch<BlockType, SUBBLK=16, HAS_MIN=false, BIAS=128, ACTBIAS=false>` with custom `tiled_unpack_src1_q8_0` and `hm[2]` dual-half super-scale normalization (`scales_row <= 1536`, overflow-proof in `int32`), delivering **3.5×–5.6× pure CPU prefill speedup** (verified 440/440 PASS on `test-backend-ops -b CPU`).
- **CPU AVX2 & ARM64 NEON `vec_dot`**:
  - x86 AVX2 (`arch/x86/quants.c`): zero-stack pure-register unpacking (`vpsrlvd` / `vpshufb`).
  - ARM64 NEON (`arch/arm/quants.c`): pure-register `vshlq_u32` / `vzip_u8` / `vzip_u16` + `ggml_vqtbl1q_s8` + `ggml_vdotq_s32` for all 4 formats, with portable scalar C fallback (`_generic`) verified 42/42 PASS.
- **CUDA MMQ & MMVQ (`mmq-load-tiles.cuh`, `vecdotq.cuh`)**:
  - `2× SoA` 2-byte alignment + L1-cached precomputed scaled codebook LUTs (`__ldg`) eliminate 100% of `LDG.E.U8` and achieve `STACK: 0` / `LOCAL: 0` / `LDL/STL: 0`, with HIP-portable `ggml_cuda_byte_perm`.
- **Vulkan Backend (`ggml/src/ggml-vulkan/`)**:
  - Native GLSL compute shaders (`dequant_q3_8/q3_16/q2_8/q2_16.comp`, `mul_mat_vec_q3_8/q3_16/q2_8/q2_16.comp`), `get_rows_quant` (`dequant_funcs.glsl`), unified `mul_mm` (`mul_mm_funcs.glsl`), and Cooperative Matrix 2 (`dequant_funcs_cm2.glsl` / `mul_mm_cm2.comp`), verified **284/284 PASS** on `test-backend-ops -b Vulkan0` + end-to-end `llama-bench`.
- **Lossless Quantizer Acceleration (`ggml/src/ggml-quants.c`)**:
  - Runtime-dispatched `__attribute__((target("avx2,fma")))` 8-wide branchless balanced decision trees + factored `s²` error + center-out `delta` search with early-abort + post-search single-pass bit-packing (with matching portable scalar fallback):
  - `LFM2.5-230M` pure body quantization (`8` threads): **`Q3_8` `2.62s` (3.4×)**, **`Q3_16` `2.26s` (4.0×)**, **`Q2_8` `2.39s` (2.6×)**, **`Q2_16` `1.65s` (3.5×)** — faster than upstream `Q2_K` (`5.29s`), `IQ2_M` (`4.72s`), and `IQ3_S` (`9.51s`) with identical PPL (`0.00` loss); Gemma 4 12B `Q3_16` quantizes in `1m 55s`.
