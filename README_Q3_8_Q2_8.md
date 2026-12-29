# `llama.cpp` — Native `Q3_8` (3.5625 bpw), `Q3_16` (3.3125 bpw), `Q2_8` (2.5625 bpw) & `Q2_16` (2.3125 bpw) Quantization

This fork adds native support for a four-tier family of zero-bias, asymmetric mirror-codebook micro-block quantization formats (`QK = 256`, `2× SoA`, 2-byte aligned) across `ggml` CPU (**AVX2 + Tiled GEMM + ARM64 NEON + portable scalar + runtime-dispatched AVX2+FMA quantizer**), CUDA (**MMVQ + INT8 Tensor Core MMQ + HIP-compatible `ggml_cuda_byte_perm`**), **Vulkan** (`dequant`, `mul_mat_vec`, unified `mul_mm`, `get_rows`, `coopmat2`), `llama-quantize` (**static mixed-precision + PR #15550 `--target-bpw`/`--target-size` Pareto solver + `imatrix`**), and `gguf-py`:

- **`Q3_8`** (`GGML_TYPE_Q3_8 = 44`, `LLAMA_FTYPE_MOSTLY_Q3_8 = 43`, `114 B / 256 w` = **3.5625 bpw**, 8w micro-block)
- **`Q3_16`** (`GGML_TYPE_Q3_16 = 47`, `LLAMA_FTYPE_MOSTLY_Q3_16 = 46`, `106 B / 256 w` = **3.3125 bpw**, 16w micro-block — 3.6% smaller than `Q3_K` / `IQ3_S`)
- **`Q2_8`** (`GGML_TYPE_Q2_8 = 45`, `LLAMA_FTYPE_MOSTLY_Q2_8 = 44`, `82 B / 256 w` = **2.5625 bpw**, 8w micro-block — matches `IQ2_S`)
- **`Q2_16`** (`GGML_TYPE_Q2_16 = 46`, `LLAMA_FTYPE_MOSTLY_Q2_16 = 45`, `74 B / 256 w` = **2.3125 bpw**, 16w micro-block — matches `IQ2_XS`)

For complete PPL, KL Divergence, pure CPU Tiled GEMM / RTX 4060 CUDA throughput benchmarks, and kernel audit details, see **[BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)**.

Sample ready-to-run GGUFs on HuggingFace:
- **Small (`LFM2.5-230M`)**: **[Gavin-chen/LFM2.5-230M-Q3_8-Q2_8-GGUF](https://huggingface.co/Gavin-chen/LFM2.5-230M-Q3_8-Q2_8-GGUF)**
- **Flagship 12B (`Gemma-4-12B-It-QAT`)**: **[Gavin-chen/gemma-4-12B-it-qat-Q3_8-Q2_8-GGUF](https://huggingface.co/Gavin-chen/gemma-4-12B-it-qat-Q3_8-Q2_8-GGUF)**

---

## Quick Benchmark Reference (RTX 4060 `sm_89` + AVX2 Tiled CPU)

### `Qwen3.5-9B` (Pure 0-Protection, 50 chunks vs `Q4_K_S`)

| Format | Size | WikiText-2 PPL | Mean KLD vs `Q4_K_S` | Same Top-1 | CUDA `pp512` | CUDA `tg128` |
|---|---:|---:|---:|---:|---:|---:|
| `Q4_K_S` (base) | 5.01 GiB | `7.5640` | `0.0000` | `100.00%` | `1759.1 t/s` | `40.39 t/s` |
| **`Q3_8`** | **4.18 GiB** | **`7.7986`** | **`0.0689`** | **`88.75%`** | **`1805.4 t/s`** | **`47.86 t/s`** |
| `IQ3_S` | 4.08 GiB | `8.0684` | `0.0740` | `87.98%` | `1072.9 t/s` | `39.27 t/s` |
| `Q3_K` | 4.08 GiB | `8.5682` | `0.1250` | `84.65%` | `1661.6 t/s` | `48.47 t/s` |
| **`Q3_16`** | **3.98 GiB** | **`7.9501`** | **`0.0890`** | **`87.29%`** | **`1824.3 t/s`** | **`50.82 t/s`** |
| **`Q2_8`** | **3.38 GiB** | **`9.8215`** | **`0.3236`** | **`75.43%`** | **`1893.5 t/s`** | **`53.49 t/s`** |
| `IQ2_XS` / `IQ2_S` | 3.18 GiB | `10.5245` | `0.3834` | `72.76%` | `1719.0 t/s` | `47.80 t/s` |
| **`Q2_16`** | **3.18 GiB** | **`11.2164`** | **`0.4386`** | **`70.49%`** | **`1898.5 t/s`** | **`55.86 t/s`** |

### `LFM2.5-230M` — Dynamic Mixed-Precision (`PR #15550` & Unsloth Dynamic) & CPU Tiled GEMM

| Strategy / Variant | Size | Full WikiText-2 PPL | Mean KLD vs `F16` | Same Top-1 |
|---|---:|---:|---:|---:|
| `Unsloth UD-Q3_K_XL` (official) | 133.22 MiB | `40.76` | `0.1607` | `76.54%` |
| **`PR #15550 --target-size 133mib`** | **132.94 MiB** | **`38.95`** | **`0.0534`** | **`85.34%`** |
| **`Q3_8` (`UD-Q3_K_XL` prot, no IQ)** | **134.64 MiB** | **`38.66`** | **`0.1231`** (**-23.4%**) | **`78.80%`** |
| **`Q3_8` (default static mixed-prec)** | **124.95 MiB** | **`37.75`** | **`0.2249`** | **`72.80%`** |
| `Unsloth UD-IQ2_M` (official) | 100.57 MiB | `73.07` | `0.7153` | `55.36%` |
| **`PR #15550 --target-size 100.5mib`** (`35×Q3_16+34×Q3_8+14×IQ4_XS`) | **100.49 MiB** | **`43.75`** | **`0.2801`** (**-60.8%**) | **`69.16%`** |
| **`Q2_8 + Q3_8` (`UD-IQ2_M` no IQ)** | **102.83 MiB** | **`66.61`** | **`0.6567`** (**-8.2%**) | **`57.00%`** |
| **`Q2_16` (`UD-IQ2_M` 2-bit swap vs `UD-IQ2_XS` `108.56`)** | **97.43 MiB** | **`97.26`** | **`0.9753`** | **`49.86%`** |

- **Pure CPU Tiled GEMM (`LFM2.5-230M` `pp512`, `-dev none -ngl 0 -t 8`)**: `Q3_8` = **`897.8 t/s`** (**5.6×**), `Q3_16` = **`859.6 t/s`**, `Q2_8` = **`955.5 t/s`** (**4.4×**), `Q2_16` = **`950.6 t/s`** (**3.9×**).
- **Pure `MUL_MAT(4096, 512, 14336)` (RTX 4060)**: **`Q3_8` = 28.17 TFLOPS**, **`Q2_8` = 25.80–28.22 TFLOPS**, **`Q2_16` = 25.41 TFLOPS**, **`Q3_16` = 20.61 TFLOPS**.

### `Gemma-4-12B-It` — Non-QAT (`IQ4_XS`) vs QAT (`Q4_0`) (Chat-Aligned 30c, Default Mixed-Precision)

| Format | Size | Non-QAT (+im) PPL / KLD / Top-1 | QAT (no im) PPL / KLD / Top-1 | QAT (+im) PPL / KLD / Top-1 | RTX 4060 `pp512 / tg128` |
|---|---:|---|---|---|---|
| `Q3_K_M` | 5.67 GiB | `21.15` / `0.2961` / `81.69%` | `24.88` / `0.3187` / `78.71%` | `22.21` / `0.2365` / `82.05%` | `1109.5 / 29.88 t/s` |
| **`Q3_8`** | **5.42 GiB** | **`21.36` / `0.3006` / `81.96%`** | **`23.50` / `0.3072` / `78.29%`** | **`22.69` / `0.2617` / `80.28%`** | **`1185.8 / 32.48 t/s`** |
| **`Q3_16`** | **5.02 GiB** | **`22.82` / `0.4476` / `76.90%`** | **`25.64` / `0.4294` / `75.02%`** | **`25.31` / `0.3640` / `77.03%`** | **`1191.8 / 34.66 t/s`** |
| **`Q2_8`** | **4.14 GiB** | **`34.74` / `1.1433` / `60.92%`** | **`54.02` / `1.1985` / `59.57%`** | **`45.95` / `1.0913` / `59.62%`** | **`1260.3 / 37.02 t/s`** |
| **`Q2_16`** | **3.87 GiB** | **`74.94` / `1.8517` / `51.63%`** | **`85.06` / `1.7620` / `50.77%`** | **`52.87` / `1.2453` / `57.20%`** | **`1307.2 / 39.37 t/s`** |
| `IQ3_S / IQ2_M / IQ2_S` | `3.80–5.15 GiB` | `22.47 / 52.18 / 83.19` | `IQ3_S`: `6.09×10¹¹` *(collapsed)* | `10⁹–10¹¹` *(collapsed)* | `1155–1169 / 28.0–32.8 t/s` |

- On QAT `--target-size 4.5gib`, PR #15550 selects **`272×Q3_16` (82.7% of all 329 tensors)** + `3×Q3_8 + 6×Q2_8 + 1×Q2_16` (**85.7% new formats**), hitting `29.31 PPL / 0.5126 KLD / 4.183 p99 / 73.36% Top-1`.
- On equal-size 0-protection (`4.04 GiB`, `2.5625 bpw`), `pure Q2_8` halves PPL vs `pure IQ2_S` (`52.88 / 1.639` vs `108.24 / 2.127`).

---

## Building & Quantizing

```bash
git clone https://github.com/Gavin0725/llama.cpp-q3_8.git
cd llama.cpp-q3_8
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DGGML_NATIVE=ON
cmake --build build -j "$(nproc)"

# Default static mixed-precision (zero IQ kernels) with importance matrix
./build/bin/llama-quantize --imatrix model.imatrix.gguf model-f16.gguf model-Q3_8.gguf  Q3_8  8
./build/bin/llama-quantize --imatrix model.imatrix.gguf model-f16.gguf model-Q3_16.gguf Q3_16 8
./build/bin/llama-quantize --imatrix model.imatrix.gguf model-f16.gguf model-Q2_8.gguf  Q2_8  8
./build/bin/llama-quantize --imatrix model.imatrix.gguf model-f16.gguf model-Q2_16.gguf Q2_16 8

# Automatic PR #15550 Pareto mixed-precision targeting exact size or bpw
./build/bin/llama-quantize --imatrix model.imatrix.gguf --target-size 100.5mib model-f16.gguf model-auto.gguf Q3_8 8

# Verification test suites (42/42 quantize-fns, 440/440 CPU + ARM64 NEON, 284/284 CUDA0, 284/284 Vulkan0)
./build/bin/test-quantize-fns
./build/bin/test-backend-ops test -b CPU     -p "q3_8|q3_16|q2_8|q2_16"
./build/bin/test-backend-ops test -b CUDA0   -p "q3_8|q3_16|q2_8|q2_16"
./build/bin/test-backend-ops test -b Vulkan0 -p "q3_8|q3_16|q2_8|q2_16"
```
