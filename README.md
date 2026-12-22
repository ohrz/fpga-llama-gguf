# fpga-llama-gguf

This project adds an AMD **Alveo U50** backend to [llama.cpp](https://github.com/ggml-org/llama.cpp). The backend
moves the token generation (decode) of Qwen3.5 models to the card.

An HLS kernel with 20 engines calculates the matrix-vector products and the related layer operations. The kernel
reads the weights in their **original GGUF quantization** (Q4_0 and Q8_0, with a build switch also Q5_K and Q6_K).
There is no requantization, if you do not select the two-stage output head.
Because of this, the card calculates the same model as the CPU.

> **Pre-release.** We tested the project on one machine with Qwen3.5-4B and Qwen3.5-9B only. Read
> [Limitations](#limitations) before you use it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-dark.png">
  <img alt="Token generation speed in tokens/s, CPU only, Alveo U50, Alveo U50 with the two-stage output head: 15.0, 38.0 and 41.3 for Qwen3.5-4B Q4_0 without K-quants; 10.7, 25.5 and 26.8 for Qwen3.5-4B Q8_0; 9.3, 22.3 and 24.2 for Qwen3.5-9B Q4_0 without K-quants" src="docs/images/benchmark-light.png">
</picture>

## Results

The table gives the token generation speed in tokens/s. We used `llama-bench` with 128 generated tokens and 16
threads. The U50 values are the mean of 5 runs. The CPU values are the mean of 3 runs. The CPU is the host CPU of
the card: AMD Ryzen Threadripper 1950X, 16 cores, no AVX-512.

| Model (GGUF) | CPU only | Alveo U50 | Speed-up | U50, two-stage output head ² | Speed-up |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B Q4_0 without K-quants ¹ | 14.99 | 37.98 | 2.53× | **41.27** | 2.75× |
| Qwen3.5-4B Q8_0 | 10.72 | 25.46 | 2.37× | **26.83** | 2.50× |
| Qwen3.5-9B Q4_0 without K-quants ¹ | 9.35 | 22.30 | 2.39× | **24.19** | 2.59× |

¹ Our own files: Q8_0 for the output head and `ssm_out`, Q4_0 for all `ffn_down` matrices. Refer to
[Files without K-quants](#files-without-k-quants).
² Set `GGML_XRT_HEAD_RESCORE=256`. This option is an approximation. It is off by default (refer to
[docs/DESIGN.md](docs/DESIGN.md#3-ggml-backend-llamacppoverlayggmlsrcggml-xrt)).

The bitstream has 20 engines, a kernel clock of 100 MHz and an HBM clock of 425 MHz. It does not have the K-quant
path (refer to [docs/BUILD.md](docs/BUILD.md#3-fpga-bitstream)). All values use the direct register start of the kernel
(refer to [docs/BUILD.md](docs/BUILD.md#43-direct-start)). We measured the U50 values on 2026-12-22 and the CPU
values on 2026-12-20, on the same host with llama.cpp `b9972`. The PCIe link ran at 8 GT/s x8.

### Performance history

All values are in tokens/s. We measured them on the same host with the same models.

| Date | Change | Engines | Kernel / HBM clock | 4B Q4_0 | 4B Q8_0 | 9B Q4_0 |
| --- | --- | --- | --- | --- | --- | --- |
| – | CPU only (October 2026) | – | – | 15.87 | 10.75 | 9.98 |
| 2026-10-07 | first pre-release | 16 | 96.1 MHz / – | 22.13 | 15.96 ¹ | 14.17 |
| 2026-10-10 | fused commands, DeltaNet state in the chip | 16 | 100 MHz / 346.6 MHz | 24.17 | 18.31 | 15.88 |
| 2026-11-07 | bitstream of 2026-10-10 with the current backend ² | 16 | 100 MHz / 346.6 MHz | 27.93 | 19.39 | 17.38 |
| 2026-11-07 | `ssm_out` in the DeltaNet pass, sigmoid gate, cycle trace | 16 | 98.8 MHz / 395.1 MHz | 27.88 | 18.61 | 17.13 |
| 2026-11-07 | 20 engines, output head on the card | 20 | 94.8 MHz / 347.9 MHz | 30.66 | 21.13 | 19.26 |
| 2026-12-09 | same bitstream, PCIe link at 8 GT/s instead of 5 GT/s | 20 | 94.8 MHz / 347.9 MHz | 31.11 | 21.23 | 19.40 |
| 2026-12-20 | same bitstream, weight arenas of 252 MiB instead of 250 MiB | 20 | 94.8 MHz / 347.9 MHz | 31.10 | 21.26 | 19.46 |
| 2026-12-22 | kernel without K-quants, two-phase DeltaNet step, less area | 20 | 100 MHz / 409.6 MHz | 35.83 ³ | 24.52 | 21.44 ³ |
| 2026-12-22 | same bitstream, recorded launches in the backend | 20 | 100 MHz / 409.6 MHz | 37.54 ³ | 25.25 | 22.05 ³ |
| 2026-12-22 | packed `ssm_out` weights | 20 | 100 MHz / 425 MHz | 37.98 ³ | 25.46 | 22.30 ³ |
| 2026-12-22 | same bitstream, two-stage output head (approximation, option) | 20 | 100 MHz / 425 MHz | **41.27** ³ | **26.83** | **24.19** ³ |

¹ 64 generated tokens.
² We did not isolate the cause of the difference to the row above.
³ Files without K-quants. With the bitstream of the row 2026-12-20, these files gave 30.63 (4B) and 19.16 (9B) tokens/s.

Notes:

- The memory bandwidth limits the decode speed. The 20 engines read the weights from HBM at a maximum of 128 GB/s
  (20 × 64 bytes × 100 MHz). For a full token, the card gets 111–118 GB/s (with the two-stage output head).
- Without the direct register start, each of the 9–14 kernel launches for a token takes 0.2 ms more. The speed
  then decreases by 12–15 %.
- The prompt (prefill) runs on the CPU at CPU speed. The card does not make it faster. Refer to
  [Limitations](#limitations).

## Function

```
 Host                                                    Alveo U50
 ┌──────────────────────────────────┐                    ┌─────────────────────────────────────────────┐
 │ llama.cpp: ggml graph, one token │                    │ kernel gemvqc16 (fpga/src)                  │
 │ ggml scheduler: splits           │   command list     │  command loop                               │
 │  ├─ XRT backend (llama.cpp/      │ ─────────────────► │  quantizer ─► 20 GEMV engines ─► result     │
 │  │  overlay): fusions, lists     │   direct start     │  writer (SwiGLU, add, convolution)          │
 │  └─ CPU backend: attention core, │ ◄───────────────── │  4 DeltaNet units, element-wise unit        │
 │     Q4_1 matrices, sampler       │   results for CPU  │                                             │
 └──────────────────────────────────┘                    │ HBM2: weights 20 × 252 MiB (one channel for │
                                                         │ each engine), activations, DeltaNet states  │
                                                         └─────────────────────────────────────────────┘
```

- **Command lists.** The backend puts a sequence of supported ggml nodes into one command list. It starts the
  kernel one time for each list. A token needs 9 launches. Files with Q4_1 matrices need more. The activations stay
  on the card between the commands.
- **Fused commands.** One pass does a maximum of four GEMVs on the same input and quantizes the input one time. The
  result writer applies SwiGLU, the residual add and the convolution. The kernel applies the norm of the next layer
  when it quantizes the input of that layer.
- **GGUF weights.** At load time, the backend arranges the scales and quants of each weight tensor into 64-byte
  words. The bits do not change.
- **DeltaNet on the card.** The recurrent states of Qwen3.5 stay in HBM. One command does a full Gated DeltaNet step
  on a copy of the state in the chip. The same pass calculates the output projection (`ssm_out`).
- **Work on the CPU:**
  - the attention core (QK, softmax, V) of the 8 attention layers
  - the prompt and the sampler
  - tensors in formats that the card does not support.

For the full flow diagram and more data, refer to [docs/DESIGN.md](docs/DESIGN.md). For the plan to increase the
speed, refer to [docs/ROADMAP.md](docs/ROADMAP.md).
For a study of how to keep several models in HBM and change the FPGA configuration, refer to
[Model changes on the U50](docs/MODEL-SWITCHING-STE.md). The current backend does not implement this proposal.

## Requirements

| Item | Tested with |
| --- | --- |
| Card | AMD Alveo U50 (`xcu50-fsvh2104-2-e`, 8 GB HBM2), deployment platform `xilinx_u50_gen3x16_xdma_5_202210_1` |
| Host | Linux (Ubuntu 24.04), x86-64, GCC 13, CMake 3.14 or later, Ninja, git |
| Run time | AMD XRT 2.26.0 (upstream tag `202620.2.26.149`, commit `ca87dd5c`) with its `xocl` driver |
| Bitstream build | **Vitis / Vivado 2025.2** (with Vitis HLS), 48 GB RAM, 3–4 hours |
| llama.cpp | commit **`c92e806d1c81091c9035edce99c35374da1b465e`** (11 July 2026) with the patches of this repository |

The build script downloads llama.cpp at the commit above (release `b9972`). All values in the tables use this
version. To build with release `b12602` (November 2026), set `LLAMA_CPP_VERSION=b12602`. We tested `b12602` in the
emulator and on the card. On the card, `b12602` is 0.43–0.49 ms slower for each token than `b9972`. Release `b13119`
(December 2026, `LLAMA_CPP_VERSION=b13119`) is 0.8–1.1 ms slower for each token than `b9972`. For the status,
refer to [docs/ROADMAP.md](docs/ROADMAP.md#35-newer-llamacpp).

## Quick start

1. Build llama.cpp with the U50 backend. The script applies the patches.

   ```bash
   source /opt/xilinx/xrt/setup.sh
   scripts/build_llama.sh                      # result: build/llama.cpp/build/bin
   ```

2. Build the bitstream (3–4 hours, Vitis/Vivado 2025.2). The build switches are those of the results table.

   ```bash
   DEFINES="-DGEMVQ_HAS_K=0 -DGEMVQC_GDN_TWO_PHASE=1" scripts/build_xclbin.sh
                      # result: build/xclbin/gemvqc16.xclbin
   ```

3. Download the model files (refer to [Test data](#test-data)).
4. Run llama.cpp on the card.

   ```bash
   export GGML_XRT_KERNEL=gemvqc16
   export GGML_XRT_XCLBIN=$PWD/build/xclbin/gemvqc16.xclbin
   export OMP_WAIT_POLICY=ACTIVE
   build/llama.cpp/build/bin/llama-cli -m models/Qwen3.5-4B-Q8_0.gguf -ngl 99 -no-cnv -n 64 -p "The capital of France is"
   build/llama.cpp/build/bin/llama-bench -m models/Qwen3.5-4B-Q8_0.gguf -ngl 99 -p 512 -n 128 -r 3 -t 16
   ```

5. To compare CPU only and U50 for the three downloaded models, run `scripts/benchmark.sh`.

The first run uploads the repacked weights to the card. Because of this, the first run is slower than the next
runs.

To check the results of the card, set `GGML_XRT_VERIFY_CALLS=1000`. The backend then compares the first 1000
offloaded operations with a CPU reference. It shows `XRT-VERIFY: PASS` for each operation, or it stops. For the full
build procedure, the options and the fault isolation, refer to **[docs/BUILD.md](docs/BUILD.md)**.

To use the backend without a card, use the emulator:

1. Build with `VITIS_INCLUDE=/opt/Xilinx/2025.2/Vitis/include scripts/build_llama.sh`.
2. Run with `GGML_XRT_EMULATE=1`.

The host then runs the C++ model of the kernel. The emulator is slow: one to two minutes for each token of the 4B
model.

## Test data

We used these files and the [files without K-quants](#files-without-k-quants). They are not in this repository. Download
the files of the table from Hugging Face. Then compare the SHA-256 values with the table.

| File | Size (bytes) | SHA-256 |
| --- | --- | --- |
| [`Qwen3.5-4B-Q4_0.gguf`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-Q4_0.gguf) | 2,583,221,408 | `298fcb5fe7a77ccc79745ae24751560c5ac56874caff4bb39b1f2055bd72b8bb` |
| [`Qwen3.5-4B-Q8_0.gguf`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-Q8_0.gguf) | 4,482,403,488 | `10cc391b403021dd11c614679d2fd92f611c3681d29e29651b717316965d61e1` |
| [`Qwen3.5-9B-Q4_0.gguf`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/main/Qwen3.5-9B-Q4_0.gguf) | 5,379,417,312 | `17670346b4260ddcb0173965145155885024f3c9a4a24389a3370751edbcde24` |

Sources: [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) and
[unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF). These files are quantizations of
[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
(Apache-2.0).

```bash
mkdir -p models
curl -L -o models/Qwen3.5-4B-Q8_0.gguf \
  https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q8_0.gguf
sha256sum models/Qwen3.5-4B-Q8_0.gguf
```

The "Q4_0" files contain more than one format: Q5_K for `ssm_out`, Q6_K for the output head and Q4_1 for four
`ffn_down` matrices. The bitstream of the results table does not calculate these formats. The CPU then calculates
these matrices. The 4B Q4_0 file gave only 24.5 tokens/s with the first bitstream of 2026-12-22. Use a Q8_0 file or a
file without K-quants.

### Files without K-quants

We made these files from the original model with an importance matrix. The commands below make the 4B file. They need
22 GB of disk space.

1. Build llama.cpp with `scripts/build_llama.sh`.
2. Download [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) to the directory `models/Qwen3.5-4B`.
3. Put a general text into the file `models/calibration.txt`. We used `calibration_datav3.txt` (280 KB).
4. Run these commands in the root directory of the repository:

   ```bash
   L=build/llama.cpp
   cmake --build $L/build --target llama-imatrix llama-quantize
   python3 -m venv build/venv
   build/venv/bin/pip install -r $L/src/requirements/requirements-convert_hf_to_gguf.txt
   build/venv/bin/python $L/src/convert_hf_to_gguf.py models/Qwen3.5-4B --outtype bf16 \
       --outfile models/Qwen3.5-4B-BF16.gguf
   $L/build/bin/llama-imatrix -m models/Qwen3.5-4B-BF16.gguf -f models/calibration.txt -dev none \
       -c 512 -b 512 --process-output --no-ppl -o models/4B.imatrix.gguf
   $L/build/bin/llama-quantize --imatrix models/4B.imatrix.gguf \
       --token-embedding-type q8_0 --output-tensor-type q8_0 --tensor-type "ssm_out=q8_0" \
       --tensor-type "ssm_alpha=q8_0" --tensor-type "ssm_beta=q8_0" --tensor-type "ffn_down=q4_0" \
       models/Qwen3.5-4B-BF16.gguf models/Qwen3.5-4B-Q4_0-nok.gguf q4_0
   ```

- `llama-imatrix` runs on the CPU with `-dev none`. Without this option, it tries to use the card and stops. On a CPU with
  16 cores, this step takes about 11 minutes.
- For the 9B model, use `--token-embedding-type q4_0`. The 4B model uses the token embedding as its output head.
- The result is not bit-identical to our file, because the importance matrix is different in the last digits. In a test,
  0.04 % of the bytes of the Q4_0 matrices were different. The perplexity was the same (9.81).
- On wikitext-2 (200 × 512 tokens), the perplexity was almost the same as for the "Q4_0" files of the table: 0.3 % lower
  for 4B, 0.2 % higher for 9B. Without the importance matrix, the files are worse.

## Limitations

- **Token generation only.** The prompt (batched matrix multiplication) runs on the CPU at CPU speed. The Q4_0
  weights stay in the repack format of the CPU. The backend restores the GGUF layout for its upload.
- **No speed-up for small models.** For each layer, the attention goes back to the CPU. The launch time and the copy
  time are then larger than the gain. Qwen2.5-0.5B ran at 0.3–0.5× of the CPU speed.
- **Model size.** The repacked weights must fit into the HBM arenas (20 × 252 MiB, tested on the card). The 9B file
  without K-quants needs less than 251 MiB for each engine with its output head. A 9B Q8_0 model does not fit. If only the output head does not fit, it stays on the CPU. The backend then shows `XRT Backend: output head on the CPU`.
- **Formats.** The bitstream of the results table supports Q4_0 and Q8_0. A kernel with the K-quant path also supports
  Q5_K and Q6_K. Q4_1 and all other quantizations stay on the CPU. The matrix width must be a multiple of 128 (256 for
  K-quants) and a maximum of 16384.
- **Numerics.** The results agree with the CPU in the tolerance, but they are not bit-identical. The card
  calculates each row exactly: integer products for each block, exact scale products, a fixed-point sum for each
  row and one rounding to FP32. The CPU kernels of ggml round in FP32 at each step.
- **Text.** In a greedy test with 16 tokens, the text was the same as on the CPU for the two Q4_0 models.
  Qwen3.5-4B Q8_0 had a different text from the third token. The 4B file without K-quants had a different text in the
  second half. All checked operations were in the tolerance. We did this test with the bitstream of 2026-11-07. The
  bitstreams of 2026-12-22 round the DeltaNet step differently in the last bits. We did not compare their text with the CPU.
- **Hardware.** We tested one U50 in one host. The PCIe link of this host runs at 8 GT/s x8. We tested two XRT
  versions (refer to [docs/BUILD.md](docs/BUILD.md#1-prerequisites)). We did not test other platform versions or
  other cards.
- **Timing.** The kernel clock meets 100 MHz. The HBM clock does not meet the platform value of 450 MHz. `v++` decreased
  it to 425 MHz. A different run of `v++` can give different clocks.
- **HBM power.** The card has a limit of 10 W for the HBM. The token generation uses up to 8.8 W. Because of this,
  a kernel that reads much more data for each second is not possible on this card (refer to
  [docs/ROADMAP.md](docs/ROADMAP.md#33-higher-bandwidth-limit)).

## Repository layout

| Path | Content |
| --- | --- |
| `fpga/src/` | HLS kernel `gemvqc16`, its HLS timing directives, the headers for the kernel and the host (weight layout, CPU reference) |
| `fpga/connectivity.cfg` | HBM port assignment of the kernel for the linker |
| `llama.cpp/overlay/` | ggml backend `ggml-xrt`, copied into the llama.cpp tree |
| `llama.cpp/patches/` | patches to llama.cpp, applied in sequence. `b12602/` and `b13119/` have the patches that are different for these releases |
| `scripts/` | `build_llama.sh` and `build_xclbin.sh` (the two build steps), `benchmark.sh` |
| `docs/` | build guide, design description, roadmap, benchmark images |

## License

The code in this repository has the **Apache License 2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)). The patches
change llama.cpp (MIT). It needs XRT, Vitis and the Alveo platform of AMD under their licenses. Refer to
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

This project has no relation to AMD, Hugging Face, llama.cpp, unsloth or Alibaba. Product names are trademarks of
their owners. This repository does not contain a bitstream, a model or a third-party tool.
