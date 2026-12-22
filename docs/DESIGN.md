# Design description

## 1. Principle

Token generation reads each weight one time for each token. The U50 has 8 GB of HBM2 with a peak bandwidth of
316 GB/s. The host CPU of the test machine has 60 GB/s.

The kernel keeps the quantized weights in HBM. 20 engines read them. Each engine reads its own HBM port at one
64-byte word for each clock. The weights stay in the original GGUF quantization. Because of this, the card
calculates the same model as the CPU. The two-stage output head (section 3) is an exception. It is off by default.

### 1.1 Data flow for one token

```mermaid
flowchart TD
  subgraph HOST["Host: llama.cpp"]
    G["ggml graph for one token"] --> SCH["ggml scheduler: splits"]
    SCH -->|"supported nodes"| BE["XRT backend: plan cache, fusions, command list"]
    SCH -->|"other nodes"| CPU["CPU backend: attention core, Q4_1 matrices, sampler"]
  end
  subgraph CARD["Alveo U50: kernel gemvqc16"]
    CMD["Command loop: max. 128 commands for each launch"]
    QZ["Quantizer: Q8_0 or Q8_K, deferred norm"]
    ENG["20 GEMV engines: 64 bytes for each clock"]
    RW["Result writer: SwiGLU, residual add, convolution"]
    GDN["4 DeltaNet units: state copy in URAM"]
    EW["Element-wise unit: norm, add, mul, unary, RoPE"]
  end
  subgraph MEM["HBM2: 8 GB"]
    W["w0..w19: weights, 20 x 252 MiB"]
    ACT["act: activations 64 MiB, cmds: 4 KiB"]
    ST["st0..st3: DeltaNet states"]
  end
  BE -->|"inputs, command list, direct start"| ACT
  ACT --> CMD
  CMD --> QZ --> ENG --> RW --> ACT
  W -->|"max. 128 GB/s"| ENG
  CMD --> GDN
  ST <--> GDN
  GDN -->|"step output"| ENG
  CMD --> EW
  EW <--> ACT
  ACT -->|"results that the CPU reads"| CPU
  CPU -->|"next split"| BE
```

The sequence for one token:

1. llama.cpp makes the ggml graph. The scheduler divides it into splits.
2. The backend makes one command list from each split of supported nodes.
3. The backend writes the inputs and the list to HBM and starts the kernel.
4. The kernel runs the commands. The engines read the weights from 20 HBM channels. The results stay in HBM.
5. The backend reads back only the results that the CPU reads.
6. The CPU calculates the attention core, the Q4_1 matrices and the sampler.

A token needs 9 of these cycles with the models of section 4. Files with Q4_1 matrices need more.

## 2. Kernel (`fpga/src`)

### 2.1 Command list

`gemvqc16` is one HLS kernel. It runs a **command list** from HBM. One launch runs a maximum of 128 commands in
sequence. The commands read and write FP32 vectors in one activation buffer. A command can use the result of
an earlier command without the host.

| Opcode | Command | Function |
| --- | --- | --- |
| 1 | `GEMV` | Q4_0, Q8_0, Q5_K or Q6_K weights × the vector in the activation buffer. Optional epilog (refer to 2.2) |
| 2 | `RMSNORM` | norm for each row. Optional weight, optional L2 variant, rows with a stride, optional *deferred* norm (refer to 2.2) |
| 3, 5 | `ADD`, `MUL` | element-wise operations |
| 4 | `SILU_MUL` | SwiGLU `silu(g) * u`, or the sigmoid gate `sigmoid(g) * u` of the attention output |
| 6 | `UNARY` | SiLU, sigmoid, softplus, copy. Rows with a stride |
| 7 | `GDN` | one Gated DeltaNet step (Qwen3.5). Optional: q/k L2 norm, gates, gated output norm, output projection |
| 8 | `CONV` | causal convolution for one token (kernel width 4), optional SiLU |
| 9 | `STATE_LOAD` | starts to read the state of the next `GDN` step into the chip while the next GEMVs run |
| 10 | `ROPE` | rotary position embedding (NEOX pairs) of the query and key heads. The host supplies the cos/sin table |
| 11 | `TRACE` | records the clock cycle of each command start and each pass start and end (`GGML_XRT_TRACE=1`) |

`fpga/src/gemvqc16.h` specifies the command format. A launch with zero commands writes a *feature word*. The
feature word shows the GEMV formats and the fusions of the bitstream. The backend reads it at start. The backend
uses a fusion only if the bitstream has it.

### 2.2 Pass

A *pass* is one dataflow region with the quantizer, the 20 engines, the result writer and the four DeltaNet units.
The hardware has one instance of it. One pass can do more than one command:

- **GEMV groups.** A maximum of four sequential GEMVs with the same input run as one pass. The quantizer quantizes
  the input one time. The engines read the matrices one after the other.
- **Epilogs.** A GEMV can have a SwiGLU pair (`g` and `u` of the FFN), the residual `ADD` or the `CONV` of the
  DeltaNet input. The result writer applies it. The intermediate vector does not go to the memory.
- **Deferred norm.** A deferred `RMSNORM` keeps its row in the chip. The next GEMVs on this row normalize the
  values when they quantize them. The arithmetic is the same as for the stored result.
- **DeltaNet step.** The `GDN` step uses a copy of the state in URAM. `STATE_LOAD` reads the next state before
  the step. During later GEMV passes, the kernel writes the old state to HBM.
- **Output projection in the DeltaNet pass.** The GEMV on the step output (`ssm_out`, with its residual add) runs
  in the pass of the step. This GEMV reads its weights in blocks of 256 columns. It starts when the step gives
  its first heads.

Each fused form gives the same values as the plain command sequence.

### 2.3 GEMV engines

- Row `r` of a matrix is in engine `r % 20`. All engines work on their rows at the same time. Each engine writes
  one result for each row to the activation buffer.
- An engine processes one weight word (64 bytes) for each clock: 4 blocks of 32 weights for Q4_0, 2 blocks for Q8_0.
- The engine calculates the dot product of each block with exact integer arithmetic. For Q4_0 and Q8_0, it
  multiplies the FP16 scale of the weight block and the FP16 scale of the activation block. This multiplication is
  exact on the significands. The engine adds the product to an 80-bit fixed-point accumulator. At the end of the
  row, it rounds to FP32 one time. The result does not depend on the sequence of the additions.
- An engine has 64 DSP multipliers for the products of a word. One multiplier calculates the sum of two products
  of 4-bit weights (Q4_0, Q5_K, Q6_K). For Q8_0, one multiplier calculates one product. All formats use the same
  two scale multipliers of a lane. The result has the same bits as a calculation with one multiplier for each
  product.
- The engine uses the weights without their offset (Q4_0: 8, Q6_K: 32, Q8_0: 128). It then subtracts the offset
  times the sum of the activations. The quantizer supplies these sums.
- The quantizer quantizes the activation vector as ggml does for the related weight type. It uses `Q8_0` for Q4_0
  and Q8_0 weights, and `Q8_K` for Q5_K and Q6_K weights. All engines get the same quantized vector.
- K-quants use super-blocks of 256 weights: one metadata word with the scales, then the quant words.

### 2.4 Weight layout (`gemvqw_layout.h`)

The host divides each GGUF row into groups. Each group has one 64-byte word with the FP16 block scales and then the
quant words. K-quants have one metadata word for each super-block. For Q6_K, three super-blocks share one metadata
word, and each super-block adds one word with the high bits.

For `ssm_out` in the DeltaNet pass, an engine reads blocks of 256 columns. A block of one row has only 8 scales. Because
of this, four rows of an engine share one scale word. Four Q8_0 rows then need 17 words in place of 20. The kernel shows
this layout with bit 3 of the second feature word. For a kernel without this bit, the backend makes the earlier layout.

Only the arrangement changes. The scale values and the quant values keep their original bits. The backend makes the
layout with `gemvqw_layout.h`. The kernel reads the same layout.

### 2.5 Memory map (`fpga/connectivity.cfg`)

| Port | HBM | Content |
| --- | --- | --- |
| `w0`..`w15` | even channels `2e` | weights of engine `e` (arena of 252 MiB) |
| `w16`..`w19` | channels 1, 3, 5, 7 | weights of engines 16–19 (arena of 252 MiB) |
| `act` | channel 17 | activation buffer: inputs, results, resident FP32 weights, convolution states (64 MiB) |
| `act_rd` | channel 17 | second read port on the same buffer, for the convolution epilog while the pass writes `act` |
| `cmds` | channel 17 | command list (4 KiB) |
| `st0`..`st3` | channels 19, 21, 23, 25 | DeltaNet states, 512-byte rows in sequence on the four ports |

With 16 engines (`GEMVQC16_ENGINES` 16), each engine port uses a channel pair `[2e:2e+1]` with an arena of
384 MiB. The backend reads the number of ports and the bank size from the bitstream.

## 3. ggml backend (`llama.cpp/overlay/ggml/src/ggml-xrt`)

- **Supported operations.** The backend accepts these nodes:
  - `MUL_MAT` with one token and a supported weight format
  - `RMS_NORM` and `L2_NORM` (with the next weight `MUL` or `SCALE`), vector `ADD` and `MUL`
  - SwiGLU (`GLU`), SiLU, sigmoid and softplus (`UNARY`)
  - the causal convolution (`CONCAT` + `SSM_CONV`), `GATED_DELTA_NET`, `ROPE`, `CONT`
  - the `GET_ROWS`, `CPY`, `SCALE` and `FILL` nodes that move the recurrent state.

  The ggml scheduler gives all other nodes to the CPU backend.
- **Command lists.** The backend makes one list from each sequence of accepted nodes. It copies inputs from host
  memory to the input region of the activation buffer. The results stay on the card. The backend copies a result
  to the host only if a later CPU split or a graph output reads it. A result that only the next list reads stays in
  the activation buffer. The two lists then use different halves of the result region.
- **Fusions.** The backend maps node patterns to the fused commands of section 2.2. `GGML_XRT_FEATURE_MASK` hides
  fusion bits of the kernel for diagnosis.
- **Plan cache.** The backend stores the analysis of a split (fusions, skipped nodes, use counts) under a
  fingerprint of the split structure. For the next token, it uses the stored analysis again. It makes only the
  commands again.
- **Recorded launches.** llama.cpp uses the same graph again for the next token. The backend records the launches of
  each split with the first token. For the next tokens, it copies only the inputs and starts the kernel. The command
  lists stay on the card (one slot of 4 KiB for each list). This needs the direct kernel start.
- **Weights.** The backend repacks and uploads a tensor when the graph uses it for the first time. There is no disk
  cache. Q4_0 weights stay in the CPU repack buffer of llama.cpp (AVX2 layout) for the prompt kernels of the CPU.
  The backend restores the GGUF rows from this buffer before the upload. The conversion has no loss.
- **Output head.** The output head has 248,320 rows. It goes to the card only if it fits into the arenas next to
  the layers. The backend calculates this one time from the sizes of all offloaded matrices and shows the result.
- **Two-stage output head** (`GGML_XRT_HEAD_RESCORE=256`, default off). The backend converts a Q8_0 output head to Q4_0
  for the card. This halves its weight stream. Then the host calculates the 256 largest logits again with the Q8_0 weights
  of the model. This is an approximation: the other logits keep their Q4_0 values. In 13,412 tested positions (4B and
  9B; articles, German notes, source code, chat and reasoning text), the first token and the 40 best tokens were always
  the same as with the full Q8_0 head. The mean loss increased by a maximum of 0.0019. There is no proof for other texts.
- **Recurrent state.** A special buffer type (patch `0004`) keeps the DeltaNet states and the convolution states
  on the card only. The CPU cannot access them: the address range has no access rights.
- **Graph order.** Patch `0006` puts all input projections of a layer next to each other. They then go into one list.
- **Kernel start.** If the scheduler of the driver is off (`ert_disable`), the backend writes the control registers
  of the kernel directly. This takes 6 µs. The start through XRT takes 0.2 ms.
- **Verification.** `GGML_XRT_VERIFY_CALLS` calculates the checked operations again with the reference
  implementation in `gemvq_ref.h`. It compares the results with the results of the card.

## 4. Time for each token

We measured the card values with `GGML_XRT_TIMING`. They are the difference between a run with 72 tokens and a
run with 8 tokens. Because of this, the upload of the weights is not part of the values. We used the reference
bitstream (20 engines, kernel 100 MHz, HBM 425 MHz) and the direct start. The PCIe link ran at 8 GT/s x8
(2026-12-22). The token times come from `llama-bench`.

| Model | Token time | Token time, two-stage head | Card busy ¹ | Weights for each token ¹ | Launches for each token | Card throughput ¹ |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B Q4_0 without K-quants | 26.3 ms | 24.2 ms | 22.5 ms | 2.49 GB | 9 | 111 GB/s |
| Qwen3.5-9B Q4_0 without K-quants | 44.8 ms | 41.3 ms | 39.5 ms | 4.67 GB | 9 | 118 GB/s |
| Qwen3.5-4B Q8_0 | 39.3 ms | 37.3 ms | 35.4 ms | 4.15 GB | 9 | 117 GB/s |

¹ With the two-stage output head.

The other time (1.8–1.9 ms with the two-stage head) is host work: the attention core of the 8 attention layers, copies and
the sampler. The second stage of the output head is 0.4–0.5 ms of it.

The 20 engines read a maximum of 20 × 64 B × 100 MHz = 128 GB/s. The cycle trace (`GGML_XRT_TRACE=1`) shows the
GEMV passes, with the output head, at 96–98 % of this value. The other card time has these causes:

- the DeltaNet steps: for 4B, 3.0 ms for each token. The `ssm_out` stream hides 2.1 ms of this time.
- the norms
- the start and the end of each pass.

## 5. Limits of the design

- **Area.** The routed kernel uses 51 % of the LUTs and 81 % of the DSPs in the dynamic region. A variant with 32
  engines and the K-quant path did not route. The LUTs limit the routing more than the DSPs.
- **HBM power.** The card supplies a maximum of 10 W to the HBM. The token generation uses up to 8.8 W (measured). In a
  test, 16 ports with 128 bytes for each clock stopped the card. From the measured values, we estimate a limit of
  165 GB/s. Because of this, the nominal 316 GB/s are not available.
- **Bandwidth of one port.** An engine port moves 6.4 GB/s. One port moves 11.0 GB/s at an HBM clock of 348 MHz and
  12.8 GB/s at 409 MHz (measured).
- **Compute.** For Q4_0, the engines are near their compute limit. The peak is 20 × 128 products × 100 MHz
  = 256 GMAC/s. The 4B model needs 4.4 GMAC for each token.

These changes can increase the speed:

- fewer weight bytes for each token
- less work next to the weight stream
- more bandwidth for each engine port, up to the limit of the HBM power
- one weight read for more than one token.

[ROADMAP.md](ROADMAP.md) gives the possible changes, their cost and their sequence.
