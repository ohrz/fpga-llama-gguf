# How to change the model on the Alveo U50

Feasibility study, 2026-12-16. This document describes a proposal, not a feature of the current backend.

## 1. What must change when you select a different model?

**A different model does not always need a different FPGA configuration.**
The weights are numbers in memory. The FPGA configuration specifies the circuits that do the calculations.
Two models can use the same circuits with different weights.

For example, model A writes code. Model B translates text. Both models have the same structure and use the same number formats.
The host puts both sets of weights in the high bandwidth memory (HBM) on the card.
We call a model *resident* if its weights stay in this memory between requests.

```text
                         One FPGA configuration
                         +--------------------+
Host selects A or B ---> | Calculation units  |
                         +---------+----------+
                                   | Read from the selected addresses
                         +---------+----------+
                         | HBM on the U50     |
                         | Slot A: weights A  |
                         | Slot B: weights B  |
                         +--------------------+
```

To select B, the host gives the kernel the addresses and commands for B.
The host does not send the weights again. The FPGA does not need a new circuit.
Both models occupy memory, but only one model runs at a time in this example.

Now suppose that model C needs a number format that the circuit cannot read.
The host can use the CPU for these calculations. Alternatively, the host can load a different circuit into the FPGA.
**We do not know if the U50 can keep the weights accessible during this configuration change.**

## 2. What must stay in memory?

The weights specify the model. The session state records the effect of the tokens that the model already processed.
The commands tell the kernel which calculations to do next.

| Data | Example | When the host selects model B |
| --- | --- | --- |
| Weights | Matrix values and scales | Select the addresses for B. Keep the weights for A. |
| Session state | Attention keys and values, DeltaNet state, convolution history | Select the state for B or start a new session. |
| Work area | Intermediate results | Use the area again after the last operation for A ends. |
| Host data | Token history, position, sampler state | Select the correct session and tokenizer. |

To continue a conversation with A, the host must restore the state for A.
The weights alone cannot restore the conversation. Do not use the state for A with B.
Even a change from Q4 to Q8 can change the state values.

For Qwen3.5-4B, one session needs 48 MiB for DeltaNet and 2.25 MiB for convolution history.
The attention cache needs another 128 MiB at 4,096 tokens or 1,024 MiB at 32,768 tokens.
These figures assume 16-bit keys and values. The current system keeps this cache on the CPU.

## 3. How many models fit?

The U50 has 32 HBM channels of 256 MiB each. The total capacity is 8,192 MiB.
The current kernel has 20 calculation units (engines). Each engine reads weights from one channel.
The backend reserves 252 MiB per engine for weights (5,040 MiB total).
We tested this allocation on the card on 2026-12-20. The other card tests in this document used 250 MiB per engine.

The kernel uses channel 17 for commands and activations. It uses channels 19, 21, 23 and 25 for state.
Seven channels have no connection to the current kernel. Free space in these channels cannot extend a full weight buffer.

The table gives the measured weight allocation for the 20-engine design. It includes the output matrix.
The file size on the host is not the allocation on the card.

| Qwen3.5 model | MiB per engine | Approximate total in MiB |
| --- | ---: | ---: |
| 4B Q4_0 | 122.9 | 2,458 |
| 4B Q8_0 | 217.3 | 4,346 |
| 9B Q4_0 | 225.1 | 4,502 |

**Example:** Two models with the same allocation as 4B Q4_0 need 245.8 MiB per engine.
Each buffer has about 6.2 MiB left. The calculated capacity is sufficient for the weights.
We have not tested two models together. The test must also check alignment, 32-bit tensors and session state.

The 4B Q4_0 and 4B Q8_0 models need 340.2 MiB per engine.
Their combined weight allocation is less than 8 GiB. But each engine can access only 252 MiB for weights.
This pair needs a different memory layout.

## 4. Why can a configuration change cause a problem?

An `.xclbin` file contains configuration data (the bitstream) and information for the Xilinx Runtime (XRT).
The current Alveo platform lets XRT replace the user logic without a restart of the host.
This is already a partial configuration change. It does not mean that only the calculation units change.

The implementation report puts HBM logic below `level0_i/ulp/hmss_0/inst/hbm_inst`.
Here, `ulp` identifies the user logic partition.
This location does not prove that the memory loses data. But we cannot assume that the controller stays active.

Three conditions must hold at the same time:

1. **Memory:** The HBM must keep the data through the change. Check refresh, clocks, reset and initialization.
2. **Driver:** XRT must keep the memory allocation or give the application a supported way to access it again.
3. **Kernel:** The new circuit must read the correct bytes. It must know the bank, address, row order and number format.

For example, a kernel with 24 engines can distribute matrix rows differently from a kernel with 20 engines.
The new kernel can then read incorrect rows even if every bit in HBM stays correct.

### What the XRT source shows

XRT has a function for memory retention. The driver checks the memory topology of the two files.
The topology describes the memory banks and their address ranges. Equal topologies alone do not guarantee retention.

Without retention, the driver can reject a change if the application still has buffer objects.
A buffer object is the XRT record for a memory allocation.
To release the buffer and request a new one does not guarantee access to the old data.

The XRT manual describes retention for DDR memory. The driver checks for `IORES_DDR4_RESET_GATE`.
We found no confirmation that this mechanism protects HBM on `xilinx_u50_gen3x16_xdma_5_202210_1`.
This is an open question, not proof that retention is impossible.

## 5. Which part of the FPGA can change?

| Option | What changes | Main advantage | Main limit |
| --- | --- | --- | --- |
| A. One general kernel | Addresses and commands | No configuration delay | The circuit must support all necessary formats. |
| B. A different `.xclbin` | The user logic partition | Each design can use most of the available area. | We must verify HBM retention and buffer access. |
| C. A smaller partition | Only the calculation units | The memory interface can stay active. | We must confirm platform support and timing. |

AMD calls the replacement of one part of a circuit **Dynamic Function eXchange (DFX)**.
Option C uses *nested DFX*. It puts a second partition inside the user logic partition.

```text
Alveo platform
  User logic that stays active during a change
    HBM controller, clocks, memory ports and command interface
                         |
                  Isolation interface
                         |
    Replaceable partition: Q4 circuit OR Q8 circuit
```

Before a change, the controller must stop new commands. All memory transfers must finish.
The controller must then isolate the partition. After the change, it must reset only the new circuit.
It must check the interface version before it permits memory access.

Vivado support for DFX does not prove that Vitis and XRT can load this inner partition on our U50.
The interface also needs space for many signals. The 20 weight ports alone carry 10,240 data bits per cycle.
The reference design already uses more than 99% of the logic block locations in each half of the FPGA.

## 6. What can a special circuit improve?

The general kernel supports Q4_0, Q8_0, Q5_K and Q6_K.
The name of a model file does not specify the format of every matrix.
For example, our 4B Q4_0 file uses Q5_K for `ssm_out` and Q6_K for the output matrix.
A circuit for Q4_0 alone cannot calculate these matrices.

In one synthesis test, we removed the circuits for the K formats.
The high-level synthesis tool estimated a reduction of 720 DSP blocks and 126,356 lookup tables.
These estimates compare the two designs before the C5 change. They do not show a speed increase on the card.

The reference design reads 90 to 101 GB/s of weights during token generation.
Its 20 ports have a combined limit of about 121 GB/s at 94.8 MHz.
Fewer circuits help only if the new design removes a limit on performance.
For example, more engines can help if they can read more data at the same time.

## 7. When does a configuration change save time?

There are two different comparisons. The first concerns the transfer of weights. The second concerns the speed of token generation.

### 7.1 Configuration time compared with transfer time

The partial bitstream of the reference build contains 52,220,348 bytes.
At an **assumed** configuration rate of 200 MB/s, the data transfer alone takes 261 ms.
At 100 MB/s, it takes 522 ms. Neither value is a measurement on the U50.

The driver has two waits of 200 ms in `icap_config_engine_reset()`.
The function skips these waits if the configuration engine is absent.
We do not know if this path applies to our card. Do not add 400 ms to all estimates.

For comparison, assume a transfer rate of 3 GB/s from the host to the card.
The transfer of 2,458 MiB of weights then takes about 859 ms.
This calculation excludes file access and preparation of the weights.
Here, MB and GB use powers of 1,000. MiB and GiB use powers of 1,024.

### 7.2 Special circuit compared with a general circuit

If both models are resident, option A also avoids the transfer of weights.
The special circuit must save more time during calculation than the configuration change takes.

**Example:** The general circuit produced 30.66 tokens/s for 4B Q4_0.
Assume that a special circuit produces 40 tokens/s. Assume that the change adds 0.5 s.

| Output | General circuit | Special circuit with one change | Faster option |
| --- | ---: | ---: | --- |
| 32 tokens | 1.04 s | 1.30 s | General |
| 512 tokens | 16.70 s | 13.30 s | Special |

The special circuit saves about 7.62 ms per token.
It needs at least 66 tokens to recover the extra 0.5 s.
If the system must change back, include the second delay. The example excludes prompt processing.

## 8. Which applications can use this design?

| Application | Assessment |
| --- | --- |
| Several models with the same structure | Select a different slot. No new circuit is necessary. |
| Long requests for different number formats | A special circuit can save time. Use the comparison in section 7.2. |
| Pause one conversation and continue another | Keep a separate state for each session. |
| A small model proposes tokens and a larger model checks them | Frequent changes can cancel the time gain. Prefer one circuit for both models. |
| A different expert for each token or layer | Select weights by address. Do not plan a configuration change for each expert. |
| One circuit for the prompt and another for token generation | Both circuits must use compatible weights and state. The current CPU processes the prompt. |

### Can a different model process the prompt?

For the first test, use the same model for both phases. Change the circuit, not the weights.
The prompt circuit must produce the attention cache, convolution history and DeltaNet state that the generation circuit expects.
The two circuits must agree on token positions, data formats and addresses.

If model A writes a summary for model B, the systems can exchange text.
But B must still process that text with its own weights. A summary can also omit information.
Compare the total time and answer quality with a run where B processes the original prompt.

## 9. First result: two matrices in one emulator

On 2026-12-16, we ran the current backend with the C++ model of the 20-engine kernel.
We read `blk.0.ffn_gate.weight` from each Qwen3.5-4B file. Each matrix has 9,216 rows and 2,560 columns.
We kept both tensors in memory and used the same input vector for all three operations.

| Operation | Weight format | New weight transfer in the emulator | CPU comparison |
| --- | --- | --- | --- |
| A | Q4_0 | Yes, at word 0 | PASS |
| B | Q8_0 | Yes, at word 10,603 | PASS |
| A again | Q4_0 | No | PASS |

The two results for A were equal. B gave a different result.
The largest absolute difference from the CPU reference was 2.98 × 10⁻⁷.
The existing backend can reuse a matrix while its tensor and backend stay alive.
This test does not show that two complete models fit or that two sessions can resume.
It does not measure PCIe transfers, HBM retention or time on the card.

The test programs of this section are not part of the release.

### One matrix for prefill and token generation

The phase test uses the Q8_0 matrix from the previous test.
The prefill circuit uses each block of weights for eight vectors. The decode circuit uses it for one vector.
Both C++ models passed 73,728 comparisons each. The largest absolute error was less than 4.9 × 10⁻⁷.
This test does not transfer a session state between circuits.

On the U50, eight decode calls took 60.746 ms. One prefill call took 7.546 ms for the same eight vectors.
These medians include the start and wait times. They exclude data transfers and configuration.
Ten changes between the two test images took 5.088 s each at the median.
The median for both changes in one run was 10.261 s.
The host uploaded the weights again after each change.

At 58.3 tokens/s, the CPU needs 8.78 s for 512 prompt tokens.
For this example, two configuration changes alone take longer than the CPU needs for the prompt.
This comparison assumes that the changes cannot overlap other work.
It does not predict the configuration time of a different image.

### Two resident matrices on the card

The resident test kept two 45 MiB matrices in HBM with one eight-CU image.
The host selected the matrix by address. It did not upload the weights again during the test.
All 330 calls passed. In the second run, one active vector took 1.518 ms and eight took 1.516 ms at the median.
These times include input and output transfers. They are not times for a complete model.

This circuit still processes eight vectors when only one is useful.
The next experiment uses two weight ports per CU to process two rows at a time for one vector.
Compare this mode with the existing circuit before any work on nested DFX.

### Three matrix operations without an intermediate host transfer

The existing `gemvqc16` kernel can execute a list of commands for one token.
We tested the feedforward network of layer 0 with the three Qwen3.5-4B Q8_0 matrices.
The input was a test vector, not the output of the preceding layer.

```text
Host input (2,560 floats)
  -> Gate and Up matrix products
  -> SwiGLU (9,216 floats on the card)
  -> Down matrix product
  -> Host output (2,560 floats)
```

In the split test, the host reads the SwiGLU result and sends it back for the Down product.
In the chain test, the host starts one list with three matrix commands.
The intermediate vector stays on the card. The host copy of this vector keeps its initial NaN values.
Only the final vector returns to the host.

| Test | Starts | Activation data in both directions | Median | P95 |
| --- | ---: | ---: | ---: | ---: |
| Split | 2 | 92 KiB | 1.013 ms | 1.160 ms |
| Chain | 1 | 20 KiB | 0.882 ms | 1.060 ms |

On 2026-12-16, we used the reference bitstream with XRT 2.26.0 and the normal XRT start.
Five runs each included 100 pairs after warm-up. The order alternated.
The CPU checked the two split stages during warm-up. All 500 pairs gave identical output bits.
The chain was faster in 424 pairs. Its median time was 12.9% lower.
The median of the paired differences was 134 µs.

The times include graph execution, transfers and kernel starts. They exclude model loading and reference checks.
The byte counts exclude commands and weights. The test removes one start and two transfers together.
It does not isolate their individual costs. The result does not predict the gain for batched prefill.

## 10. What evidence do we need before a design decision?

**Recommendation:** First compare two slots with one kernel. Use this result as the reference for all configuration tests.
Select a new circuit only when the model needs different operations or when tests show a time gain.

We completed the change time test and the two-slot matrix test. Complete models and session state remain open.

1. **Platform check.** Identify the installed platform, driver and firmware. Check the partition boundaries and the supported method for HBM retention.
2. **Two slots.** Load two different models once. Select A, then B, then A. Compare each result with a separate run.
   Check that the host sends no weights again. Check that the state for A does not change while B runs.
3. **Change time.** Measure at least ten changes between different bitstreams. Record the median and the range.
   Measure from the last command of A to the first correct result of B. Record the time for `load_xclbin()` separately.
4. **Retention.** Use two different test circuits with identical memory topologies. Write a different pattern to each test bank.
   Check all data after each change in both directions. Exclude a copy from host memory. Reject any bit error or loss of buffer access.
5. **Special circuit.** Compare the same model, prompt and output length. Include all changes and CPU operations in the total time.

If option B fails the retention test, keep option A as the reference.
Consider an experiment with option C only if the platform supports the inner partition.
Use a small test circuit before a complete model. No implementation decision is necessary at this stage.

## 11. Sources and limits

- [Reference design](DESIGN.md) and [HBM connections](../fpga/connectivity.cfg).
- Weight allocations: our card runs of November 2026. Area estimates: our HLS reports of December 2026.
- [XRT backend](../llama.cpp/overlay/ggml/src/ggml-xrt/ggml-xrt.cpp): `load_xclbin`, `qc_weight_bos` and `qc_arena_bytes`.
- [XRT driver, release 202620.2.26.149](https://github.com/Xilinx/XRT/tree/202620.2.26.149/src/runtime_src/core/pcie/driver/linux/xocl):
  `userpf/xocl_ioctl.c`, `userpf/xocl_drm.c` and `subdev/icap.c`.
- Local reference build: partial bitstream section and `impl_1_hw_bb_locked_timing_summary_routed.rpt`.

This study uses the [ASD-STE100 project](https://github.com/JAICHANGPARK/ASD-STE100) as a guide for Simplified Technical English.
It does not include a full check against the official dictionary.
