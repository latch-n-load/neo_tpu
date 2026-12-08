# NEORV32–TinyTPU: Tightly Coupled RISC-V Neural Network Accelerator & SEU Reliability Framework

[![Platform](https://img.shields.io/badge/FPGA-Zynq--7020%20(PYNQ--Z2)-blue)](#hardware-implementation--baseline-performance)
[![ISA](https://img.shields.io/badge/ISA-RISC--V%20RV32I-0F172A)](#system-architecture)
[![HDL](https://img.shields.io/badge/HDL-VHDL%20%7C%20Verilog%20%7C%20SystemVerilog-B45309)](#system-architecture)
[![Toolchain](https://img.shields.io/badge/Tools-Vivado%20%7C%20PyTorch%20%7C%20Python-0D9488)](#getting-started)

**NEORV32–TinyTPU (`neo_cfs_tpu`)** is a bare-metal heterogeneous System-on-Chip (SoC) and automated hardware fault-injection testbench targeting low-power, radiation-sensitive edge AI applications on SRAM-based FPGAs.

This project tightly couples an open-source **2×2 systolic-array Tensor Processing Unit (TinyTPU)** directly inside an open-source **NEORV32 RISC-V processor** via its internal Custom Functions Subsystem (CFS), pairs it with an interrupt-driven **ping-pong DMA pipeline** to eliminate operand starvation, and evaluates Single Event Upset (SEU) resilience directly on physical hardware through **automated JTAG bitstream fault injection**.

### Key Highlights

* **Zero External Bus Overhead:** Integrates TinyTPU directly on NEORV32's internal I/O switch via a mixed-language VHDL/Verilog wrapper, removing external AXI arbiters and address decoders.
* **Compute-Bound Pipeline (98.5% TPU Utilization):** Double-buffered, interrupt-driven DMA firmware overlaps background image fetches, CPU binarization, and systolic array inference—achieving **258 inferences/s** and **99.00% accuracy** on 100 MNIST test images.
* **Compact & Low-Power FPGA Implementation:** Closes timing cleanly at **80 MHz** (`0 / 25,910` failing paths) on a Zynq-7020 PL fabric at **0.340 W** total on-chip power, leaving **61.4% LUTs**, **92.4% FFs**, and **95.9% DSPs** free.
* **2.0× to 7.6× Higher SEU Resilience:** Across four on-board fault-injection campaigns (up to 10,000 trials each), tight CFS integration reduces failure rates by **2.0× (`.bit`)**, **2.9× (`.ebd`)**, **6.0× (global `.ll`)**, and **7.6× (targeted TPU `.ll`)** compared to a loosely coupled AXI-connected reference design.

---

## Table of Contents

1. [Motivation](#motivation)
2. [System Architecture](#system-architecture)
3. [Bare-Metal Firmware & Ping-Pong DMA Pipeline](#bare-metal-firmware--ping-pong-dma-pipeline)
4. [Quantization-Aware Training (QAT) & Tiling](#quantization-aware-training-qat--tiling)
5. [Hardware Implementation & Baseline Performance](#hardware-implementation--baseline-performance)
6. [Automated Bitstream Fault-Injection Framework](#automated-bitstream-fault-injection-framework)
7. [Comparative Reliability Results (CFS vs. AXI)](#comparative-reliability-results-cfs-vs-axi)
8. [Repository Structure](#repository-structure)
9. [Getting Started](#getting-started)
10. [Future Roadmap](#future-roadmap)
11. [Acknowledgments](#acknowledgments)

---

## Motivation

Deploying neural network inference on edge and spaceborne platforms (such as onboard satellite cloud filtering or autonomous navigation) requires balancing three competing constraints:

1. **Operand Starvation (Memory Wall):** Sequential host fetches starve high-throughput matrix engines and trap execution in the memory-bound region of the Roofline model.
2. **Interconnect Overhead:** Connecting accelerators over external system buses (e.g., AXI) improves IP portability but introduces arbiters, decoders, and protocol state machines.
3. **SRAM FPGA Radiation Vulnerability:** In SRAM-based FPGAs, ionizing particles induce Single Event Upsets (SEUs) in volatile Configuration RAM (CRAM), persistently altering circuit logic or routing until reconfiguration. Extra bus glue logic directly expands the vulnerable CRAM cross-section.

This project addresses all three challenges end-to-end—from PyTorch quantization and RTL co-design to physical FPGA fault-injection characterization.

---

## System Architecture

The entire SoC is synthesized bare-metal exclusively within the **Artix-7 Programmable Logic (PL)** of an **AMD Xilinx PYNQ-Z2 (Zynq-7020)** board, bypassing the hard ARM Processing System (PS).

![NEORV32-TinyTPU System Architecture](docs/neorv32_tinytpu_cfs_architecture.svg)

### Key Hardware Subsystems
- **NEORV32 Host SoC (VHDL):** Base 32-bit RV32I core booting from a statically pre-initialized 16 KB IMEM ROM, paired with 8 KB DMEM, a 4-entry descriptor DMA controller (FIRQ10), 64-bit CLINT timer, UART0 (921,600 baud), GPIO0 completion LED, and XBUS/AXI4 external BRAM access.

- **Mixed-Language CFS Wrapper (VHDL ↔ Verilog):** Bridges NEORV32's internal 32-bit I/O bus to the Verilog classifier with zero external protocol overhead.

    - **Memory-Mapped Registers (`0xFFEB0000`):**

    | Offset | Register | Access | Description |
    | :--- | :--- | :--- | :--- |
    | `0x00` | `CTRL` | WO | Trigger inference (`start`), clear frame buffer, acknowledge IRQ |
    | `0x04` | `STATUS` | RO | `classifier_busy`, `classifier_done`, `frame_loaded`, `write_while_busy` |
    | `0x08` | `RESULT` | RO | Latched 4-bit predicted digit (`0–9`) |
    | `0x0C` | `VERSION` | RO | Static hardware signature `0x4D4E4953` (`"MNIS"`) |
    | `0x100` | `FRAME_BUF` | WO | 25 contiguous 32-bit words packing 784 binary pixels |

    - **Hardware Safety & Casting:** Enforces full 784-pixel load tracking before execution, blocks pixel writes while busy (`write_while_busy` + interrupt), dynamically casts binary pixels to signed 16-bit Q8.8 (`1 → 0x0100`, `0 → 0x0000`), and raises **FIRQ1** on completion.

- **MNIST Classifier Core & TinyTPU (Verilog):**

    - Executes a `784 → 64 → 10` MLP across a physical **2×2 weight-stationary systolic array** using dual-port tiled weight ROMs (W1: 50,176 words, W2: 640 words) and bias registers.
    - Decomposes Layer 1 into **32 tiles × 392 chunks** and Layer 2 into **5 tiles × 32 chunks**.
    - Runs TinyTPU's internal VPU in pass-through mode while external controller logic performs 16-bit saturating accumulation, bias addition, ReLU clamping (Layer 1), and 10-class Argmax classification.

---

## Bare-Metal Firmware & Ping-Pong DMA Pipeline
To keep the systolic array fed continuously, the C firmware implements an **interrupt-driven, double-buffered (ping-pong)** pipeline across two internal DMEM buffers:

| Stage          | Step 1          | Step 2             | Step 3             | Step 4 |
|----------------|-----------------|--------------------|--------------------|--------|
| DMA Engine     | Prefetch Img 0  | Prefetch Img 1     | Prefetch Img 2     | Prefetch Img 3 |
| NEORV32 CPU    | Idle            | Unpack/Bin. Img 0  | Unpack/Bin. Img 1  | Unpack/Bin. Img 2 |
| TinyTPU (CFS)  | Idle            | Idle               | Infer Img 0        | Infer Img 1 |


- **Autonomous Prefetch:** Programs the DMA controller to fetch 196 packed 32-bit words (784 grayscale pixels) of image `i+1` from external BRAM (`0xC0000000`) into the alternate DMEM buffer.
- **Concurrent Preprocessing:** While DMA and TinyTPU operate concurrently, the CPU unpacks image `i`, binarizes pixels against threshold `127`, and packs them into 25 words for CFS loading.
- **Telemetry Modes:** Different telemetry modes available in the firmware allow for setting the verbosity of UART output. `LOG_LEVEL_FAULT` Outputs a compact **128-bit** hexadecimal Fault Vector (32 hex chars) for high-speed automated fault-injection campaigns.

---

## Quantization-Aware Training (QAT) & Tiling

TinyTPU computes strictly in **signed 16-bit Q8.8 fixed-point** arithmetic (`[-128.0, 127.996]`). To preserve accuracy without hardware floating-point overhead:

* **Model:** `784 → 64 → 10` fully connected MLP (`QuantizedMnistMLP`) trained in PyTorch on 60,000 binarized MNIST images with dynamic spatial/noise augmentations (rotation, scaling, translation, shear, pixel dropout, morphological dilation/erosion).
* **QAT with STE:** Clamps and rounds weights, biases, and intermediate activations to Q8.8 in the forward pass while applying a Straight-Through Estimator (STE) for smooth FP32 gradient flow in backpropagation.
* **Static 2×2 Tiling:** Transposes and statically partitions `W1` and `W2` into contiguous 2×2 tiles matching the physical systolic grid, exporting `w1_tiled_q8_8.memh`, `w2_tiled_q8_8.memh`, `b1_q8_8.memh`, and `b2_q8_8.memh` directly for ROM initialization.
* **Dataset Packing:** Packs 100 MNIST test images (4 × 8-bit pixels per 32-bit word) and 100 ground-truth labels into a Vivado `.coe` file for the external Block Memory Generator.

---

## Hardware Implementation & Baseline Performance

### Post-Route FPGA Utilization, Timing & Power (`xc7z020clg400-1` @ 80 MHz)

| Resource / Metric | Used | Available | Utilization |
| :--- | :---: | :---: | :---: |
| **Block RAM Tiles** | 110.5 | 140 | **78.93%** |
| **Occupied Slices** | 7,630 | 13,300 | **57.37%** | 
| **Slice LUTs** | 20,556 | 53,200 | **38.64%** |
| **Slice Registers (FF)** | 8,138 | 106,400 | **7.65%** |
| **DSP48E1 Slices** | 9 | 220 | **4.09%** | 

### Baseline Inference Profiling (100 MNIST Test Images)

| Metric | Measured Value | Share / Notes |
| :--- | :---: | :--- |
| **Classification Accuracy** | **99.00% (99 / 100)** | 1 miss: Image #33 (Pred. `6` / True `4`) |
| **Label DMA Time** | `0.01 ms` (`10 µs`) | `< 0.01%` of total runtime |
| **Image DMA Time** | `5.75 ms` (`5,749 µs`) | `1.48%` of total runtime |
| **CPU Unpack Time** | `103.03 ms` (`103,030 µs`) | **99.97% hidden** behind TPU execution |
| **TPU Operation Time** | **`381.63 ms`** (`381,630 µs`) | **98.5% of total pipeline latency** |
| **Total Pipeline Latency** | **`387.42 ms`** (`387,419 µs`) | vs. `490.42 ms` sequential sum (`103.00 ms` saved) |
| **Avg. TPU Latency / Image** | **`3.82 ms`** (`3,816 µs`) | Deterministic execution |
| **Avg. Pipeline Throughput** | **`258 inferences/s`** | Strictly compute-bound by 2×2 systolic array |

---

## Automated Bitstream Fault-Injection Framework

To evaluate physical SEU susceptibility without expensive beam time or slow RTL simulation, a Python + Vivado XSCT framework emulates CRAM bit-flips directly on the PYNQ-Z2 board over USB-JTAG:

![alt text](docs/fault_flow.png)

### Engineering Details

* **Exact FDRI Payload Isolation:** Validates the Zynq-7020 sync word (`0xAA995566`) and decodes the Type 2 FDRI write header (`0x500F6C78` at offset `0x15C`) to target only the `4,043,232`-byte CRAM payload (`32,345,856` bits across `10,008` frames) without corrupting configuration command packets.
* **Automatic CRC Patching:** Replaces post-payload CRC write commands (`0x30000001`) and checksum words with NOPs (`0x20000000`) so the FPGA accepts single-bit modified configurations.
* **Three Targeting Phases:**
  1. **Phase 1 — Logic Location (`.ll`):** Targets user flip-flops, latches, and BRAM cells, sampled both globally and filtered exclusively to TinyTPU hierarchy nodes.
  2. **Phase 2 — Essential Bits (`.ebd`):** Targets active logic and routing CRAM bits from Vivado's binary mask.
  3. **Phase 3 — Random `.bit` Payload:** Unconstrained Monte Carlo bit-flips across the full FDRI payload.
* **Storage & Runtime Optimization:** Generates corrupted bitstreams in **rolling batches of 100** (avoiding ~24 GB disk usage per 10,000-trial campaign) and maintains a **persistent Vivado XSCT process** to eliminate per-trial tool startup latency.
* **128-Bit Fault Vector Encoding (`neo_cfs_tpu`):**
  * `Bit 127`: `CLINT_Fault` | `Bit 126`: `DMA_Lbl_Fault` | `Bit 125`: `DMA_Img_Fault` | `Bits [99:0]`: Per-image mismatch flags.
  * Every run is classified against the Golden Fault Vector as **Pass**, **One or more faults** (data/flag corruption, including all-zero false-perfect anomalies), **Hardware Exception** (CPU trap), **Invalid UART Payload**, or **No result obtained** (hang/timeout).

---

## Comparative Reliability Results (CFS vs. AXI)

`neo_cfs_tpu` was benchmarked against a reference loosely coupled implementation (`neo_extbus_tpu`) where TinyTPU connects externally over an AXI–Wishbone bus bridge.

| Fault Campaign | Trials (CFS / AXI) | Tightly Coupled (CFS) Fail | Loosely Coupled (AXI) Fail | Failure Reduction |
| :--- | :---: | :---: | :---: | :---: |
| **Random `.bit` (FDRI)** | 10,000 / 10,000 | **1.2%** (119) | 2.3% (233) | **2.0×** |
| **Essential Bits (`.ebd`)** | 10,000 / 10,000 | **4.8%** (480) | 14.0% (1,398) | **2.9×** |
| **Global State (`.ll`)** | 10,000 / 10,000 | **0.9%** (85) | 5.1% (509) | **6.0×** |
| **Targeted TinyTPU (`.ll`)** | 5,706 / 6,690 | **3.6%** (203) | 27.2% (1,819) | **7.6×** |

### Key Takeaways

* **Statistically Significant Area Reduction:** In unconstrained `.bit` injection, non-overlapping 99% binomial confidence intervals (`[0.91%, 1.47%]` for CFS vs. `[1.94%, 2.72%]` for AXI) confirm a genuinely smaller vulnerable CRAM footprint.
* **Routing & Glue Logic Exposure:** Removing AXI arbiters, address decoders, and bridge logic cuts essential-bit timeouts nearly in half (`106` vs. `214`) and sharply reduces data corruption.
* **Error Signaling Trade-Off:** Under targeted TinyTPU `.ll` injection, AXI's bus error-response channels converted **81** interface faults into explicit CPU hardware exceptions, whereas CFS recorded **0** exceptions (failing strictly via data corruption or timeouts) and **0** invalid UART payloads. Tight CFS coupling trades host portability and bus-level exception signaling for substantially lower overall fault susceptibility.

---

## Getting Started

### Prerequisites

* **Hardware:** AMD Xilinx PYNQ-Z2 board (`xc7z020clg400-1`), Micro-USB cable (JTAG), 3.3 V TTL-to-USB UART adapter wired to PmodA (`Y18` TX, `Y19` RX).
* **Software:** AMD Vivado Design Suite (tested with 2023.1, including `xsct`), `riscv32-unknown-elf-gcc` toolchain, Python 3.9+ (`torch`, `torchvision`, `pyserial`, `numpy`, `matplotlib`).

### 1. Train Quantized Model & Export Memory Files

```bash
# Train QAT 784->64->10 MLP and generate statically tiled Q8.8 .memh weight/bias files
python3 /tiny-tpu/mnist_demo/train_mnist.py

# Pack 100 MNIST test images + labels into a 32-bit aligned Vivado .coe file
python3 /pynq-z2/data/extract_samples.py
```

### 2. Compile Bare-Metal Firmware into IMEM ROM

```bash
cd /neorv32/sw/neo_tpu/infer_100_image_imem_fault
make clean_all all   # Compiles C sources and generates rtl/neorv32/core/neorv32_imem_image.vhd
```

### 3. Package Custom IP & Generate Bitstream in Vivado

1. Run the extended `neorv32_vivado_ip.tcl` script in Vivado to package both the NEORV32 VHDL sources and TinyTPU Verilog files as a single mixed-language IP block.
2. Build the block design (`clk_wiz_0` @ 80 MHz, `proc_sys_reset_0`, `axi_mem_intercon`, `axi_bram_ctrl_0` mapped to `0xC0000000`, address `xlslice`, and `blk_mem_gen_0` initialized with the `.coe` file).
3. Run synthesis and implementation using the `Performance_ExtraTimingOpt` strategy.
4. Enable `.ll` (`-logic_location_file`) and `.ebd` (`BITSTREAM.SEU.ESSENTIALBITS`) generation before running `write_bitstream`.

### 4. Flash Board & Monitor Baseline Output

1. Set the PYNQ-Z2 boot jumper to **JTAG** mode and flash the bitstream via Vivado Hardware Manager or `xsct`.
2. Open a serial terminal on the TTL-to-USB port at **921,600 baud**:

```bash
minicom -b 921600 /dev/ttyUSB<#> # Select USB port
```

3. Onboard LED (`R14`) asserts high upon completion of the 100-image batch.

### 5. Run an Automated Fault-Injection Campaign

```bash
# Configure phase (1: .ll, 2: .ebd, 3: .bit), trial count, serial port, and XSCT path
python3 pynq-z2/fault_test/scripts/fi_test_neo_cfs_tpu.py
```

Master campaign statistics are exported to a `.csv` summary alongside per-trial `.log` files annotated with `.ll` hardware coordinates.

---

## Future Roadmap

* **Broader Model Support:** Extend the accelerator datapath with line buffers, programmable address generation, pooling, and normalization units to support CNNs, RNNs, and compact Transformers (e.g., CIFAR-10, ImageNet subsets, satellite imagery).
* **Systolic Array Scaling:** Leverage the **95.9% unused DSP48E1 slices** to scale beyond 2×2 (e.g., 16×16) and multiply inference throughput.
* **Selective Hardware Hardening:** Utilize remaining LUT/FF headroom for Triple Modular Redundancy (TMR) on sensitive FSM/control paths and enable BRAM ECC.
* **Critical-Path Pipelining:** Insert pipeline stages between the internal I/O switch and CFS frame buffer to push operating frequencies past 80 MHz.
* **Physical Beam Testing:** Validate live flip-flop and multi-bit upsets under proton or neutron irradiation.

---

## Acknowledgments

This project builds on two open-source hardware ecosystems:
* [NEORV32 RISC-V Processor](https://github.com/stnolting/neorv32) by Stephan Nolting
* [TinyTPU](https://github.com/tiny-tpu-v2/tiny-tpu) by Xander Chin, Kenny Guo, Evan Lin, Surya Sure