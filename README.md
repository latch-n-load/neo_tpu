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