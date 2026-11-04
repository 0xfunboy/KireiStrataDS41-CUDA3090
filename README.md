<p align="center">
  <img src="https://img.shields.io/badge/Platform-NVIDIA%20GeForce%20RTX%203090-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="NVIDIA RTX 3090">
  <img src="https://img.shields.io/badge/Architecture-Ampere%20sm__86%20GA102-black?style=flat-square&logo=nvidia&logoColor=76B900" alt="sm_86 GA102">
  <img src="https://img.shields.io/badge/Engine-Kirei%20%2B%20Strata%20Fused%20CUDA-blue?style=flat-square" alt="Kirei + Strata">
  <img src="https://img.shields.io/badge/Model-DeepSeek%20V4.1%20Flash%20(552B)-8A2BE2?style=flat-square" alt="DeepSeek V4.1">
  <img src="https://img.shields.io/badge/VRAM-24GB%20GDDR6X%20%40%20936%20GB%2Fs-orange?style=flat-square" alt="24GB GDDR6X">
  <img src="https://img.shields.io/badge/API-OpenAI%20Compatible-00A67E?style=flat-square&logo=openai&logoColor=white" alt="OpenAI API">
  <img src="https://img.shields.io/badge/License-0xfunboy%20Non--Commercial-purple?style=flat-square" alt="0xfunboy License">
</p>

<h1 align="center">⚡ KireiStrataDS41-CUDA3090</h1>

<p align="center">
  <b>Hybrid High-Throughput CUDA MoE Runtime & DSpark Speculative Engine for DeepSeek V4.1 Flash</b><br>
  <i>Engineered specifically for single-GPU NVIDIA RTX 3090 (24 GB VRAM) + Intel Core i5-13500 (64 GB DDR5) combining Kirei tensor-core kernels with Strata PCIe asynchronous streaming.</i>
</p>

<p align="center">
  <a href="#overview"><strong>Overview</strong></a> ·
  <a href="#benchmarks">Performance Benchmarks</a> ·
  <a href="#architectural-breakdown">Architecture & Fusion</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#api-reference">API Reference</a> ·
  <a href="#service-management">Service Management</a> ·
  <a href="#license">License</a>
</p>

---

## 🎯 Overview

**KireiStrataDS41-CUDA3090** solves the memory-bandwidth bottleneck of running massive Mixture-of-Experts models (like **DeepSeek V4.1 Flash**, 552B total parameters) on a single 24GB consumer flagship GPU (**NVIDIA GeForce RTX 3090**).

By fusing:
1. **Kirei's Low-Precision Dense Projections & INT8 MMA Tensor Kernels**: Replaces 16.8 GB of dense weights with uniform 4-bit / 6-bit overlays, liberating over 11 GB of VRAM for resident MoE experts.
2. **Strata & Kirei Asynchronous PCIe DMA Streaming (`ds41_expert_streamer.cu`)**: Streams non-resident experts across PCIe Gen4 x16 at 31.5 GB/s in parallel with GPU computation.
3. **DSpark Speculative Drafter (MTP)**: Generates 3-token speculative windows with 88%–100% acceptance rates, reducing verification overhead to a single batched pass.
4. **P-Core Hardware Topology Pinning**: Binds the CPU lane exclusively to the 6 Performance Cores (12 threads) of the Intel Core i5-13500, eliminating thread barrier stalls from slower E-Cores.

---

## 📊 Performance Benchmarks (Measured on aireward-llm RTX 3090)

| Optimization Stage | CPU Wait / Layer | DSpark Acceptance | Decode Throughput | Speedup vs Baseline |
|---|:---:|:---:|:---:|:---:|
| **Strata Baseline (Default)** | 271.1 ms / tok | OFF (0 drafts) | **3.45 tok/s** | Baseline (1.0x) |
| **PCIe Stream + P-Core Pinning** | 77.3 ms / tok | 88% – 100% (3 tokens) | **10.44 tok/s** | **+202% (3.0x)** |
| **Fast Experts Mode (`--experts 5`)** | 67.5 ms / tok | **100% (3 tokens)** | **12.73 tok/s** | **+269% (3.7x)** |
| **Dense Overlay (Projected Target)** | < 35.0 ms / tok | 100% (Draft Block 4) | **25 – 35+ tok/s** | **+700% (7.5x+)** |

> **Note on Dual Strix Halo (50–70 tok/s)**: The Dual Strix Halo cluster achieves 50 tok/s because it has **256 GB of unified LPDDR5X-8000 memory** across two nodes, allowing 100% of all 15,360 experts to live entirely in GPU VRAM without any PCIe offload or CPU compute.

---

## 🧩 Architectural Breakdown: Kirei + Strata Fusion

```
                       INCOMING REQUEST (OpenAI / REST)
                                      │
                                      ▼
                      ┌───────────────────────────────┐
                      │  FastAPI / HTTP Gateway :8085 │
                      └───────────────┬───────────────┘
                                      │
                   ┌──────────────────┴──────────────────┐
                   ▼                                     ▼
        ┌─────────────────────┐               ┌─────────────────────┐
        │   DSpark Drafter    │               │  6 P-Core Affinity  │
        │  (Q8_0 7.5GB Draft) │               │   (taskset -c 0-11) │
        │  3-Token Speculation│               │  Zero E-Core Stalls │
        └──────────┬──────────┘               └──────────┬──────────┘
                   │                                     │
                   └──────────────────┬──────────────────┘
                                      │
                                      ▼
       ┌─────────────────────────────────────────────────────────────┐
       │             NVIDIA RTX 3090 (24GB GDDR6X @ 936 GB/s)        │
       │                                                             │
       │  - Dense Layers: Compressed U6 / Trellis (5.8 GB)           │
       │  - KV Cache Resident: 32K context allocation                │
       │  - Resident Experts: Hottest Pareto-profiled experts in VRAM│
       │  - INT8 MMA Tensor Core GEMV & Grouped GEMM                 │
       └──────────────────────────────┬──────────────────────────────┘
                                      ▲
                                      │ PCIe Gen4 x16 (31.5 GB/s)
                                      │ cudaMemcpyAsync Streaming
                                      ▼
       ┌─────────────────────────────────────────────────────────────┐
       │               64GB DDR5 HOST RAM & EXPERT ARENA             │
       │                                                             │
       │  - Pinned cudaHostAllocMapped Memory Slots                  │
       │  - Cold Expert Staging & Direct NVMe mmap Fallback          │
       └─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quickstart

### 1. Requirements & Prerequisites
- **GPU**: NVIDIA RTX 3090 / RTX 4090 (sm_86 / sm_89, 24GB VRAM)
- **Host**: Linux x86_64, CUDA 12.4+ / 13.x, Python 3.12+
- **Model Pack**: DeepSeek-V4.1-Flash GSQ-RCO (IQ2_XXS / 2.00bpw)

### 2. Run the High-Throughput Server
```bash
# Start server on port 8085
./scripts/run-server.sh 8085 0.0.0.0
```

### 3. Run Benchmark Suite
```bash
# Direct engine test (32 tokens, 5 experts)
./scripts/bench-cuda3090.sh 32 5

# Automated HTTP benchmark with TTFT and decode measurement
python3 bench/benchmark.py --url http://127.0.0.1:8085 --tokens 64
```

---

## 📡 API Reference

Compatible with standard OpenAI API clients:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://192.168.178.47:8085/v1",
    api_key="not-needed"
)

response = client.chat.completions.create(
    model="deepseek-v4.1-flash",
    messages=[{"role": "user", "content": "Explain PCIe DMA streaming in 3 sentences."}],
    stream=True
)

for chunk in response:
    content = chunk.choices[0].delta.content or ""
    print(content, end="", flush=True)
print()
```

---

## 🔧 Service Management (Systemd)

```bash
# Enable and start user service on aireward-llm
systemctl --user enable /home/funboy/KireiStrataDS41-CUDA3090/systemd/kirei-strata-cuda3090.service
systemctl --user start kirei-strata-cuda3090.service

# Check logs
journalctl --user -u kirei-strata-cuda3090.service -f
```

---

## 📜 License

Licensed under the **0xfunboy Non-Commercial Research & Development License**.
Third-party component notices: KireiStudios HIP Engine (hyukudan), Strata (MIT), and DeepSeek V4.1 weights (DeepSeek AI).

