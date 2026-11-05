<p align="center">
  <img src="https://img.shields.io/badge/Platform-NVIDIA%20GeForce%20RTX%203090-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="NVIDIA RTX 3090">
  <img src="https://img.shields.io/badge/Architecture-Ampere%20sm__86%20GA102-black?style=flat-square&logo=nvidia&logoColor=76B900" alt="sm_86 GA102">
  <img src="https://img.shields.io/badge/Engine-Native%20C%2B%2B%2FCUDA%20Source%20Build-blue?style=flat-square" alt="Native Build">
  <img src="https://img.shields.io/badge/Model-DeepSeek%20V4.1%20Flash%20(552B)-8A2BE2?style=flat-square" alt="DeepSeek V4.1">
  <img src="https://img.shields.io/badge/VRAM-24GB%20GDDR6X%20%40%20936%20GB%2Fs-orange?style=flat-square" alt="24GB GDDR6X">
  <img src="https://img.shields.io/badge/API-OpenAI%20Compatible-00A67E?style=flat-square&logo=openai&logoColor=white" alt="OpenAI API">
</p>

<h1 align="center">⚡ KireiStrataDS41-CUDA3090</h1>

<p align="center">
  <b>Standalone Native C++/CUDA High-Throughput MoE Runtime & DSpark Speculative Server for DeepSeek V4.1 Flash</b><br>
  <i>Built from source for NVIDIA RTX 3090 (Ampere sm_86, 24 GB VRAM) + Multi-Core Host RAM PCIe Streaming. Zero binary blobs, fully self-contained.</i>
</p>

<p align="center">
  <a href="#overview"><strong>Overview</strong></a> ·
  <a href="#benchmarks">Performance Benchmarks</a> ·
  <a href="#quickstart">Quickstart & Installation</a> ·
  <a href="#agent-installation-prompt">Agent Installation Prompt</a> ·
  <a href="#api-reference">API Reference</a> ·
  <a href="#service-management">Service Management</a>
</p>

---

## 🎯 Overview

**KireiStrataDS41-CUDA3090** is a complete, self-contained C++/CUDA runtime specifically optimized for running massive Mixture-of-Experts models (like **DeepSeek V4.1 Flash**, 552B total parameters) on a single 24GB consumer GPU (**NVIDIA GeForce RTX 3090**).

### Key Highlights
- **100% Source-Based**: Contains the full C++, CUDA, and Python codebase. No binary blobs or external repository dependencies.
- **Dynamic System CUDA Linking**: Links directly against system `libcudart`, `libcublas`, and `libcublasLt` (CUDA 12.x / 13.x).
- **Asynchronous PCIe DMA Streaming**: Streams non-resident experts across PCIe Gen4 x16 at 31.5 GB/s in parallel with GPU computation (`DS4_STREAM=1`, `DS4_LAND=1`).
- **DSpark Speculative Drafter (MTP)**: Generates speculative token windows with 88%–100% acceptance rates.
- **P-Core Hardware Topology Pinning**: Binds worker threads to CPU Performance Cores (`taskset -c 0-11`), eliminating E-Core latency stalls.
- **Built-in OpenAI Server & Web UI**: Serves standard OpenAI `/v1/chat/completions` API alongside an interactive browser chat interface.

---

## 📊 Performance Benchmarks (Measured on RTX 3090)

| Mode | Tokens / Sec | TTFT | Acceptance | CPU Temp |
|---|:---:|:---:|:---:|:---:|
| **Stock / Unpinned** | 3.45 tok/s | ~7.2s | OFF | 93°C (E-core thrashing) |
| **KireiStrata + P-Core Pinning** | **13.6 – 15.5 tok/s** | **~2.7s** | **88% – 100% (3 tokens)** | **54°C (Cool & Stable)** |

---

## 🚀 Quickstart & Installation

### 1. Prerequisites (Host Machine)
- **NVIDIA GPU**: RTX 3090, RTX 4090, or compatible Ampere/Ada GPU (24GB VRAM).
- **OS**: Linux x86_64 (Ubuntu 22.04 / 24.04, Debian, Arch, etc.).
- **Tools**: CUDA Toolkit (12.0+ or 13.x), `g++`, `cmake`, `ninja-build`, `python3` (or `uv`).

```bash
# On Ubuntu / Debian:
sudo apt update
sudo apt install -y build-essential cmake ninja-build python3-venv git
```

### 2. Clone the Repository
```bash
git clone https://github.com/0xfunboy/KireiStrataDS41-CUDA3090.git
cd KireiStrataDS41-CUDA3090
```

### 3. Automated Setup & Native Build
Run the automated installation script, which sets up the Python virtual environment, installs requirements, and compiles the native engine (`bin/kireistrata-dsv41`):

```bash
bash scripts/install.sh
```

*(Alternatively, to compile only the C++/CUDA engine: `bash scripts/build.sh`)*

### 4. Model Weights Configuration
Edit `config/cuda3090-optimized.json` to specify your model pack and tokenizer paths:
```json
{
  "exe": "/path/to/KireiStrataDS41-CUDA3090/bin/kireistrata-dsv41",
  "args": [
    "--pack", "/path/to/models/deepseek-v4.1-flash-ist-das-2.00bpw",
    "--max-context", "32768",
    "--eos", "1",
    "--vision", "off",
    "--dspark", "on",
    "--dspark-conf", "0.65",
    "--dspark-block", "3",
    "--cpu-threads", "6",
    "--experts", "5",
    "--reserve-mib", "400"
  ],
  "tokenizer": "/path/to/models/deepseek-v4.1-flash-ist-das-2.00bpw/tokenizer"
}
```

### 5. Start the Server
```bash
# Default: binds to port 8085 on 0.0.0.0
bash scripts/run-server.sh 8085 0.0.0.0
```

Access the Web UI in your browser at: `http://localhost:8085`

---

## 🤖 Agent Installation Prompt

If you want another AI Agent to automatically install, configure, and run this repository on a remote or fresh machine, copy and paste this exact prompt:

```text
Clona e installa il repository https://github.com/0xfunboy/KireiStrataDS41-CUDA3090.git
Esegui i seguenti passaggi in autonomia:
1. Verifica la presenza dei prerequisiti di sistema: driver NVIDIA, CUDA Toolkit (nvcc), cmake, g++, ninja, python3.
2. Clona il repository ed entra nella cartella KireiStrataDS41-CUDA3090.
3. Esegui `bash scripts/install.sh` per creare il virtualenv Python e compilare da sorgente il binario nativo bin/kireistrata-dsv41 per architettura sm_86.
4. Aggiorna `config/cuda3090-optimized.json` inserendo i percorsi assoluti corretti per il binario "exe", il modello "--pack" e il "tokenizer".
5. Avvia il server con `bash scripts/run-server.sh 8085 0.0.0.0` e verifica con curl http://127.0.0.1:8085/v1/models che il modello DeepSeek-V4.1-Flash sia caricato e operativo.
```

---

## 📡 API Reference

Standard OpenAI API endpoint: `http://<IP>:8085/v1/chat/completions`

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8085/v1",
    api_key="not-needed"
)

response = client.chat.completions.create(
    model="deepseek-v4.1-flash",
    messages=[{"role": "user", "content": "Ciao! Chi sei e quali ottimizzazioni stai usando?"}],
    temperature=0.7,
    max_tokens=100,
    stream=True
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

---

## 🔧 Service Management (Systemd)

To run the server as a background service:

```bash
# Copy and enable user service
mkdir -p ~/.config/systemd/user
cp systemd/kirei-strata-cuda3090.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now kirei-strata-cuda3090.service

# Check logs
journalctl --user -u kirei-strata-cuda3090.service -f
```

---

## 📜 License & Acknowledgments

- **Engine & Optimizations**: Custom native integration for NVIDIA RTX 3090 / Ampere (`sm_86`).
- **Model**: DeepSeek-V4.1-Flash by DeepSeek AI.
- **Third Party**: ggml / llama.cpp (MIT), Project Maya (MIT), Strata components (MIT).
