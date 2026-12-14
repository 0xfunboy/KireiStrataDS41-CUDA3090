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
  <b>DeepSeek V4.1 Flash on a single RTX 3090</b><br>
  Strata C++/CUDA · Host memory streaming · DSpark speculative decoding
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#agent-installation-prompt">Agent installation prompt</a> ·
  <a href="#api-reference">API reference</a> ·
  <a href="#service-management">Service management</a>
</p>

## Overview

This project integrates the Strata engine with a Python server for
DeepSeek V4.1 Flash. The reference workstation uses **one 24 GB RTX 3090**.
Weights outside GPU memory can stream from host RAM over PCIe. The 24 GB
figure describes the card, so plan separately for the model pack, host
memory and tokenizer.

- The [native build](scripts/build.sh) compiles the C++ and CUDA engine
  for Ampere `sm_86` and uses the system CUDA toolkit.
- The [launcher](scripts/run-server.sh) selects GPU 0, enables expert
  streaming and restricts execution to logical CPUs 0–11. Verify that
  mapping against your processor before applying it elsewhere.
- The [reference preset](config/cuda3090-optimized.json) selects the
  2.00 bpw pack, a 32768-token context, six CPU threads and DSpark
  with a three-token block and confidence threshold of 0.65.
- The [server](serve/server.py) exposes a browser interface and the
  OpenAI-compatible `/v1/chat/completions` route.

## Benchmarks

The original workstation notes report the following observations.
CPU affinity and speculative decoding changed together. These figures
cannot isolate the effect of pinning alone.

| Configuration | Decode | First token | Draft acceptance | CPU temperature |
| --- | ---: | ---: | ---: | ---: |
| Unpinned, drafting off | 3.45 tokens/s | ~7.2 s | Off | 93 °C |
| Pinned, DSpark enabled | 13.6–15.5 tokens/s | ~2.7 s | 88–100% | 54 °C |

### Run a fresh comparison

Once the server is ready, run the [streaming client](bench/benchmark.py).

```bash
git rev-parse HEAD
python3 bench/benchmark.py --url http://127.0.0.1:8085 --tokens 128
```

The client sends three prompts about Python memoization, memory architecture
and JSON formatting at temperature 0.2. It times the first content or
reasoning chunk and prefers server-reported decode timing. In the absence
of timing and usage data, chunk counts only approximate token counts.

Record the revision, model pack, CPU affinity, preset and cache state with
each result. The historical table lacks a per-prompt record tying it to this
exact test. Measure temperatures and draft acceptance separately.
The [native benchmark](scripts/bench-cuda3090.sh) uses fixed token IDs and
a different context limit, so keep its results separate from HTTP runs.

## Quickstart

### 1. Prerequisites (Host Machine)
- **NVIDIA GPU** — the default build targets an RTX 3090. Set `CUDAARCHS` to match other GPUs.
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
Update the absolute paths in [the reference configuration](config/cuda3090-optimized.json),
including `exe`, `--pack`, `tokenizer`, `cwd` and `log`. The excerpt below shows
the main engine options. Keep the remaining settings in the file.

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
# Use loopback for local testing
bash scripts/run-server.sh 8085 127.0.0.1
```

Open [the Web UI](http://127.0.0.1:8085/) and check [the model list](http://127.0.0.1:8085/v1/models).

---

## Agent Installation Prompt

This example asks an installation agent to configure a local Linux workstation.

```text
Clona e installa il repository https://github.com/0xfunboy/KireiStrataDS41-CUDA3090.git
Esegui i seguenti passaggi in autonomia:
1. Verifica la presenza dei prerequisiti di sistema: driver NVIDIA, CUDA Toolkit (nvcc), cmake, g++, ninja, python3.
2. Clona il repository ed entra nella cartella KireiStrataDS41-CUDA3090.
3. Esegui `bash scripts/install.sh` per creare il virtualenv Python e compilare da sorgente il binario nativo bin/kireistrata-dsv41 per architettura sm_86.
4. Aggiorna `config/cuda3090-optimized.json` inserendo i percorsi assoluti corretti per il binario "exe", il modello "--pack", il "tokenizer", la directory "cwd" e il file "log".
5. Avvia il server con `bash scripts/run-server.sh 8085 127.0.0.1` e verifica con curl http://127.0.0.1:8085/v1/models che il modello DeepSeek-V4.1-Flash sia caricato e operativo.
```

---

## API Reference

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

## Service Management

Review [the systemd unit](systemd/kirei-strata-cuda3090.service) before
enabling it. Set `WorkingDirectory` and `ExecStart` to the local checkout.
The example unit binds to all interfaces. For local use, change the last
argument of `ExecStart` to `127.0.0.1` and stop the foreground process first.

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
