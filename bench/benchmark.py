#!/usr/bin/env python3
"""
benchmark.py - Automated Benchmark Client for KireiStrataDS41-CUDA3090
Measures TTFT, Decode throughput, total latency, and streams responses.
"""

import argparse
import json
import sys
import time
import urllib.request

DEFAULT_PROMPTS = [
    "Write a concise Python function to calculate the Fibonacci sequence using memoization.",
    "Explain the architectural differences between NUMA CPU memory and discrete GPU GDDR6X memory bandwidth.",
    "Generate a valid JSON object detailing the hardware specifications of an NVIDIA GeForce RTX 3090."
]

def benchmark_endpoint(base_url: str, prompt: str, max_tokens: int = 128) -> dict:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": "deepseek-v4.1-flash",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": True
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    t0 = time.perf_counter()
    first_token_time = None
    output_tokens = 0
    full_text = []
    server_tok_per_sec = None

    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for line in resp:
                line_str = line.decode("utf-8").strip()
                if not line_str or not line_str.startswith("data:"):
                    continue
                data_part = line_str[5:].strip()
                if data_part == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_part)
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content") or delta.get("reasoning_content") or ""
                    if content:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        output_tokens += 1
                        full_text.append(content)
                    if "timings" in chunk and chunk["timings"].get("predicted_per_second"):
                        server_tok_per_sec = chunk["timings"]["predicted_per_second"]
                        server_tokens = chunk["timings"].get("predicted_n", 0)
                        if server_tokens > 0:
                            output_tokens = server_tokens
                    elif "usage" in chunk and chunk["usage"].get("completion_tokens"):
                        output_tokens = chunk["usage"]["completion_tokens"]
                except Exception:
                    continue
    except Exception as e:
        return {"ok": False, "error": str(e)}

    t_end = time.perf_counter()
    total_time = t_end - t0
    ttft_s = (first_token_time - t0) if first_token_time else total_time
    decode_time = (t_end - first_token_time) if first_token_time else total_time
    tok_per_sec = server_tok_per_sec if server_tok_per_sec is not None else (output_tokens / decode_time if decode_time > 0 else 0.0)

    return {
        "ok": True,
        "prompt": prompt[:40] + "...",
        "output_tokens": output_tokens,
        "total_time_s": total_time,
        "ttft_ms": ttft_s * 1000.0,
        "decode_tok_per_sec": tok_per_sec,
        "sample_output": "".join(full_text)[:120] + "..."
    }

def main():
    parser = argparse.ArgumentParser(description="KireiStrataDS41 Benchmark Client")
    parser.add_argument("--url", default="http://127.0.0.1:8085", help="Base URL of OpenAI server")
    parser.add_argument("--tokens", type=int, default=128, help="Max tokens per generation")
    args = parser.parse_args()

    print("==========================================================================")
    print("🚀 Benchmarking KireiStrataDS41-CUDA3090 Endpoint:", args.url)
    print("==========================================================================")

    results = []
    for idx, prompt in enumerate(DEFAULT_PROMPTS, 1):
        print(f"\n[Test {idx}/{len(DEFAULT_PROMPTS)}] Prompt: \"{prompt[:50]}...\"")
        res = benchmark_endpoint(args.url, prompt, args.tokens)
        if not res["ok"]:
            print(f"  ❌ Error: {res.get('error')}")
            continue

        print(f"  ✅ TTFT: {res['ttft_ms']:.1f} ms | Generated: {res['output_tokens']} tokens")
        print(f"  ⚡ Decode Speed: {res['decode_tok_per_sec']:.2f} tok/s | Total Time: {res['total_time_s']:.2f} s")
        print(f"  📝 Preview: {res['sample_output']}")
        results.append(res)

    if results:
        avg_speed = sum(r["decode_tok_per_sec"] for r in results) / len(results)
        avg_ttft = sum(r["ttft_ms"] for r in results) / len(results)
        print("\n==========================================================================")
        print(f"🎯 SUMMARY BENCHMARK RESULTS:")
        print(f"   Average Decode Speed : {avg_speed:.2f} tokens/second")
        print(f"   Average TTFT         : {avg_ttft:.1f} ms")
        print("==========================================================================")

if __name__ == "__main__":
    main()

