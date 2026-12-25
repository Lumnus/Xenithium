# CPU kernels (host references)

The engine keeps a host-only CPU implementation of the kernels whose math is easy to get subtly wrong. They are
compiled into `xenithium_pack` (the `REF` sources in `src/kernels/CMakeLists.txt`) and the host gates link that
library. They are references and micro-benchmark kernels, not a CPU serving backend: a kernel change can be checked
without compiling the SYCL device code, and a new GPU variant has a reference to compare against.

## Muse-Glimmer

| header | CPU kernels |
|---|---|
| `include/xenithium/kernels/muse_ref.hpp` | weightless per-head q / k norm, query-only scale, NEOX RoPE, sigmoid output gate, head softcap |
| `include/xenithium/kernels/attention/gqa_ref.hpp` | per-head prep, int8 KV quantisation, int8-fast decode attention (int8 q·k, P as one bf16, sliding window, output gate) and the exact bf16 attention |
| `include/xenithium/kernels/gemm/w4a16_ref.hpp` | packed W4A16 decode GEMM (bf16 A, fp16 scales, k-split part order) and its swiglu epilogue |

Build and run the gate on any host with a C++20 compiler (no oneAPI, no card):

```bash
g++ -std=c++20 -O2 -Iinclude tests/test_muse_cpu_kernels.cpp \
  src/kernels/pack.cpp src/kernels/gemm/w4a16_ref.cpp src/kernels/attention/gqa_ref.cpp \
  -o /tmp/test_muse_cpu_kernels && /tmp/test_muse_cpu_kernels
```

In a configured tree:

```bash
scripts/build-host.sh xenithium-test-muse-cpu-kernels
./build/xenithium-test-muse-cpu-kernels
```

The gate checks the packed W4 rows and swiglu against the unpacked reference, the prep bit for bit against the host
math, the int8 KV scales, the sliding window and the gate, and int8-fast attention against exact bf16.

## Other host references

- `include/xenithium/kernels/attention/qsa_ref.hpp` — QSA rotary table, int8 / int8-v4 codes, the compressed-key
  indexer and attention references.
- `include/xenithium/kernels/pack.hpp` — weight packers and exact references for int8 VNNI, GPTQ int4, zero-point and
  affine groups, dense bf16.
- `include/xenithium/kernels/moe/moe_cpu.hpp` — the decode MoE's CPU cold-expert path (AVX-512 BF16 / AVX2).
- `include/xenithium/kernels/moe/fp8_experts.hpp` — FP8 expert blob layout and its host reference.
- `include/xenithium/kernels/gemm/lora_ref.hpp`, `include/xenithium/kernels/embed/ple_ref.hpp`,
  `include/xenithium/kernels/encoder/vit_ref.hpp`, `include/xenithium/kernels/residual/hc_steer_ref.hpp` — LoRA, PLE,
  the vision encoder and hyper-connection steering.

## Kernel A/B switches

`StepOptions::attn_grf` and `StepOptions::attn_rows` (and the probe's `--step-opts agrf=...,arows=...`) select the
decode attention group's register file and rows. The Muse-Glimmer 256-GRF instances in `gqa_seg.cpp` are kept for
these comparisons; the served default is the 1-row 128-GRF instance, which measured faster at the short contexts the
decode benchmark uses.
