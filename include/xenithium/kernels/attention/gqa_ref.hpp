// Xenithium · host reference of Muse-Glimmer's decode attention (the CPU kernels used to check the SYCL
// attention body without compiling device code). Host-only: no SYCL.
//
// The reference works on a contiguous token cache (K / V rows 0 .. pos), not on the card's page table.
// Its numerics are the served int8-fast path: the weightless per-head q / k norm and query scale, NEOX
// rotary over the sliding layers' 128 dims (full layers are NoPE), int8 K / V codes with one fp32 scale
// per (token, kv head), int8 q codes per (row, q head), int8 q.k, P as one bf16 and the sigmoid output
// gate. The bf16 entry point is the exact reference for comparisons.
#pragma once

#include <cstdint>

namespace xenithium::kernels {

// Muse's per-head prep in place on bf16 bits: weightless q / k norm (eps), query-only q_scale, then NEOX
// rotary over rot_dims (0 = NoPE, 128 = every dim of a 128-dim head).
void muse_ref_qk_norm_rope(uint16_t *q, uint16_t *k, int q_heads, int k_heads, int head_dim, int pos, int rot_dims,
                           double theta, float eps, float q_scale);

// Quantise bf16 K / V rows [ntok][hkv][head_dim] to the int8 cache: one scale per (token, kv head),
// codes = clamp(rne(x / scale), +-127); an all-zero row has scale 0 and zero codes.
void muse_ref_kv_i8(const uint16_t *k, const uint16_t *v, int ntok, int hkv, int head_dim, int8_t *k_codes,
                    int8_t *v_codes, float *k_scale, float *v_scale);

// One decode row's attention with the int8-fast numerics. q / gate / out are bf16 bits [hq][head_dim];
// the cache is [ntok][hkv][head_dim] with scales [ntok][hkv]. window > 0 keeps the last `window` tokens
// (including the row's own token); 0 attends to the whole context.
void muse_ref_attn_i8_fast(const uint16_t *q, const int8_t *k_codes, const float *k_scale, const int8_t *v_codes,
                           const float *v_scale, int hq, int hkv, int head_dim, int pos, int window, const uint16_t *gate,
                           uint16_t *out);

// The exact bf16 attention for comparison: K / V are bf16 bits [ntok][hkv][head_dim].
void muse_ref_attn_bf16(const uint16_t *q, const uint16_t *k, const uint16_t *v, int hq, int hkv, int head_dim, int pos,
                        int window, const uint16_t *gate, uint16_t *out);

}  // namespace xenithium::kernels
