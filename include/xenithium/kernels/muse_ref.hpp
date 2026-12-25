// Xenithium · host reference of the Muse-Glimmer math that differs from the qwen35 dense runtime.
// These are the CPU kernels the tests and the attention reference use to check the SYCL kernels without
// compiling the device code: f32 / explicit bf16 rounds, host-only (no SYCL).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace xenithium::kernels::muse_ref {

// Round-to-nearest-even f32 -> bf16 (the engine's activation round).
inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof u);
  const uint32_t lsb = (u >> 16) & 1u;
  const uint32_t rounding_bias = 0x7fffu + lsb;
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}

inline float bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }

// RMS norm with a gain of (w + wadd) and a scalar mult applied to the result. Both the reduction and
// the scale are f32; the output is rounded to bf16 once.
//   centered branch norm: wadd = 1, mult = 1
//   final plain norm:     wadd = 0, mult = output_multiplier
//   weightless norm:      w = nullptr (gain 1), wadd = 0, mult = 1
inline void rms_norm(std::span<const float> x, std::span<const float> w, std::span<float> y,
                     float eps, float wadd = 0.0f, float mult = 1.0f) {
  const size_t n = x.size();
  double ss = 0.0;
  for (size_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  const float scale = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
  for (size_t i = 0; i < n; ++i) {
    const float gain = (w.empty() ? 1.0f : w[i]) + wadd;
    y[i] = bf16(x[i] * scale * gain * mult);
  }
}

// Weightless per-head q/k norm in f32, then query-only prescale. head_dim must be 128.
// Returns bf16-rounded rows in place.
inline void qk_norm_query_scale(std::span<float> q, std::span<float> k, float eps, float query_scale,
                                int heads, int head_dim = 128) {
  const size_t hn = static_cast<size_t>(head_dim);
  for (int h = 0; h < heads; ++h) {
    const size_t off = static_cast<size_t>(h) * hn;
    double sq = 0.0, sk = 0.0;
    for (size_t i = 0; i < hn; ++i) {
      sq += static_cast<double>(q[off + i]) * q[off + i];
      sk += static_cast<double>(k[off + i]) * k[off + i];
    }
    const float qs = 1.0f / std::sqrt(static_cast<float>(sq / hn) + eps);
    const float ks = 1.0f / std::sqrt(static_cast<float>(sk / hn) + eps);
    for (size_t i = 0; i < hn; ++i) {
      q[off + i] = bf16(q[off + i] * qs * query_scale);
      k[off + i] = bf16(k[off + i] * ks);
    }
  }
}

// NEOX half-split rotary over all 128 dims: pairs (i, i+64), inv_freq = theta^(-2i/128).
// Only sliding layers use it; full layers are NoPE (leave the rows untouched).
inline void rope_neox(std::span<float> v, int heads, int pos, double theta, int head_dim = 128) {
  const size_t hn = static_cast<size_t>(head_dim), half = hn / 2;
  for (int h = 0; h < heads; ++h) {
    const size_t off = static_cast<size_t>(h) * hn;
    for (size_t i = 0; i < half; ++i) {
      const double angle = static_cast<double>(pos) * std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(hn));
      const float c = bf16(static_cast<float>(std::cos(angle)));
      const float s = bf16(static_cast<float>(std::sin(angle)));
      const float a = v[off + i], b = v[off + half + i];
      v[off + i] = bf16(a * c - b * s);
      v[off + half + i] = bf16(b * c + a * s);
    }
  }
}

// Muse's attention output gate: sigmoid(gate_proj(x)), one gate element per q/k dimension.
inline void output_gate(std::span<float> attn, std::span<const float> gate) {
  for (size_t i = 0; i < attn.size(); ++i)
    attn[i] = bf16(attn[i] * bf16(1.0f / (1.0f + std::exp(-gate[i]))));
}

// Head: logits *= output_multiplier (if not already folded into the final norm), then
// 20 * tanh(logits / 20) in f32.
inline void logit_softcap(std::span<float> logits, float cap, float multiplier) {
  for (size_t i = 0; i < logits.size(); ++i) {
    const float x = logits[i] * multiplier;
    logits[i] = cap * std::tanh(x / cap);
  }
}

}  // namespace xenithium::kernels::muse_ref
