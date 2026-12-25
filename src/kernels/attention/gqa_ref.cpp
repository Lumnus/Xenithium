// Xenithium · host reference of Muse-Glimmer's decode attention (see gqa_ref.hpp). Host-only.
#include "xenithium/kernels/attention/gqa_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "xenithium/kernels/muse_ref.hpp"

namespace xenithium::kernels {
namespace {
using muse_ref::bf16;
using muse_ref::bf16_to_f32;
using muse_ref::f32_to_bf16;

inline int8_t i8_code(float v, float inv) {
  const float t = std::rint(v * inv);
  return static_cast<int8_t>(t > 127.f ? 127.f : (t < -127.f ? -127.f : t));
}

}  // namespace

void muse_ref_qk_norm_rope(uint16_t *q, uint16_t *k, int q_heads, int k_heads, int head_dim, int pos, int rot_dims,
                           double theta, float eps, float q_scale) {
  const int half = rot_dims / 2;
  auto norm = [&](uint16_t *v, int heads, float mult) {
    for (int h = 0; h < heads; ++h) {
      const size_t off = static_cast<size_t>(h) * head_dim;
      double ss = 0.0;
      for (int d = 0; d < head_dim; ++d) {
        const float x = bf16_to_f32(v[off + d]);
        ss += static_cast<double>(x) * x;
      }
      const float scale = 1.f / std::sqrt(static_cast<float>(ss / head_dim) + eps);
      for (int d = 0; d < head_dim; ++d)
        v[off + d] = f32_to_bf16(bf16_to_f32(v[off + d]) * scale * mult);
    }
  };
  norm(q, q_heads, q_scale);
  norm(k, k_heads, 1.f);
  if (rot_dims <= 0) return;
  auto rope = [&](uint16_t *v, int heads) {
    for (int h = 0; h < heads; ++h) {
      const size_t off = static_cast<size_t>(h) * head_dim;
      for (int i = 0; i < half; ++i) {
        const double angle = static_cast<double>(pos) * std::pow(theta, -2.0 * i / static_cast<double>(rot_dims));
        const float c = bf16(static_cast<float>(std::cos(angle)));
        const float s = bf16(static_cast<float>(std::sin(angle)));
        const float a = bf16_to_f32(v[off + i]), b = bf16_to_f32(v[off + half + i]);
        v[off + i] = f32_to_bf16(a * c - b * s);
        v[off + half + i] = f32_to_bf16(b * c + a * s);
      }
    }
  };
  rope(q, q_heads);
  rope(k, k_heads);
}

void muse_ref_kv_i8(const uint16_t *k, const uint16_t *v, int ntok, int hkv, int head_dim, int8_t *k_codes,
                    int8_t *v_codes, float *k_scale, float *v_scale) {
  for (int t = 0; t < ntok; ++t) {
    for (int kh = 0; kh < hkv; ++kh) {
      const size_t base = (static_cast<size_t>(t) * hkv + kh) * head_dim;
      float ka = 0.f, va = 0.f;
      for (int d = 0; d < head_dim; ++d) {
        ka = std::max(ka, std::fabs(bf16_to_f32(k[base + d])));
        va = std::max(va, std::fabs(bf16_to_f32(v[base + d])));
      }
      const float ks = ka > 0.f ? ka / 127.f : 0.f, vs = va > 0.f ? va / 127.f : 0.f;
      const float ki = ka > 0.f ? 127.f / ka : 0.f, vi = va > 0.f ? 127.f / va : 0.f;
      k_scale[static_cast<size_t>(t) * hkv + kh] = ks;
      v_scale[static_cast<size_t>(t) * hkv + kh] = vs;
      for (int d = 0; d < head_dim; ++d) {
        k_codes[base + d] = i8_code(bf16_to_f32(k[base + d]), ki);
        v_codes[base + d] = i8_code(bf16_to_f32(v[base + d]), vi);
      }
    }
  }
}

namespace {
void gate_out(const std::vector<float> &a, const uint16_t *gate, int hq, int D, uint16_t *out) {
  for (int h = 0; h < hq; ++h)
    for (int d = 0; d < D; ++d) {
      const float gt = bf16_to_f32(gate[static_cast<size_t>(h) * D + d]);
      const float sg = bf16(1.f / (1.f + std::exp(-gt)));
      out[static_cast<size_t>(h) * D + d] = f32_to_bf16(bf16(a[static_cast<size_t>(h) * D + d]) * sg);
    }
}
}  // namespace

void muse_ref_attn_i8_fast(const uint16_t *q, const int8_t *k_codes, const float *k_scale, const int8_t *v_codes,
                           const float *v_scale, int hq, int hkv, int head_dim, int pos, int window, const uint16_t *gate,
                           uint16_t *out) {
  const int grp = hq / hkv;
  const float qk_scale = 1.f / std::sqrt(static_cast<float>(head_dim));
  const int lo = window > 0 && pos + 1 > window ? pos + 1 - window : 0;
  std::vector<float> a(static_cast<size_t>(hq) * head_dim, 0.f);
  std::vector<float> o(static_cast<size_t>(head_dim));
  std::vector<float> scores(static_cast<size_t>(pos - lo + 1));
  std::vector<int8_t> qcode(static_cast<size_t>(head_dim));
  for (int h = 0; h < hq; ++h) {
    const int kh = h / grp;
    float amax = 0.f;
    for (int d = 0; d < head_dim; ++d)
      amax = std::max(amax, std::fabs(bf16_to_f32(q[static_cast<size_t>(h) * head_dim + d])));
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    const float sv = amax > 0.f ? amax / 127.f : 0.f;
    for (int d = 0; d < head_dim; ++d)
      qcode[static_cast<size_t>(d)] = i8_code(bf16_to_f32(q[static_cast<size_t>(h) * head_dim + d]), inv);
    float mx = -INFINITY;
    for (int t = lo; t <= pos; ++t) {
      const size_t base = (static_cast<size_t>(t) * hkv + kh) * head_dim;
      int32_t dot = 0;
      for (int d = 0; d < head_dim; ++d) dot += static_cast<int32_t>(qcode[static_cast<size_t>(d)]) * k_codes[base + d];
      const float x = (static_cast<float>(dot) * (sv * qk_scale)) * k_scale[static_cast<size_t>(t) * hkv + kh];
      scores[static_cast<size_t>(t - lo)] = x;
      mx = std::max(mx, x);
    }
    float l = 0.f;
    std::fill(o.begin(), o.end(), 0.f);
    for (int t = lo; t <= pos; ++t) {
      const float p = std::exp(scores[static_cast<size_t>(t - lo)] - mx);
      l += p;
      const float pv = bf16(p * v_scale[static_cast<size_t>(t) * hkv + kh]);
      const size_t base = (static_cast<size_t>(t) * hkv + kh) * head_dim;
      for (int d = 0; d < head_dim; ++d) o[static_cast<size_t>(d)] += pv * static_cast<float>(v_codes[base + d]);
    }
    for (int d = 0; d < head_dim; ++d)
      a[static_cast<size_t>(h) * head_dim + d] = l > 0.f ? o[static_cast<size_t>(d)] / l : 0.f;
  }
  gate_out(a, gate, hq, head_dim, out);
}

void muse_ref_attn_bf16(const uint16_t *q, const uint16_t *k, const uint16_t *v, int hq, int hkv, int head_dim, int pos,
                        int window, const uint16_t *gate, uint16_t *out) {
  const int grp = hq / hkv;
  const float qk_scale = 1.f / std::sqrt(static_cast<float>(head_dim));
  const int lo = window > 0 && pos + 1 > window ? pos + 1 - window : 0;
  std::vector<float> a(static_cast<size_t>(hq) * head_dim, 0.f);
  std::vector<float> o(static_cast<size_t>(head_dim));
  std::vector<float> scores(static_cast<size_t>(pos - lo + 1));
  for (int h = 0; h < hq; ++h) {
    const int kh = h / grp;
    float mx = -INFINITY;
    for (int t = lo; t <= pos; ++t) {
      const size_t base = (static_cast<size_t>(t) * hkv + kh) * head_dim;
      float dot = 0.f;
      for (int d = 0; d < head_dim; ++d)
        dot += bf16_to_f32(q[static_cast<size_t>(h) * head_dim + d]) * bf16_to_f32(k[base + d]);
      const float x = dot * qk_scale;
      scores[static_cast<size_t>(t - lo)] = x;
      mx = std::max(mx, x);
    }
    float l = 0.f;
    std::fill(o.begin(), o.end(), 0.f);
    for (int t = lo; t <= pos; ++t) {
      const float p = std::exp(scores[static_cast<size_t>(t - lo)] - mx);
      l += p;
      const size_t base = (static_cast<size_t>(t) * hkv + kh) * head_dim;
      for (int d = 0; d < head_dim; ++d) o[static_cast<size_t>(d)] += p * bf16_to_f32(v[base + d]);
    }
    for (int d = 0; d < head_dim; ++d)
      a[static_cast<size_t>(h) * head_dim + d] = l > 0.f ? o[static_cast<size_t>(d)] / l : 0.f;
  }
  gate_out(a, gate, hq, head_dim, out);
}

}  // namespace xenithium::kernels
