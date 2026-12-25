// Xenithium · host reference of the decode W4A16 GEMM on packed blocks (see w4a16_ref.hpp). Host-only.
#include "xenithium/kernels/gemm/w4a16_ref.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {
namespace {
inline float f16_value(uint16_t h) {
  const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 31u, man = h & 1023u;
  float v;
  if (exp == 0) v = std::ldexp(static_cast<float>(man), -24);
  else if (exp == 31) v = man ? NAN : INFINITY;
  else v = std::ldexp(static_cast<float>(man | 1024u), static_cast<int>(exp) - 25);
  return sign ? -v : v;
}

inline int code_at(const uint8_t *blk, int kg, int lane) {
  const uint8_t b = blk[static_cast<size_t>(kg / 2) * kW4Width + lane];
  return (kg & 1) ? (b >> 4) : (b & 15);
}
}  // namespace

void w4a16_rows_ref(const uint16_t *a, const uint8_t *w_packed, const uint16_t *scales_f16, int rows, int n, int k,
                    int ksplit, float *c) {
  const int groups = k / kW4Group, ntiles = n / kW4Width;
  const int ks = ksplit <= 0 ? 1 : (ksplit > groups ? groups : ksplit);
  std::vector<float> part(static_cast<size_t>(ks));
  for (int r = 0; r < rows; ++r) {
    for (int col = 0; col < n; ++col) {
      const int tile = col / kW4Width, lane = col % kW4Width;
      for (int p = 0; p < ks; ++p) {
        const int g0 = p * groups / ks, g1 = (p + 1) * groups / ks;
        float acc = 0.f;
        for (int g = g0; g < g1; ++g) {
          const uint8_t *blk = w_packed + (static_cast<size_t>(g) * ntiles + tile) * kW4BlockBytes;
          double sum = 0.0;
          for (int kg = 0; kg < kW4Group; ++kg) {
            const float av = bf16_value(a[static_cast<size_t>(r) * k + g * kW4Group + kg]);
            sum += static_cast<double>(av) * (code_at(blk, kg, lane) - kW4Zero);
          }
          acc += static_cast<float>(sum) * f16_value(scales_f16[static_cast<size_t>(g) * n + col]);
        }
        part[static_cast<size_t>(p)] = acc;
      }
      float total = 0.f;
      for (int p = 0; p < ks; ++p) total += part[static_cast<size_t>(p)];
      c[static_cast<size_t>(r) * n + col] = total;
    }
  }
}

void w4a16_rows_swiglu_ref(const uint16_t *a, const uint8_t *w_packed, const uint16_t *scales_f16, int rows, int n_half,
                           int k, int ksplit, uint16_t *h) {
  const int n = 2 * n_half;
  std::vector<float> gu(static_cast<size_t>(rows) * n);
  w4a16_rows_ref(a, w_packed, scales_f16, rows, n, k, ksplit, gu.data());
  for (int r = 0; r < rows; ++r)
    for (int col = 0; col < n_half; ++col) {
      const float g = bf16_value(bf16_bits(gu[static_cast<size_t>(r) * n + col]));
      const float u = bf16_value(bf16_bits(gu[static_cast<size_t>(r) * n + n_half + col]));
      const float silu = bf16_value(bf16_bits(g / (1.f + std::exp(-g))));
      h[static_cast<size_t>(r) * n_half + col] = bf16_bits(bf16_value(bf16_bits(silu * u)));
    }
}

}  // namespace xenithium::kernels
