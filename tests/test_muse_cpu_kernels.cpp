// Host gate for Xenithium's CPU kernels: the Muse-Glimmer decode reference (norms, RoPE, int8 KV, int8-fast
// attention, the sigmoid gate), the packed W4A16 decode GEMM and its swiglu epilogue. Compiles and runs
// without the Intel toolchain or a card: g++ -std=c++20 -Iinclude tests/test_muse_cpu_kernels.cpp \
//   src/kernels/pack.cpp src/kernels/gemm/w4a16_ref.cpp src/kernels/attention/gqa_ref.cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "xenithium/kernels/attention/gqa_ref.hpp"
#include "xenithium/kernels/gemm/w4a16_ref.hpp"
#include "xenithium/kernels/muse_ref.hpp"
#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels;
namespace mr = xenithium::kernels::muse_ref;

namespace {
int g_checks = 0, g_failures = 0;
void check(bool ok, const char *what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("[FAIL] %s\n", what);
  }
}
float bf(float v) { return k::bf16_value(k::bf16_bits(v)); }
float f16(uint16_t h) {
  const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 31u, man = h & 1023u;
  float v;
  if (exp == 0) v = std::ldexp(static_cast<float>(man), -24);
  else if (exp == 31) v = man ? NAN : INFINITY;
  else v = std::ldexp(static_cast<float>(man | 1024u), static_cast<int>(exp) - 25);
  return sign ? -v : v;
}
uint16_t f16_bits(float f) {  // positive normal range only (test scales)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const int e = static_cast<int>((u >> 23) & 0xff) - 127 + 15;
  return static_cast<uint16_t>((e << 10) | ((u >> 13) & 0x3ff));
}

void test_w4a16() {
  std::mt19937 rng(7);
  const int n = 64, kk = 256, groups = kk / k::kW4Group, rows = 3;
  std::vector<uint32_t> qw(static_cast<size_t>(kk / 8) * n);
  for (auto &w : qw) w = rng();
  std::vector<uint16_t> sc(static_cast<size_t>(groups) * n);
  for (auto &s : sc) s = f16_bits(0.01f + 0.02f * (rng() % 100) / 100.f);
  std::vector<uint8_t> packed(static_cast<size_t>(groups) * (n / k::kW4Width) * k::kW4BlockBytes);
  k::pack_w4_gptq(qw.data(), n, kk, packed.data());
  std::vector<uint16_t> a(static_cast<size_t>(rows) * kk);
  for (auto &v : a) v = k::bf16_bits((static_cast<float>(rng() % 2001) - 1000.f) / 1000.f);
  std::vector<float> af(a.size());
  for (size_t i = 0; i < a.size(); ++i) af[i] = k::bf16_value(a[i]);
  std::vector<float> scf(sc.size());
  for (size_t i = 0; i < sc.size(); ++i) scf[i] = f16(sc[i]);
  std::vector<double> ref(static_cast<size_t>(rows) * n);
  k::w4a16_ref(af.data(), qw.data(), scf.data(), rows, n, kk, ref.data());
  for (const int ks : {1, 2, 4}) {
    std::vector<float> got(static_cast<size_t>(rows) * n);
    k::w4a16_rows_ref(a.data(), packed.data(), sc.data(), rows, n, kk, ks, got.data());
    double worst = 0, norm = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - ref[i]));
      norm = std::max(norm, std::fabs(ref[i]));
    }
    char what[128];
    std::snprintf(what, sizeof what, "w4a16 rows ref ksplit %d matches unpacked w4a16_ref (rel %.2e)", ks, worst / std::max(norm, 1e-30));
    check(worst <= 2e-5 * std::max(norm, 1.0), what);
  }
  // swiglu: the packed [gate | up] epilogue equals the plain row reference's gate / up with the kernel's rounds
  const int n_half = n / 2;
  std::vector<uint16_t> h(static_cast<size_t>(rows) * n_half);
  k::w4a16_rows_swiglu_ref(a.data(), packed.data(), sc.data(), rows, n_half, kk, 2, h.data());
  std::vector<float> gu(static_cast<size_t>(rows) * n);
  k::w4a16_rows_ref(a.data(), packed.data(), sc.data(), rows, n, kk, 2, gu.data());
  bool exact = true;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < n_half; ++c) {
      const float g = bf(gu[static_cast<size_t>(r) * n + c]);
      const float u = bf(gu[static_cast<size_t>(r) * n + n_half + c]);
      const float s = bf(g / (1.f + std::exp(-g)));
      exact &= h[static_cast<size_t>(r) * n_half + c] == k::bf16_bits(bf(s * u));
    }
  check(exact, "w4a16 rows swiglu ref is the packed gate | up epilogue bit for bit");
}

void test_muse_prep() {
  std::mt19937 rng(11);
  const int D = 128, qh = 2, kh = 1, pos = 7;
  const float eps = 1e-5f, qscale = 3.87f;
  const double theta = 500000.0;
  std::vector<uint16_t> q(static_cast<size_t>(qh) * D), kk(static_cast<size_t>(kh) * D);
  for (auto &v : q) v = k::bf16_bits((static_cast<float>(rng() % 2001) - 1000.f) / 500.f);
  for (auto &v : kk) v = k::bf16_bits((static_cast<float>(rng() % 2001) - 1000.f) / 500.f);
  for (const int rot : {0, 128}) {
    std::vector<uint16_t> gotq = q, gotk = kk;
    k::muse_ref_qk_norm_rope(gotq.data(), gotk.data(), qh, kh, D, pos, rot, theta, eps, qscale);
    std::vector<float> qf(q.size()), kf(kk.size()), qdummy(q.size(), 0.f), kdummy(kk.size(), 0.f);
    for (size_t i = 0; i < q.size(); ++i) qf[i] = k::bf16_value(q[i]);
    for (size_t i = 0; i < kk.size(); ++i) kf[i] = k::bf16_value(kk[i]);
    mr::qk_norm_query_scale(qf, qdummy, eps, qscale, qh, D);
    mr::qk_norm_query_scale(kdummy, kf, eps, qscale, kh, D);
    if (rot) {
      mr::rope_neox(qf, qh, pos, theta, D);
      mr::rope_neox(kf, kh, pos, theta, D);
    }
    bool same = true;
    for (size_t i = 0; i < q.size(); ++i) same &= gotq[i] == k::bf16_bits(qf[i]);
    for (size_t i = 0; i < kk.size(); ++i) same &= gotk[i] == k::bf16_bits(kf[i]);
    char what[96];
    std::snprintf(what, sizeof what, "muse prep (rot %d) is the host math reference bit for bit", rot);
    check(same, what);
  }
}

void test_muse_attention() {
  std::mt19937 rng(23);
  const int hq = 2, hkv = 1, D = 16, ntok = 32, pos = 20;
  std::vector<uint16_t> q(static_cast<size_t>(hq) * D), k(static_cast<size_t>(ntok) * hkv * D),
      v(static_cast<size_t>(ntok) * hkv * D), gate(static_cast<size_t>(hq) * D);
  auto fill = [&](std::vector<uint16_t> &x) {
    for (auto &e : x) e = k::bf16_bits((static_cast<float>(rng() % 2001) - 1000.f) / 500.f);
  };
  fill(q);
  fill(k);
  fill(v);
  for (auto &e : gate) e = k::bf16_bits((static_cast<float>(rng() % 2001) - 1000.f) / 500.f);
  std::vector<int8_t> kc(k.size()), vc(v.size());
  std::vector<float> ks(static_cast<size_t>(ntok) * hkv), vs(static_cast<size_t>(ntok) * hkv);
  k::muse_ref_kv_i8(k.data(), v.data(), ntok, hkv, D, kc.data(), vc.data(), ks.data(), vs.data());
  bool zero_ok = true;
  for (int t = 0; t < ntok; ++t)
    for (int kh = 0; kh < hkv; ++kh) {
      float ka = 0, va = 0;
      for (int d = 0; d < D; ++d) {
        const size_t at = (static_cast<size_t>(t) * hkv + kh) * D + d;
        ka = std::max(ka, std::fabs(k::bf16_value(k[at])));
        va = std::max(va, std::fabs(k::bf16_value(v[at])));
      }
      zero_ok &= std::fabs(ks[static_cast<size_t>(t) * hkv + kh] - ka / 127.f) <= 1e-7f;
      zero_ok &= std::fabs(vs[static_cast<size_t>(t) * hkv + kh] - va / 127.f) <= 1e-7f;
    }
  check(zero_ok, "muse int8 KV scales are amax / 127");

  std::vector<uint16_t> out(static_cast<size_t>(hq) * D);
  k::muse_ref_attn_i8_fast(q.data(), kc.data(), ks.data(), vc.data(), vs.data(), hq, hkv, D, pos, 0, gate.data(), out.data());
  bool finite = true;
  for (uint16_t e : out) finite &= std::isfinite(k::bf16_value(e));
  check(finite, "muse int8-fast attention output is finite");

  // window: the output must not read tokens before pos - window + 1
  std::vector<int8_t> kc2 = kc, vc2 = vc;
  for (int t = 0; t <= pos - 8; ++t)
    for (int kh = 0; kh < hkv; ++kh)
      for (int d = 0; d < D; ++d) {
        const size_t at = (static_cast<size_t>(t) * hkv + kh) * D + d;
        kc2[at] = static_cast<int8_t>((kc[at] + 37) % 127);
        vc2[at] = static_cast<int8_t>((vc[at] + 53) % 127);
      }
  std::vector<uint16_t> a1(static_cast<size_t>(hq) * D), a2(static_cast<size_t>(hq) * D);
  k::muse_ref_attn_i8_fast(q.data(), kc.data(), ks.data(), vc.data(), vs.data(), hq, hkv, D, pos, 8, gate.data(), a1.data());
  k::muse_ref_attn_i8_fast(q.data(), kc2.data(), ks.data(), vc2.data(), vs.data(), hq, hkv, D, pos, 8, gate.data(), a2.data());
  check(a1 == a2, "muse int8-fast attention window ignores tokens before pos - window + 1");

  // gate: a large negative gate silences the head
  std::vector<uint16_t> off_gate(gate.size(), k::bf16_bits(-80.f));
  k::muse_ref_attn_i8_fast(q.data(), kc.data(), ks.data(), vc.data(), vs.data(), hq, hkv, D, pos, 0, off_gate.data(), out.data());
  bool silent = true;
  for (uint16_t e : out) silent &= std::fabs(k::bf16_value(e)) < 1e-6f;
  check(silent, "muse int8-fast attention gate closes the head");

  // int8-fast vs exact bf16: close on random data
  std::vector<uint16_t> exact(static_cast<size_t>(hq) * D), fast(static_cast<size_t>(hq) * D);
  k::muse_ref_attn_bf16(q.data(), k.data(), v.data(), hq, hkv, D, pos, 0, gate.data(), exact.data());
  k::muse_ref_attn_i8_fast(q.data(), kc.data(), ks.data(), vc.data(), vs.data(), hq, hkv, D, pos, 0, gate.data(), fast.data());
  double worst = 0, norm = 0;
  for (size_t i = 0; i < fast.size(); ++i) {
    worst = std::max(worst, static_cast<double>(std::fabs(k::bf16_value(fast[i]) - k::bf16_value(exact[i]))));
    norm = std::max(norm, static_cast<double>(std::fabs(k::bf16_value(exact[i]))));
  }
  char what[128];
  std::snprintf(what, sizeof what, "muse int8-fast attention vs exact bf16 (worst %.4g, norm %.4g)", worst, norm);
  check(worst <= 0.08 * std::max(norm, 1.0), what);
}
}  // namespace

int main() {
  test_w4a16();
  test_muse_prep();
  test_muse_attention();
  std::printf("\n%s: %d checks, %d failure(s)\n", g_failures ? "FAILED" : "OK", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
