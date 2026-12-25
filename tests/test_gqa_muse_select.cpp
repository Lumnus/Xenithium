// Gate for page-selected prefill on Muse's full layers (gqa_rows' `select` at 16 q heads per kv head, head_dim 128; blocks of 8
// rows share one page set; gqa_sel.cpp, gqa_fa.cpp's SEL instance), on one card's shape of a pair and on a single card's,
// int8 KV with random history, int8 q.k with P hi only:
// - the pages' key bounds == the host's min / max, bit for bit;
// - sets that hold every page (a count of 0, and the full list) == the dense body, bit for bit;
// - every checked block's set: the budget's pages, ascending, page 0, the recent window whole, and no dropped page that
//   outscores a kept one (the host's scores); the blocks from dense_from on keep every page;
// - a selected block's rows == the softmax over the set's tokens (host fp64), as close as the dense body is to its own;
// - the later half of a call as a call of its own: the same sets and the same rows, bit for bit.
// A 299,008-token case crosses page 4,096.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/gqa.hpp"
#include "xenithium/rt/device.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;
using MK = xenithium::l0::MemKind;
constexpr int D = 128, G = 16, T = k::kQsaPage, B = k::kGqaMuseSelRows;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

struct Ctx {
  xenithium::Device &dev;
  sycl::queue &q;
  std::vector<void *> mem;
  template <class V>
  V *alloc(size_t n) {
    V *p = dev.alloc<V>(std::max<size_t>(n, 4096 / sizeof(V)), MK::Device);
    mem.push_back(p);
    return p;
  }
  template <class V>
  V *upload(const std::vector<V> &v) {
    V *p = alloc<V>(v.size());
    q.memcpy(p, v.data(), v.size() * sizeof(V)).wait();
    return p;
  }
  template <class V>
  std::vector<V> fetch(const V *p, size_t n) {
    std::vector<V> v(n);
    q.wait_and_throw();
    q.memcpy(v.data(), p, n * sizeof(V)).wait();
    return v;
  }
  void release() {
    for (void *p : mem) dev.release(p);
    mem.clear();
  }
};

struct Case {
  k::GqaShape s;
  k::GqaCache c;
  int m = 0, pos0 = 0, ldy = 0;
  std::vector<int8_t> hk, hv;  // the host copies the references read: [page][kv head][token][dim]
  std::vector<float> ks, vs, y;
  std::vector<bf16> q;
  int32_t *pos4 = nullptr;
  float *dy = nullptr;
  bf16 *dq = nullptr;
  int pages() const { return c.max_tokens / T; }
  int pages_of(int blk) const { return (pos0 + std::min(m, blk * B + B) - 1) / T + 1; }  // the pages a block's context spans
  size_t token(int pos, int kvh) const { return (static_cast<size_t>(pos / T) * s.hkv() + kvh) * T + pos % T; }
};

Case make_case(Ctx &cx, int cards, int m, int pos0, uint32_t seed) {
  Case cs;
  cs.s = k::GqaShape{6656, 32, 2, cards, 0, 1e-6f, k::QsaKv::i8};
  cs.s.head_dim = D, cs.s.gate = true, cs.s.muse = true, cs.s.qk_norm = true, cs.s.norm_weighted = false, cs.s.rot = D, cs.s.window = 0;
  cs.m = m, cs.pos0 = pos0, cs.ldy = cs.s.qkv_n();
  const int cap = (pos0 + m + T - 1) / T * T;
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  cs.c.max_tokens = cap;
  std::vector<int32_t> table(static_cast<size_t>(cap / T));
  for (size_t i = 0; i < table.size(); ++i) table[i] = static_cast<int32_t>(i);
  cs.c.pages = cx.upload(table);
  const size_t toks = static_cast<size_t>(cap) * cs.s.hkv();
  cs.hk.resize(toks * D), cs.hv.resize(toks * D), cs.ks.resize(toks), cs.vs.resize(toks);
  for (auto &v : cs.hk) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
  for (auto &v : cs.hv) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
  for (auto &v : cs.ks) v = std::fabs(nd(rng)) * 3.f / 127.f;
  for (auto &v : cs.vs) v = std::fabs(nd(rng)) * 2.f / 127.f;
  cs.c.k = cx.alloc<uint8_t>(cs.hk.size()), cs.c.v = cx.alloc<uint8_t>(cs.hv.size());
  cx.q.memcpy(cs.c.k, cs.hk.data(), cs.hk.size());
  cx.q.memcpy(cs.c.v, cs.hv.data(), cs.hv.size()).wait();
  cs.c.ks = cx.upload(cs.ks), cs.c.vs = cx.upload(cs.vs);
  cs.q.resize(static_cast<size_t>(m) * cs.s.hq() * D);
  for (auto &v : cs.q) v = bf16(nd(rng) * 0.35f);  // q.k / sqrt(128) of a few units: a spread softmax
  cs.y.resize(static_cast<size_t>(m) * cs.ldy);
  for (auto &v : cs.y) v = nd(rng);  // the body reads the gate columns alone
  cs.dq = cx.upload(cs.q), cs.dy = cx.upload(cs.y);
  std::vector<int32_t> p4(static_cast<size_t>((m + 3) / 4));
  for (size_t i = 0; i < p4.size(); ++i) p4[i] = pos0 + 4 * static_cast<int>(i);
  cs.pos4 = cx.upload(p4);
  const size_t bound = static_cast<size_t>(cs.pages()) * k::gqa_page_bound_bytes(cs.s) / 4;
  cs.c.kmin = cx.alloc<bf16>(bound), cs.c.kmax = cx.alloc<bf16>(bound);
  k::gqa_bounds_range(cx.q, cs.s, cs.c, 0, pos0 + m);
  cx.q.wait_and_throw();
  return cs;
}

// the rows from `lo` on, as a call that starts there
void attend(Ctx &cx, const Case &cs, int lo, bf16 *attn, const k::GqaPageSets *sets) {
  k::gqa_attn_fa(cx.q, cs.s, cs.m - lo, cs.c, cs.pos4 + lo / 4, cs.dy + static_cast<size_t>(lo) * cs.ldy, cs.ldy, cs.dq + static_cast<size_t>(lo) * cs.s.hq() * D,
                 attn + static_cast<size_t>(lo) * cs.s.o_k(), 0, false, 1, nullptr, sets);
}
std::vector<uint16_t> run(Ctx &cx, const Case &cs, int lo, bf16 *attn, const k::GqaPageSets *sets) {
  const size_t n = static_cast<size_t>(cs.m) * cs.s.o_k();
  cx.q.memset(attn, 0xff, n * 2).wait();
  attend(cx, cs, lo, attn, sets);
  return cx.fetch(reinterpret_cast<const uint16_t *>(attn), n);
}

struct HostSets {
  int hkv = 1;
  std::vector<int32_t> pages, counts;
  size_t unit(int blk, int kvh) const { return static_cast<size_t>(blk) * hkv + kvh; }
  std::vector<int> of(int blk, int kvh, int np) const {
    std::vector<int> v;
    const size_t u = unit(blk, kvh);
    if (counts[u] > 0) v.assign(pages.begin() + static_cast<std::ptrdiff_t>(u * k::kGqaSelMax), pages.begin() + static_cast<std::ptrdiff_t>(u * k::kGqaSelMax + counts[u]));
    else
      for (int p = 0; p < np; ++p) v.push_back(p);
    return v;
  }
};
HostSets fetch_sets(Ctx &cx, const Case &cs, const k::GqaPageSets &sets) {
  const size_t units = static_cast<size_t>((cs.m + B - 1) / B) * cs.s.hkv();
  return {cs.s.hkv(), cx.fetch(sets.pages, units * k::kGqaSelMax), cx.fetch(sets.counts, units)};
}

// one (row, q head)'s gated attention over the listed pages, fp64
std::vector<double> attend_ref(const Case &cs, int row, int h, const std::vector<int> &pages) {
  const bf16 *q = &cs.q[(static_cast<size_t>(row) * cs.s.hq() + h) * D];
  const int kvh = h / G;
  float amax = 0;
  for (int d = 0; d < D; ++d) amax = std::max(amax, std::fabs(static_cast<float>(q[d])));
  int code[D];
  for (int d = 0; d < D; ++d) code[d] = static_cast<int>(std::nearbyint(static_cast<float>(q[d]) * (127.f / amax)));
  std::vector<double> logit, o(D, 0.0);
  std::vector<size_t> at;
  for (int p : pages)
    for (int i = p * T; i < p * T + T && i <= cs.pos0 + row; ++i) {
      const size_t t = cs.token(i, kvh);
      int dot = 0;
      for (int d = 0; d < D; ++d) dot += code[d] * cs.hk[t * D + d];
      logit.push_back(static_cast<double>(dot) * (amax / 127.0) * cs.ks[t] / std::sqrt(128.0)), at.push_back(t);
    }
  const double top = *std::max_element(logit.begin(), logit.end());
  double l = 0;
  for (size_t j = 0; j < at.size(); ++j) {
    const double p = std::exp(logit[j] - top);
    l += p;
    for (int d = 0; d < D; ++d) o[static_cast<size_t>(d)] += p * cs.vs[at[j]] * cs.hv[at[j] * D + d];
  }
  const float *gate = &cs.y[static_cast<size_t>(row) * cs.ldy + cs.s.gate_off() + h * D];
  for (int d = 0; d < D; ++d) o[static_cast<size_t>(d)] /= l * (1.0 + std::exp(-static_cast<double>(gate[d])));
  return o;
}
double worst_error(const Case &cs, const std::vector<uint16_t> &attn, const HostSets &sets) {
  double worst = 0;
  for (int r = 0; r < cs.m; r += std::max(1, cs.m / 5) + 3)
    for (int h = 0; h < cs.s.hq(); h += 5) {
      const auto want = attend_ref(cs, r, h, sets.of(r / B, h / G, cs.pages_of(r / B)));
      double err = 0, mag = 0;
      for (int d = 0; d < D; ++d) {
        const float v = sycl::bit_cast<bf16>(attn[(static_cast<size_t>(r) * cs.s.hq() + h) * D + d]);
        err += (v - want[static_cast<size_t>(d)]) * (v - want[static_cast<size_t>(d)]), mag += want[static_cast<size_t>(d)] * want[static_cast<size_t>(d)];
      }
      worst = std::max(worst, std::sqrt(err / mag));
    }
  return worst;
}

void gate(Ctx &cx, int cards, int m, int pos0, k::GqaRowsSelect sel) {
  const Case cs = make_case(cx, cards, m, pos0, 4321 + m + pos0 + sel.pages);
  const int blocks = (m + B - 1) / B, hkv = cs.s.hkv(), hq = cs.s.hq();
  const std::string name = std::to_string(cards) + " card(s), " + std::to_string(m) + " rows at " + std::to_string(pos0) + ", " + std::to_string(sel.pages) + " pages, " +
                           std::to_string(sel.num) + "/" + std::to_string(sel.den) + ", " + std::to_string(sel.recent) + " recent: ";
  const auto keeps = [&](int np) { return k::gqa_select_total(sel.pages, sel.num, sel.den, sel.recent, np); };

  // ---- the bounds ----
  const size_t bound = static_cast<size_t>(cs.pages()) * hkv * D;
  const auto lo = cx.fetch(cs.c.kmin, bound), hi = cx.fetch(cs.c.kmax, bound);
  size_t wrong = 0;
  for (int p = 0; p < cs.pages(); ++p)
    for (int kvh = 0; kvh < hkv; ++kvh)
      for (int d = 0; d < D; ++d) {
        float a = INFINITY, b = -INFINITY;
        for (int i = p * T; i < p * T + T && i < pos0 + m; ++i) {
          const float v = static_cast<float>(cs.hk[cs.token(i, kvh) * D + d]) * cs.ks[cs.token(i, kvh)];
          a = std::min(a, v), b = std::max(b, v);
        }
        const size_t e = (static_cast<size_t>(p) * hkv + kvh) * D + d;
        wrong += static_cast<float>(lo[e]) != static_cast<float>(bf16(a)) || static_cast<float>(hi[e]) != static_cast<float>(bf16(b));
      }
  expect(wrong == 0, name + "the pages' key bounds == the host's");

  k::GqaPageSets sets;
  k::gqa_page_sets_bind(cs.s, m, B, cs.c.max_tokens, cx.alloc<uint8_t>(k::gqa_page_sets_bytes(cs.s, m, B, cs.c.max_tokens)), sets);
  bf16 *attn = cx.alloc<bf16>(static_cast<size_t>(m) * cs.s.o_k());
  const auto dense = run(cx, cs, 0, attn, nullptr);
  HostSets all{hkv, {}, std::vector<int32_t>(static_cast<size_t>(blocks) * hkv, 0)};
  const double dense_err = worst_error(cs, dense, all);

  // ---- every page ----
  k::GqaRowsSelect every = sel;
  every.dense_from = 0;
  k::gqa_select_rows(cx.q, cs.s, m, pos0, B, cs.c, cs.dq, every, sets);
  const HostSets kept_all = fetch_sets(cx, cs, sets);
  expect(std::count(kept_all.counts.begin(), kept_all.counts.end(), 0) == blocks * hkv, name + "dense_from 0: every block keeps every page");
  expect(run(cx, cs, 0, attn, &sets) == dense, name + "blocks that keep every page == the dense body");
  if (cs.pages() <= k::kGqaSelMax) {
    std::vector<int32_t> pg(static_cast<size_t>(blocks) * hkv * k::kGqaSelMax), ct(static_cast<size_t>(blocks) * hkv);
    for (size_t u = 0; u < ct.size(); ++u) {
      ct[u] = cs.pages_of(static_cast<int>(u) / hkv);
      for (int p = 0; p < ct[u]; ++p) pg[u * k::kGqaSelMax + static_cast<size_t>(p)] = p;
    }
    cx.q.memcpy(sets.pages, pg.data(), pg.size() * 4);
    cx.q.memcpy(sets.counts, ct.data(), ct.size() * 4).wait();
    expect(run(cx, cs, 0, attn, &sets) == dense, name + "the list of every page == the dense body");
  }

  // ---- the selection ----
  sel.dense_from = std::max(0, m - 70);
  k::gqa_select_rows(cx.q, cs.s, m, pos0, B, cs.c, cs.dq, sel, sets);
  const HostSets h = fetch_sets(cx, cs, sets);
  bool shape = true;
  double margin = 1e30;
  int checked = 0;
  std::vector<float> flo(bound), fhi(bound);
  for (size_t i = 0; i < bound; ++i) flo[i] = static_cast<float>(lo[i]), fhi[i] = static_cast<float>(hi[i]);
  for (int b = 0; b < blocks; ++b)
    for (int kvh = 0; kvh < hkv; ++kvh) {
      const int np = cs.pages_of(b), keep = keeps(np), count = h.counts[h.unit(b, kvh)];
      const bool whole = np <= keep || (b + 1) * B > sel.dense_from;
      shape = shape && count == (whole ? 0 : keep);
      if (whole || count != keep) continue;
      const auto kept = h.of(b, kvh, np);
      shape = shape && std::adjacent_find(kept.begin(), kept.end(), std::greater_equal<int>()) == kept.end() && kept[0] == 0;
      for (int i = 0; i < sel.recent; ++i) shape = shape && kept[static_cast<size_t>(keep - 1 - i)] == np - 1 - i;
      if (b % std::max(1, blocks / 4)) continue;
      ++checked;
      std::vector<float> best(static_cast<size_t>(np), -INFINITY);
      double mag = 0;
      for (int r = b * B; r < std::min(m, b * B + B); ++r)
        for (int hd = kvh * G; hd < kvh * G + G; ++hd) {
          float qf[D], up[D], down[D];  // gqa_page_score_ref's operands, built once per q
          for (int d = 0; d < D; ++d) {
            qf[d] = static_cast<float>(cs.q[(static_cast<size_t>(r) * hq + hd) * D + d]);
            up[d] = static_cast<float>(bf16(qf[d] * (qf[d] < 0.f ? 0.25f : 0.75f))), down[d] = static_cast<float>(bf16(qf[d] * (qf[d] < 0.f ? 0.75f : 0.25f)));
          }
          for (int p = 0; p < np; ++p) {
            const size_t e = (static_cast<size_t>(p) * hkv + kvh) * D;
            float a = 0;
            for (int d = 0; d < D; ++d) a += fhi[e + d] * up[d] + flo[e + d] * down[d];
            if (p == 0) shape = shape && std::fabs(a - k::gqa_page_score_ref(qf, &flo[e], &fhi[e], D)) <= 1e-4f * (1.f + std::fabs(a));
            best[static_cast<size_t>(p)] = std::max(best[static_cast<size_t>(p)], a), mag = std::max(mag, std::fabs(static_cast<double>(a)));
          }
        }
      std::vector<char> in(static_cast<size_t>(np), 0);
      for (int p : kept) in[static_cast<size_t>(p)] = 1;
      double least_kept = 1e30, most_dropped = -1e30;
      for (int p = 1; p < np - sel.recent; ++p) {
        const double v = best[static_cast<size_t>(p)];
        if (in[static_cast<size_t>(p)]) least_kept = std::min(least_kept, v);
        else most_dropped = std::max(most_dropped, v);
      }
      margin = std::min(margin, (least_kept - most_dropped) / mag);
    }
  expect(shape, name + "each block's count, order, page 0 and the whole recent window");
  char text[160];
  std::snprintf(text, sizeof text, "no dropped page outscores a kept one in %d sets (margin %.1e of the largest score)", checked, margin);
  expect(checked > 0 && margin > -1e-5, name + text);
  const auto rows = run(cx, cs, 0, attn, &sets);
  const double err = worst_error(cs, rows, h);
  std::snprintf(text, sizeof text, "rows == the softmax over the set's tokens (error %.1e; the dense body against its own %.1e)", err, dense_err);
  expect(err <= 2 * dense_err + 1e-3, name + text);
  expect(rows != dense, name + "the selection drops something");

  // ---- the later half as a call of its own ----
  const int cut = m / 2 / B * B, cut_blocks = cut / B;
  k::GqaRowsSelect later = sel;
  later.dense_from = sel.dense_from - cut;
  k::gqa_select_rows(cx.q, cs.s, m - cut, pos0 + cut, B, cs.c, cs.dq + static_cast<size_t>(cut) * hq * D, later, sets);
  const HostSets two = fetch_sets(cx, cs, sets);
  bool same = true;
  for (int b = cut_blocks; b < blocks; ++b)
    for (int kvh = 0; kvh < hkv; ++kvh) same = same && two.of(b - cut_blocks, kvh, cs.pages_of(b)) == h.of(b, kvh, cs.pages_of(b));
  const auto tail = run(cx, cs, cut, attn, &sets);
  const size_t from = static_cast<size_t>(cut) * cs.s.o_k();
  expect(same && std::equal(rows.begin() + static_cast<std::ptrdiff_t>(from), rows.end(), tail.begin() + static_cast<std::ptrdiff_t>(from)),
         name + "the later half as its own call: the same sets and bits");
  cx.release();
}
}  // namespace

int main() {
  try {
    const auto loader = xenithium::l0::Loader::open();
    if (loader.size() == 0) {
      std::printf("no device\n");
      return 1;
    }
    xenithium::Device dev = xenithium::Device::open(loader, 0);
    Ctx cx{dev, dev.compute(), {}};
    gate(cx, 2, 512, 64 * 200, {.pages = 64});
    gate(cx, 2, 509, 64 * 200 + 36, {.pages = 40, .num = 1, .den = 3, .recent = 32});  // a short last block, an unaligned start
    gate(cx, 1, 256, 64 * 160, {.pages = 48, .num = 1, .den = 2, .recent = 24});  // one card: two kv heads
    gate(cx, 2, 1024, 64 * 2000, {.pages = 1024, .num = 1, .den = 3, .recent = 256});
    gate(cx, 2, 512, 299008 - 512, {.pages = 1024, .num = 1, .den = 3, .recent = 512});
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf("\n%s (%d failure(s))\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
