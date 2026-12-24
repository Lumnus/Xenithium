// Host gate of muse_glimmer's page budget for page-selected prefill (no device): how many pages a row block keeps at every depth up to
// 1,048,576 tokens, the setting's text, and what the page sets take at a 524,288-token context.
#include <cstdio>
#include <string>
#include <utility>

#include "xenithium/kernels/attention/gqa.hpp"
#include "xenithium/serve/options.hpp"

namespace k = xenithium::kernels;

static_assert(k::gqa_select_budget(1024, 0, 1, 8192) == 1024);
static_assert(k::gqa_select_budget(1024, 1, 3, 3072) == 1024 && k::gqa_select_budget(1024, 1, 3, 3073) == 1025);
static_assert(k::gqa_select_total(1024, 1, 3, 512, 1520) == 1520);  // the depth selection starts at: 97,280 tokens
static_assert(k::gqa_select_total(1024, 1, 3, 512, 8192) == 2731 + 496);  // a full 524,288-token context, under the most a set holds
static_assert(k::gqa_select_total(1024, 1, 1, 512, 16384) == k::kGqaSelMax);
static_assert(k::gqa_select_total(1024, 1, 1, 16, 4096) == 4096);  // a share of 1 keeps every page there is, up to the most a set holds
static_assert(k::gqa_select_total(700, 0, 1, k::kGqaSelLocal, 9000) == 700);  // no growth, no window: the count alone (the decode's, the 27B's)

namespace {
int g_fail = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  g_fail += !ok;
}
}  // namespace

int main() {
  bool ok = true, room = true;
  for (const auto &[num, den] : {std::pair{0, 1}, std::pair{1, 3}, std::pair{3, 8}, std::pair{1, 2}, std::pair{1, 1}})
    for (const int recent : {16, 256, 512, 2048})
      for (int np = 1, last = 0, dropped = 0; np <= 16384; ++np) {
        const int n = k::gqa_select_total(1024, num, den, recent, np);
        const int share = (np * num + den - 1) / den, want = (share > 1024 ? share : 1024) + recent - 16;
        ok = ok && n >= last && n == (want < k::kGqaSelMax ? want : k::kGqaSelMax);
        room = room && n >= k::kGqaSelSink + recent + 1 && (np - n > 0 ? np - n : 0) >= dropped;  // the first page, the window and at least one more; what is dropped never shrinks
        last = n, dropped = np - n > 0 ? np - n : 0;
      }
  expect(ok, "the budget: the count or the share, whichever is more, the recent window on top, at most kGqaSelMax, never less deeper in");
  expect(room, "every selection holds the first page, the whole recent window and chosen pages");

  using xenithium::serve::parse_page_share;
  int a = 7, b = 7;
  expect(parse_page_share("1/3", a, b) && a == 1 && b == 3 && parse_page_share("4096/4096", a, b) && a == 4096 && parse_page_share("0", a, b) && a == 0 && b == 1,
         "XEN_PREFILL_SELECT_GROW reads 1/3, 4096/4096 and 0");
  for (const char *bad : {"", "1", "/3", "1/", "0/3", "4/3", "1/5000", "-1/3", "0.33", "1/3x", " 1/3", "1/3/4"})
    expect(!parse_page_share(bad, a, b), std::string("XEN_PREFILL_SELECT_GROW refuses \"") + bad + "\"");

  k::GqaShape s;
  s.hidden = 6656, s.q_heads = 32, s.kv_heads = 2, s.head_dim = 128, s.cards = 2, s.muse = true, s.kv = k::QsaKv::i8;
  k::GqaPageSets at;
  const size_t sets = k::gqa_page_sets_bytes(s, 4096, k::kGqaMuseSelRows, 524288, &at);
  expect(at.key_stride == 8192 && at.blocks == 512 && sets == size_t{512} * (8192 + k::kGqaSelMax + 1) * 4, "the page sets of 4,096-row calls over 524,288 tokens: " + std::to_string(sets >> 20) + " MiB per card");
  expect(k::gqa_page_bound_bytes(s) == 512, "a page's key bounds: 512 bytes per card and full layer (8 per token)");
  std::printf("\n%s (%d failure(s))\n", g_fail ? "FAILED" : "OK", g_fail);
  return g_fail ? 1 : 0;
}
