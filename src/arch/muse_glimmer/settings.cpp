// Xenithium · the muse_glimmer arch's settings profile. The dense qwen35 runtime with the Muse head
// and vision tower, plus a DFlash 2 block drafter (no MTP layer).
#include "xenithium/arch/muse_glimmer/settings.hpp"

#include <algorithm>

#include "xenithium/arch/qwen35/settings.hpp"
#include "xenithium/serve/options.hpp"

namespace xenithium::arch::muse_glimmer {

namespace st = settings;

namespace {
st::Condition selects() { return st::none_of({st::empty("XEN_PREFILL_SELECT"), st::is("XEN_PREFILL_SELECT", "0")}); }
bool bad_share(const st::View &v) {
  int num = 0, den = 1;
  return !serve::parse_page_share(v.get("XEN_PREFILL_SELECT_GROW"), num, den);
}
bool muse_select_tp4(const st::View &v) {
  const std::string_view sel = v.get("XEN_PREFILL_SELECT");
  return !sel.empty() && sel != "0" && v.get("XEN_TP") == "4";
}
}  // namespace

st::Profile settings_profile(const model::ModelConfig *) {
  st::Profile p = qwen35::runtime_profile({.arch = "muse_glimmer", .drafts = true});
  using C = st::Capability;
  p.has = {C::dense_runtime_cards, C::lm_head_formats, C::two_stage_head, C::dense_step, C::gqa_prefill, C::adapters, C::yarn,
           C::vision, C::block_drafter, C::drafter_switch, C::segment_rows, C::draft_scheduling, C::draft_trees,
           C::decode_numerics, C::int4_prefill_gemm, C::int4_prefill_numerics, C::onednn_prefill, C::resume_align};
  for (const auto *k : {"XEN_PREFILL_SELECT", "XEN_PREFILL_SELECT_GROW", "XEN_PREFILL_SELECT_RECENT"}) p.reads.push_back(k);
  p.reads.push_back("XEN_DRAFTER_INT4");  // the DFlash matrices run int4 on the W4A16 decode GEMMs
  qwen35::refuse_dense27_features(p);
  // one, two or four cards (TP4: each pair of cards holds one of the 2 kv heads whole)
  std::erase_if(p.narrow, [](const auto &n) { return n.key == "XEN_TP"; });
  // four cards replay the decode step graphs unless XEN_STEP_GRAPHS is 0 (qwen35 Model::step_graphs_wanted): their cap
  // and room apply there with it unset too
  for (st::Rule &r : p.rules)
    if (r.id == "step-graphs.needs-switch") {
      r.when = st::any_of({st::is("XEN_STEP_GRAPHS", "1"), st::is("XEN_GRAPHS", "0"), st::all_of({st::empty("XEN_STEP_GRAPHS"), st::is("XEN_TP", "4")})});
      r.why = "needs XEN_STEP_GRAPHS 1 (four cards: unless 0)";
    }
  // 32-row steps hold 16 streams, as on the 27B (llama and flint stop at 8: their steps hold 8 rows)
  std::erase_if(p.narrow, [](const auto &n) { return n.key == "XEN_SLOTS"; });
  p.narrow.push_back({.key = "XEN_SLOTS", .lo = 1, .hi = 16});
  // the decode attention numerics run on Muse's own group-16 head_dim 128 decode kernel (gqa.cpp attn_seg128)
  std::erase_if(p.refuses_unread, [](const st::Unread &r) { return r.key == "XEN_DECODE_ATTN"; });
  // the int8 wire is shape-generic (the pair sums group 32 columns; hidden 6656 is a multiple)
  std::erase_if(p.narrow, [](const st::Narrow &n) { return n.key == "XEN_WIRE"; });
  // the W4A8 prefill GEMMs (oneDNN, wide or every matrix) are shape-generic: Muse's projections are aligned too
  std::erase_if(p.refuses_unread, [](const st::Unread &r) { return r.key == "XEN_PREFILL_GEMM"; });
  // page-selected prefill (opt-in): the full layers' prefill attention on the int8-fast numerics; the decode reads every page
  std::erase_if(p.refuses_unread, [](const st::Unread &r) { return r.key == "XEN_PREFILL_SELECT"; });
  const st::Rule own[] = {
      {.id = "drafter.needs-block-drafter", .keys = {"XEN_DRAFTER"}, .when = st::set("XEN_DRAFTER_MODEL"),
       .why = "muse_glimmer has no MTP layer: needs a DFlash drafter (XEN_DRAFTER_MODEL)"},
      {.id = "mtp-depth.no-mtp-layer", .keys = {"XEN_MTP_DEPTH"}, .when = st::never(), .why = "no MTP layer"},
      {.id = "page-select.muse-tp4", .kind = st::RuleKind::refuses, .keys = {"XEN_PREFILL_SELECT", "XEN_TP"}, .custom = muse_select_tp4,
       .why = "page-selected prefill on Muse is built for two cards (group 16 per card); four cards read every page"},
      {.id = "page-select.growth-needs-select", .keys = {"XEN_PREFILL_SELECT_GROW", "XEN_PREFILL_SELECT_RECENT"}, .when = selects(),
       .why = "needs the long-prompt page selection (XEN_PREFILL_SELECT)"},
      {.id = "page-select.growth-share", .kind = st::RuleKind::refuses, .keys = {"XEN_PREFILL_SELECT_GROW"}, .custom = bad_share,
       .why = "a share A/B of the pages (0 < A <= B <= 4096), or 0"},
      {.id = "page-select.int8-fast", .kind = st::RuleKind::refuses, .keys = {"XEN_PREFILL_SELECT", "XEN_KV", "XEN_PREFILL_ATTN"},
       .when = st::all_of({selects(), st::any_of({st::is("XEN_KV", "bf16"), st::none_of({st::is("XEN_PREFILL_ATTN", "auto"), st::is("XEN_PREFILL_ATTN", "int8-fast")})})}),
       .why = "muse_glimmer's page-selected prefill runs on the int8 KV with XEN_PREFILL_ATTN auto or int8-fast"},
  };
  p.rules.insert(p.rules.begin(), std::begin(own), std::end(own));
  return p;
}

}  // namespace xenithium::arch::muse_glimmer
