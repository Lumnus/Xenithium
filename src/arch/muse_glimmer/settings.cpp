// Xenithium · the muse_glimmer arch's settings profile. The dense qwen35 runtime with the Muse head
// and vision tower, plus a DFlash 2 block drafter (no MTP layer).
#include "xenithium/arch/muse_glimmer/settings.hpp"

#include <algorithm>

#include "xenithium/arch/qwen35/settings.hpp"

namespace xenithium::arch::muse_glimmer {

namespace st = settings;

st::Profile settings_profile(const model::ModelConfig *) {
  st::Profile p = qwen35::runtime_profile({.arch = "muse_glimmer", .drafts = true});
  using C = st::Capability;
  p.has = {C::dense_runtime_cards, C::lm_head_formats, C::dense_step, C::gqa_prefill, C::adapters, C::yarn, C::vision,
           C::block_drafter, C::drafter_switch, C::segment_rows, C::draft_scheduling, C::draft_trees, C::decode_numerics,
           C::int4_prefill_gemm, C::int4_prefill_numerics, C::onednn_prefill, C::resume_align};
  p.reads.push_back("XEN_DRAFTER_INT4");  // the DFlash matrices run int4 on the W4A16 decode GEMMs
  qwen35::refuse_dense27_features(p);
  // 32-row steps hold 16 streams, as on the 27B (llama and flint stop at 8: their steps hold 8 rows)
  std::erase_if(p.narrow, [](const auto &n) { return n.key == "XEN_SLOTS"; });
  p.narrow.push_back({.key = "XEN_SLOTS", .lo = 1, .hi = 16});
  // the decode attention numerics run on Muse's own group-16 head_dim 128 decode kernel (gqa.cpp attn_seg128)
  std::erase_if(p.refuses_unread, [](const st::Unread &r) { return r.key == "XEN_DECODE_ATTN"; });
  // the W4A8 prefill GEMMs (oneDNN, wide or every matrix) are shape-generic: Muse's projections are aligned too
  std::erase_if(p.refuses_unread, [](const st::Unread &r) { return r.key == "XEN_PREFILL_GEMM"; });
  const st::Rule own[] = {
      {.id = "drafter.needs-block-drafter", .keys = {"XEN_DRAFTER"}, .when = st::set("XEN_DRAFTER_MODEL"),
       .why = "muse_glimmer has no MTP layer: needs a DFlash drafter (XEN_DRAFTER_MODEL)"},
      {.id = "mtp-depth.no-mtp-layer", .keys = {"XEN_MTP_DEPTH"}, .when = st::never(), .why = "no MTP layer"},
  };
  p.rules.insert(p.rules.begin(), std::begin(own), std::end(own));
  return p;
}

}  // namespace xenithium::arch::muse_glimmer
