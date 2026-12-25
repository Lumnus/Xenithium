// Xenithium · arch module "muse_glimmer": host-side config, tensor classification, validation,
// budget and dense plan. DEVICE / SERVE sources come with the kernel phases.
#include "xenithium/arch/muse_glimmer/arch.hpp"
#include "xenithium/arch/muse_glimmer/settings.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::arch::muse_glimmer {

using model::Component;
using model::DType;
using model::ModelConfig;
using model::TensorRole;

namespace {

std::string L(int layer, std::string_view rest) {
  return std::string(kPrefix) + "layers." + std::to_string(layer) + "." + std::string(rest);
}

bool starts(std::string_view s, std::string_view prefix) { return s.substr(0, prefix.size()) == prefix; }

class Muse final : public model::Arch {
 public:
  explicit Muse(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "muse_glimmer"; }
  std::string describe() const override {
    std::ostringstream o;
    const auto &r = c_.runtime;
    o << "Muse Glimmer 1.5 30B: dense trunk + vision tower\n"
      << "  trunk: " << r.layers << " layers, hidden " << r.hidden << ", ff " << r.inter << ", vocab " << r.vocab << "\n"
      << "  attention: " << r.q_heads << " q / " << r.kv_heads << " kv heads x " << r.head_dim
      << " (group " << r.q_heads / r.kv_heads << "), sliding window " << c_.sliding_window
      << ", full / NoPE every 4th layer\n"
      << "  norms: centered (1+w), eps " << r.rms_eps << " / " << c_.post_norm_eps
      << ", qk scale " << c_.qk_scale_factor << "\n"
      << "  head: logits x " << c_.output_multiplier << ", cap " << c_.final_logit_softcapping << "\n"
      << "  vision: " << c_.vision_layers << " blocks x " << c_.vision_hidden << ", patch " << c_.vision_patch
      << ", temporal " << c_.vision_temporal << ", merge " << c_.vision_merge << " -> " << c_.vision_out_hidden << "\n"
      << "  checkpoint: " << (c_.quantized ? "GPTQ int4 g128 symmetric" : "BF16 source (not served)");
    return o.str();
  }

  TensorRole classify(std::string_view name) const override {
    if (starts(name, "lm_head.")) return {Component::lm_head, -1, -1};
    if (starts(name, "model.vision_tower.") || starts(name, "model.vision_adapter.") ||
        starts(name, "model.vision_projection.") || starts(name, "model.perception_emb_norm."))
      return {Component::vision, -1, -1};
    const constexpr std::string_view prefix = "model.language_model.";
    if (!starts(name, prefix)) return {Component::other, -1, -1};
    name.remove_prefix(prefix.size());
    if (starts(name, "embed_tokens.")) return {Component::embedding, -1, -1};
    if (starts(name, "norm.")) return {Component::norm, -1, -1};
    if (!starts(name, "layers.")) return {Component::other, -1, -1};
    name.remove_prefix(std::string_view("layers.").size());
    const size_t dot = name.find('.');
    if (dot == std::string_view::npos) return {Component::other, -1, -1};
    int layer = 0;
    for (size_t i = 0; i < dot; ++i) {
      if (name[i] < '0' || name[i] > '9') return {Component::other, -1, -1};
      layer = layer * 10 + (name[i] - '0');
    }
    name.remove_prefix(dot + 1);
    if (starts(name, "self_attn.")) return {Component::attention, layer, -1};
    if (starts(name, "mlp.")) return {Component::dense_mlp, layer, -1};
    if (name.find("layernorm") != std::string_view::npos) return {Component::norm, layer, -1};
    return {Component::other, layer, -1};
  }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *warnings) const override {
    std::vector<std::string> bad;
    auto want = [&](const std::string &name, std::initializer_list<DType> dtypes, std::initializer_list<int64_t> shape) {
      const auto *t = ck.find(name);
      if (!t) {
        bad.push_back("missing tensor " + name);
        return;
      }
      bool dtype_ok = false;
      for (DType d : dtypes) dtype_ok |= t->dtype == d;
      if (!dtype_ok) bad.push_back(name + ": unexpected dtype " + std::string(model::dtype_name(t->dtype)));
      if (t->shape.size() != shape.size()) {
        bad.push_back(name + ": unexpected rank");
        return;
      }
      size_t i = 0;
      for (int64_t n : shape)
        if (t->shape[i++] != n) bad.push_back(name + ": unexpected shape");
    };
    if (!c_.quantized) bad.push_back("checkpoint has no quantization_config (need GPTQ int4 g128 symmetric)");
    const auto &r = c_.runtime;
    const int64_t H = r.hidden, I = r.inter, QD = static_cast<int64_t>(r.q_heads) * r.head_dim,
                  KD = static_cast<int64_t>(r.kv_heads) * r.head_dim;
    want("model.language_model.embed_tokens.weight", {DType::f16, DType::bf16}, {r.vocab, H});
    want("model.language_model.norm.weight", {DType::f16, DType::bf16}, {H});
    want("lm_head.weight", {DType::f16, DType::bf16}, {r.vocab, H});
    auto want_w4 = [&](const std::string &module, int64_t n, int64_t k) {
      want(module + ".qweight", {DType::i32}, {k / 8, n});
      want(module + ".scales", {DType::f16}, {k / 128, n});
      want(module + ".qzeros", {DType::i32}, {k / 128, n / 8});
    };
    for (int l = 0; l < r.layers; ++l) {
      for (const char *norm : {"input_layernorm.weight", "post_attention_layernorm.weight",
                               "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight"})
        want(L(l, norm), {DType::f16, DType::bf16}, {H});
      want_w4(L(l, "self_attn.q_proj"), QD, H);
      want_w4(L(l, "self_attn.k_proj"), KD, H);
      want_w4(L(l, "self_attn.v_proj"), KD, H);
      want_w4(L(l, "self_attn.o_proj"), H, QD);
      want_w4(L(l, "self_attn.gate_proj"), QD, H);  // separate per-head output gate
      want_w4(L(l, "mlp.gate_proj"), I, H);
      want_w4(L(l, "mlp.up_proj"), I, H);
      want_w4(L(l, "mlp.down_proj"), H, I);
    }
    if (c_.vision_layers) {
      want("model.vision_tower.patch_embedder.patch_embedding.weight", {DType::f16, DType::bf16},
           {c_.vision_hidden, c_.vision_temporal * c_.vision_patch * c_.vision_patch * 3});
      want("model.vision_tower.layers.0.attn.q_proj.weight", {DType::f16, DType::bf16}, {c_.vision_hidden, c_.vision_hidden});
      want("model.vision_adapter.fc1.weight", {DType::f16, DType::bf16}, {c_.projector_hidden, c_.vision_out_hidden});
      want("model.vision_adapter.fc2.weight", {DType::f16, DType::bf16}, {c_.projector_hidden, c_.projector_hidden});
      want("model.vision_projection.weight", {DType::f16, DType::bf16}, {r.hidden, c_.projector_hidden});
    }
    if (warnings)
      for (const auto &t : ck.tensors())
        if (classify(t.name).comp == Component::other) warnings->push_back("unclassified tensor " + t.name);
    return bad;
  }

  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    const auto &r = c_.runtime;
    const int64_t group = c_.w_group ? c_.w_group : 128;  // the BF16 source has no quantization_config yet
    // kv heads split over the cards, or (four cards, 2 kv heads) each held whole by the pair of cards whose q heads read it
    const bool kv_split = p.cards >= 1 && r.kv_heads % p.cards == 0, kv_shared = p.cards > r.kv_heads && p.cards % r.kv_heads == 0;
    if (p.cards < 1 || r.q_heads % p.cards || !(kv_split || kv_shared) || r.vocab % (16 * p.cards) ||
        r.inter % (static_cast<int64_t>(p.cards) * group))
      throw std::runtime_error("muse_glimmer budget: head / vocab / intermediate counts do not split over " +
                               std::to_string(p.cards) + " cards");
    if (p.dense_bytes != 1 && p.dense_bytes != 2) throw std::runtime_error("dense_bytes must be 1 or 2");
    if (p.kv_bytes != 1 && p.kv_bytes != 2) throw std::runtime_error("kv_bytes must be 1 or 2");
    model::Budget b;
    const double weights = static_cast<double>(ck.payload_bytes()) / p.cards;  // payload is already the whole checkpoint
    const int64_t kv_tokens = p.kv_tokens ? p.kv_tokens : p.context * p.seqs;
    const double kv_card = kv_split ? static_cast<double>(r.kv_heads) / p.cards : 1.0;  // kv heads on one card
    const double per_layer_token = 2.0 * kv_card * r.head_dim * p.kv_bytes + (p.kv_bytes == 1 ? 2.0 * kv_card * 4 : 0.0);
    int sliding_layers = 0;
    for (int l = 0; l < r.layers; ++l)
      if (c_.sliding[static_cast<size_t>(l)]) ++sliding_layers;
    const int full_layers = r.layers - sliding_layers;
    const double per_token_full = per_layer_token * full_layers;
    const double per_token_slide = per_layer_token * sliding_layers;
    const int64_t window = std::min<int64_t>(kv_tokens, c_.sliding_window);
    const double kv_resident = per_token_full * kv_tokens + per_token_slide * window;
    b.kv_bytes_per_token = per_token_full + per_token_slide;
    b.rows.push_back({"dense weights", weights, weights,
                      "every dense Linear is read each step (TP over the cards)"});
    b.rows.push_back({"KV cache", kv_resident, kv_resident,
                      "13 full-attention pool + 39 sliding rings of 2048; dense attention reads every held token"});
    b.notes.push_back("int4 g128 symmetric GPTQ weights; vision tower resident on card 0 / last card");
    b.notes.push_back("sliding-window rings are separate from the full-attention pool (phase 3)");
    double resident = 0, step = 0;
    for (const auto &row : b.rows) {
      resident += row.resident_bytes;
      step += row.step_bytes;
    }
    b.resident_non_expert = resident;
    b.floor_ms = step / (p.bandwidth_gbs * 1e9) * 1e3;
    return b;
  }

  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    using S = model::DenseSpec;
    std::vector<S> out;
    const S::Store mat = p.dense_bytes == 1 ? S::Store::i8 : S::Store::bf16;
    auto add = [&](std::string name, S::Split split, S::Store store, Component comp, int layer) {
      if (!ck.find(name)) throw std::runtime_error("muse_glimmer dense plan: missing " + name);
      S sp;
      sp.name = std::move(name);
      sp.split = split;
      sp.store = store;
      sp.w4_layout = S::W4Layout::gptq;
      sp.w4_group = c_.w_group ? c_.w_group : 128;
      sp.comp = comp;
      sp.layer = layer;
      out.push_back(std::move(sp));
    };
    auto append = [&](std::vector<std::string> names) {
      for (const auto &n : names)
        if (!ck.find(n)) throw std::runtime_error("muse_glimmer dense plan: missing " + n);
      out.back().append = std::move(names);
    };
    add("model.language_model.embed_tokens.weight", S::Split::host, S::Store::raw, Component::embedding, -1);
    add("lm_head.weight", S::Split::rows, mat, Component::lm_head, -1);
    add("model.language_model.norm.weight", S::Split::replicate, S::Store::raw, Component::norm, -1);
    for (int l = 0; l < c_.runtime.layers; ++l) {
      for (const char *norm : {"input_layernorm.weight", "post_attention_layernorm.weight",
                               "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight"})
        add(L(l, norm), S::Split::replicate, S::Store::raw, Component::norm, l);
      // The kernels read one W4 matrix per attention layer: q | k | v | gate rows. Append k / v / gate to
      // q_proj (as qwen35 appends k / v) so the separate gate_proj needs no second GEMM or scratch area.
      add(L(l, "self_attn.q_proj.qweight"), S::Split::rows, S::Store::w4, Component::attention, l);
      append({L(l, "self_attn.k_proj.qweight"), L(l, "self_attn.v_proj.qweight"), L(l, "self_attn.gate_proj.qweight")});
      // on more cards than kv heads (TP4) k and v go by kv head (cards 2h, 2h + 1: kv head h whole), the gate as q: the
      // card's q heads
      out.back().append_heads_each = {c_.runtime.kv_heads, c_.runtime.kv_heads, 0};
      add(L(l, "self_attn.o_proj.qweight"), S::Split::cols, S::Store::w4, Component::attention, l);
      add(L(l, "mlp.gate_proj.qweight"), S::Split::rows, S::Store::w4, Component::dense_mlp, l);
      append({L(l, "mlp.up_proj.qweight")});
      add(L(l, "mlp.down_proj.qweight"), S::Split::cols, S::Store::w4, Component::dense_mlp, l);
    }
    return out;
  }

 private:
  Config c_;
};

}  // namespace

model::ArchEntry entry() {
  return {
      "muse_glimmer",
      "Muse Glimmer 1.5 30B: dense trunk with sliding / full NoPE attention and a 50-block vision tower, GPTQ int4 g128 sym",
      "Muse Glimmer 1.5 30B (multimodal)",
      "muse_glimmer",
      [](const ModelConfig &mc) {
        if (mc.model_type() == "muse_glimmer") return true;
        for (const auto &a : mc.architectures())
          if (a == "MuseGlimmerForConditionalGeneration") return true;
        return false;
      },
      [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<Muse>(Config::parse(mc)); },
      settings_profile,
      "dense 30B + vision, DFlash 2 drafter",
  };
}

}  // namespace xenithium::arch::muse_glimmer
