// Compiles grammars for the server, one after the other, in a process the server can kill (server/grammar_checker.hpp).
//   xenithium-grammar-check --model DIR --vocab N --eos ID,ID --markup ID,ID
// stdin: "KIND BYTES\n" and that many bytes of source; stdout: "ready" once set up, then one JSON line per source,
// {"ok":true,"mask_us":N} (N: what its slow masks take, core::MatchProbe::sustained_mask; absent when no mask was taken) or
// {"ok":false,"err":"..."}. Ends when stdin does.
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/core/constraint_budget.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/text/xgrammar_constraint.hpp"
#include "xenithium/util/json.hpp"

namespace {

using namespace xenithium;

std::vector<int32_t> ids_of(const std::string &list) {
  std::vector<int32_t> ids;
  std::stringstream ss(list);
  for (std::string x; std::getline(ss, x, ',');)
    if (int32_t id = 0; std::from_chars(x.data(), x.data() + x.size(), id).ec == std::errc{}) ids.push_back(id);
  return ids;
}

std::optional<text::XgrammarKind> kind_of(std::string_view name) {
  using K = text::XgrammarKind;
  for (const K k : {K::regex, K::grammar, K::structural_tag, K::json_schema})
    if (name == text::xgrammar_kind_name(k)) return k;
  return std::nullopt;
}

// The masks the matching probe times (core::probe_match): 8 reach past the start of the grammar's alternatives,
// and the walk stops after 2 s, well inside the server's compile limit (GrammarChecker::Limits::compile, 5 s).
constexpr int kProbeMasks = 8;
constexpr std::chrono::milliseconds kProbeWalk{2000};

std::string answer(const text::XgrammarVocab &vocab, int64_t vocab_size, const std::string &kind, const std::string &source) {
  std::string err;
  const auto k = kind_of(kind);
  const auto spec = k ? text::compile_xgrammar_constraint(vocab, *k, source, -1, err) : nullptr;
  if (!k) err = "unknown kind " + kind;
  if (err.find("bad_alloc") != std::string::npos) err = "needs more memory than a grammar may take";
  json::Value v = json::Value::object();
  v.set("ok", json::Value::boolean(spec != nullptr));
  if (spec) {
    const core::MatchProbe p = core::probe_match(*spec, vocab_size, kProbeMasks, kProbeWalk);
    if (p.masks > 0) v.set("mask_us", json::Value::integer(p.sustained_mask.count()));
  } else {
    v.set("err", json::Value::string(err));
  }
  return json::dump(v);
}

}  // namespace

int main(int argc, char **argv) {
  std::string model, eos, markup;
  int64_t vocab_size = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string_view key = argv[i];
    const std::string value = argv[i + 1];
    if (key == "--model") model = value;
    else if (key == "--eos") eos = value;
    else if (key == "--markup") markup = value;
    else if (key == "--vocab") std::from_chars(value.data(), value.data() + value.size(), vocab_size);
  }
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(model, err)) return std::cout << "tokenizer: " << err << std::endl, 1;
  const int64_t model_vocab = vocab_size > 0 ? vocab_size : tok.vocab_size();
  const auto vocab = text::XgrammarVocab::build(tok, model_vocab, ids_of(eos), ids_of(markup), err);
  if (!vocab) return std::cout << err << std::endl, 1;
  std::cout << "ready" << std::endl;
  std::string kind, source;
  for (size_t bytes = 0; std::cin >> kind >> bytes && std::cin.get() == '\n';) {
    source.resize(bytes);
    if (!std::cin.read(source.data(), static_cast<std::streamsize>(bytes))) return 1;
    std::cout << answer(*vocab, model_vocab, kind, source) << std::endl;
  }
  return 0;
}
