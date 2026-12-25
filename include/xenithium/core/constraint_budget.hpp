// A bound on the time a request's output constraint (its grammar's matching) may take, and a probe of that time.
//
// The engine asks a request's constraint for its mask on the step's threads, beside the other requests', and a step ends
// only when every request's masks are made: one grammar whose masks take long (a client's regex of thousands of
// alternatives compiles in under a second, then costs hundreds of ms per mask) slows every request in the batch with
// it. Compiling a client's grammar is bounded elsewhere (server/grammar_checker.hpp); this bounds what matching it costs.
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

#include "xenithium/core/engine.hpp"

namespace xenithium::core {

struct MatchBudget {
  // The most matching time per generated token, over the request so far (masks, accepts, copies for the drafts' rows);
  // 0 = no bound.
  std::chrono::microseconds per_token{0};
  // Time a request may spend before the bound applies: a grammar's first masks fill its caches and can each cost a few
  // decode steps, so a grammar that is fast afterwards is not cut at its start.
  std::chrono::microseconds allowance{std::chrono::seconds(1)};
  [[nodiscard]] bool on() const { return per_token.count() > 0; }
};

// `inner` with every call into it timed against `budget`. Its copies (clone, for the drafts' rows) charge the same
// account; each token this handle accepts while `inner` constrains (the request's emitted tokens: the engine walks drafts
// on copies; not those before the constraint starts) adds per_token to what may be spent. Past allowance + per_token x tokens it stops constraining: failed(), failure() naming
// the time, the tokens and the bound, and the inner constraint is never called again. `inner` itself when the budget is
// off.
[[nodiscard]] std::unique_ptr<TokenConstraint> budget_constraint(std::unique_ptr<TokenConstraint> inner, MatchBudget budget);

// The message failure() gives past the bound (exposed for the tests and the grammar check's refusal).
[[nodiscard]] std::string match_over_message(std::chrono::microseconds spent, int64_t tokens, MatchBudget budget);

// A constraint's matching cost before a request uses it: one mask per step of a walk from the start state, each step
// accepting the middle one of the allowed tokens (a fixed path into the grammar, away from the vocabulary's ends where
// special and end-of-text tokens sit), until `steps` masks, the walk's end (no mask, nothing allowed, a failed state),
// or `stop_after` of walking. vocab: the masks' length in tokens.
struct MatchProbe {
  // The second slowest mask (the only one, when one was taken; 0 for none): a large alternation is slow only until the
  // text settles on a few branches, which a median over the walk hides, while one slow mask alone may be a one-off.
  std::chrono::microseconds sustained_mask{0};
  int masks = 0;
};
[[nodiscard]] MatchProbe probe_match(const ConstraintSpec &spec, int64_t vocab, int steps, std::chrono::milliseconds stop_after);

}  // namespace xenithium::core
