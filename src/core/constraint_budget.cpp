#include "xenithium/core/constraint_budget.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace xenithium::core {

namespace {

using Clock = std::chrono::steady_clock;
using std::chrono::duration_cast;
using std::chrono::microseconds;

// What a request's constraint and its copies have spent. Atomic: the engine uses one request's handles from one thread
// at a time, but not always the same thread.
struct MatchAccount {
  explicit MatchAccount(MatchBudget b) : budget(b) {}
  const MatchBudget budget;
  std::atomic<int64_t> spent_us{0};
  std::atomic<int64_t> tokens{0};
  std::atomic<bool> over{false};
};

class BudgetedConstraint final : public TokenConstraint {
 public:
  // emits: this handle accepts the request's emitted tokens (the one the engine keeps), not a copy along the drafts
  BudgetedConstraint(std::unique_ptr<TokenConstraint> inner, std::shared_ptr<MatchAccount> account, bool emits)
      : inner_(std::move(inner)), account_(std::move(account)), emits_(emits) {}

  const uint64_t *allowed() override {
    if (over()) return nullptr;
    return timed([&] { return inner_->allowed(); });
  }

  void accept(int32_t token) override {
    if (over()) return;
    // A token earns its share only under the constraint: the reasoning before a thinking chat's </think> would otherwise
    // bank seconds for a slow grammar after it. Counted before the charge, so this token's share is in the bound.
    if (emits_ && inner_->waiting_for() < 0) account_->tokens.fetch_add(1, std::memory_order_relaxed);
    timed([&] { inner_->accept(token); });
  }

  // past the bound nothing is constrained: any token is accepted, as with no mask
  bool try_accept(int32_t token) override {
    if (over()) return true;
    return timed([&] { return inner_->try_accept(token); });
  }

  int32_t waiting_for() const override { return over() ? -1 : inner_->waiting_for(); }
  bool starts_at(int32_t token) const override { return !over() && inner_->starts_at(token); }
  bool failed() const override { return over() || inner_->failed(); }

  std::string failure() const override {
    if (!over()) return inner_->failure();
    return match_over_message(microseconds(account_->spent_us.load()), account_->tokens.load(), account_->budget);
  }

  void forced(std::vector<int32_t> &out, int max) override {
    out.clear();
    if (!over()) timed([&] { inner_->forced(out, max); });
  }

  std::unique_ptr<TokenConstraint> clone() const override {
    if (over()) return nullptr;  // (the engine then selects the rows after without masks)
    std::unique_ptr<TokenConstraint> c = timed([&] { return inner_->clone(); });
    if (!c) return nullptr;
    return std::make_unique<BudgetedConstraint>(std::move(c), account_, false);
  }

 private:
  [[nodiscard]] bool over() const { return account_->over.load(std::memory_order_relaxed); }

  // f(), its time charged to the account
  template <class F>
  std::invoke_result_t<F> timed(F &&f) const {
    const auto t0 = Clock::now();
    if constexpr (std::is_void_v<std::invoke_result_t<F>>) {
      f();
      charge(t0);
    } else {
      auto r = f();
      charge(t0);
      return r;
    }
  }

  void charge(Clock::time_point t0) const {
    MatchAccount &a = *account_;
    const int64_t us = duration_cast<microseconds>(Clock::now() - t0).count();
    const int64_t spent = a.spent_us.fetch_add(us, std::memory_order_relaxed) + us;
    const int64_t may = a.budget.allowance.count() + a.budget.per_token.count() * a.tokens.load(std::memory_order_relaxed);
    if (spent > may) a.over.store(true, std::memory_order_relaxed);
  }

  std::unique_ptr<TokenConstraint> inner_;
  std::shared_ptr<MatchAccount> account_;
  bool emits_ = false;
};

// The middle one of the tokens mask m allows (m: `words` 64-bit words); none for no mask or nothing allowed.
std::optional<int32_t> middle_allowed(const uint64_t *m, size_t words) {
  if (!m) return std::nullopt;
  int64_t count = 0;
  for (size_t w = 0; w < words; ++w) count += std::popcount(m[w]);
  if (count == 0) return std::nullopt;
  int64_t skip = count / 2;
  for (size_t w = 0; w < words; ++w) {
    const int64_t n = std::popcount(m[w]);
    if (skip >= n) {
      skip -= n;
      continue;
    }
    uint64_t bits = m[w];
    for (; skip > 0; --skip) bits &= bits - 1;  // drop the lowest set bits
    return static_cast<int32_t>(w * 64 + static_cast<size_t>(std::countr_zero(bits)));
  }
  return std::nullopt;
}

}  // namespace

std::unique_ptr<TokenConstraint> budget_constraint(std::unique_ptr<TokenConstraint> inner, MatchBudget budget) {
  if (!inner || !budget.on()) return inner;
  return std::make_unique<BudgetedConstraint>(std::move(inner), std::make_shared<MatchAccount>(budget), true);
}

std::string match_over_message(microseconds spent, int64_t tokens, MatchBudget budget) {
  const auto ms = [](microseconds us) { return std::to_string(us.count() / 1000); };
  return "matching the requested format took " + ms(spent) + " ms for " + std::to_string(tokens) + " tokens, more than this server allows (" +
         ms(budget.allowance) + " ms + " + ms(budget.per_token) + " ms per token, XEN_GRAMMAR_MATCH_MS); a simpler pattern or grammar matches faster";
}

MatchProbe probe_match(const ConstraintSpec &spec, int64_t vocab, int steps, std::chrono::milliseconds stop_after) {
  const size_t words = static_cast<size_t>((std::max<int64_t>(vocab, 0) + 63) / 64);
  const auto start = Clock::now();
  std::unique_ptr<TokenConstraint> c = spec.start();
  std::vector<int64_t> us;
  while (c && static_cast<int>(us.size()) < steps && Clock::now() - start < stop_after) {
    const auto t0 = Clock::now();
    const uint64_t *mask = c->allowed();
    us.push_back(duration_cast<microseconds>(Clock::now() - t0).count());
    const std::optional<int32_t> next = middle_allowed(mask, words);
    if (!next || c->failed()) break;
    c->accept(*next);
    if (c->failed()) break;
  }
  MatchProbe p;
  p.masks = static_cast<int>(us.size());
  if (us.empty()) return p;
  const auto second = us.begin() + (us.size() > 1 ? 1 : 0);
  std::nth_element(us.begin(), second, us.end(), std::greater<>{});
  p.sustained_mask = microseconds(*second);
  return p;
}

}  // namespace xenithium::core
