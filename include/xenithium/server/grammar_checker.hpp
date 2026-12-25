// Xenithium · a client's grammar compiled in a process of its own before the server compiles it. xgrammar cannot stop a
// compile, and a short pattern can take minutes or all the host's memory: here it costs a child process that is killed
// at a time limit and cannot allocate past a memory limit. Only a source that passed is compiled in the server, so that
// compile is bounded by the same work. The child (tools/grammar_check) sets its tokenizer up once and serves one
// source after the other; after a kill the next check starts a new one.
#pragma once

#include <sys/types.h>

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace xenithium::server {

class GrammarChecker {
 public:
  struct Limits {
    std::chrono::milliseconds compile{5000};
    std::chrono::milliseconds start{60000};     // the child's tokenizer setup
    uint64_t memory_bytes = uint64_t{4} << 30;  // the child's address space
    // After the compile the child times a few masks of the grammar (core::probe_match, within `compile`); slow masks
    // past this refuses the source, as the engine would cut a request that matches it (core::MatchBudget). 0 = not checked.
    std::chrono::milliseconds mask{0};
  };
  enum class Outcome : uint8_t {
    ok,
    refused,      // the source does not compile, or not within the limits: the same source fails again
    unavailable,  // the child cannot start: says nothing about the source
  };
  struct Verdict {
    Outcome outcome = Outcome::unavailable;
    std::string err;
  };

  // command: the child's program (a path) and its arguments.
  GrammarChecker(std::vector<std::string> command, Limits limits) : command_(std::move(command)), limits_(limits) {}
  ~GrammarChecker() { stop(); }
  GrammarChecker(const GrammarChecker &) = delete;
  GrammarChecker &operator=(const GrammarChecker &) = delete;

  // kind: text::xgrammar_kind_name. One check at a time (a second caller waits).
  Verdict check(const std::string &kind, const std::string &source);

 private:
  using Clock = std::chrono::steady_clock;
  enum class Io : uint8_t { done, timeout, closed };

  bool start(std::string &err);  // the child is up and has said it is ready
  void stop();
  Io send(const std::string &bytes, Clock::time_point until) const;
  Io read_line(std::string &line, Clock::time_point until) const;

  const std::vector<std::string> command_;
  const Limits limits_;
  std::mutex mu_;
  pid_t pid_ = -1;
  int fd_ = -1;  // a socket: the child's stdin and stdout
};

}  // namespace xenithium::server
