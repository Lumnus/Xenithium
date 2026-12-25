#include "xenithium/server/grammar_checker.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstring>

#include "xenithium/util/env.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::server {

namespace {

constexpr size_t kMaxLine = 1 << 16;  // an answer: a verdict and one error message

using Outcome = GrammarChecker::Outcome;
using Verdict = GrammarChecker::Verdict;

// The child's answer, {"ok":true,"mask_us":N} or {"ok":false,"err":"..."}: a compiled source whose slow masks
// (core::probe_match) are past mask_limit is refused as well. An answer without mask_us (no mask taken) passes.
Verdict verdict_of(const json::Value &answer, std::chrono::milliseconds mask_limit) {
  const json::Value *ok = answer.get("ok");
  if (!ok || !ok->is_bool() || !ok->b) {
    const std::string *err = answer.get_string("err");
    return {Outcome::refused, err ? *err : std::string("invalid")};
  }
  const json::Value *us = answer.get("mask_us");
  const auto mask = std::chrono::microseconds(us && us->is_int() && us->num > 0 ? static_cast<int64_t>(us->num) : 0);
  if (mask_limit.count() > 0 && mask > mask_limit)
    return {Outcome::refused, "matching it takes " + std::to_string(mask.count() / 1000) + " ms per token, more than this server allows (" +
                                  std::to_string(mask_limit.count()) + " ms, XEN_GRAMMAR_MATCH_MS); a simpler pattern or grammar matches faster"};
  return {Outcome::ok, {}};
}

// What the child needs to load its libraries; the server's own environment may hold tokens.
std::vector<std::string> child_environment() {
  std::vector<std::string> env;
  for (const char *k : {"PATH", "LD_LIBRARY_PATH"})
    if (const auto v = util::env_text(k)) env.push_back(std::string(k) + "=" + std::string(*v));
  return env;
}

std::vector<char *> pointers(const std::vector<std::string> &v) {
  std::vector<char *> p;
  for (const auto &s : v) p.push_back(const_cast<char *>(s.c_str()));
  p.push_back(nullptr);
  return p;
}

// Waits for `events` on fd; false at the deadline.
bool ready(int fd, short events, std::chrono::steady_clock::time_point until) {
  for (;;) {
    const auto left = std::chrono::ceil<std::chrono::milliseconds>(until - std::chrono::steady_clock::now()).count();
    if (left <= 0) return false;
    pollfd p{fd, events, 0};
    const int r = ::poll(&p, 1, static_cast<int>(std::min<long long>(left, INT_MAX)));
    if (r > 0) return true;
    if (r < 0 && errno != EINTR) return true;  // the read or write says what is wrong
  }
}

}  // namespace

bool GrammarChecker::start(std::string &err) {
  int s[2];
  if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, s) != 0) return err = std::string("socketpair: ") + std::strerror(errno), false;
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_adddup2(&fa, s[1], 0);
  posix_spawn_file_actions_adddup2(&fa, s[1], 1);
  const std::vector<std::string> env = child_environment();
  std::vector<char *> av = pointers(command_), ev = pointers(env);
  const int rc = ::posix_spawn(&pid_, av[0], &fa, nullptr, av.data(), ev.data());
  posix_spawn_file_actions_destroy(&fa);
  ::close(s[1]);
  fd_ = s[0];
  if (rc != 0) {
    pid_ = -1;
    stop();
    return err = "cannot run " + command_[0] + ": " + std::strerror(rc), false;
  }
  const rlimit memory{limits_.memory_bytes, limits_.memory_bytes}, core{0, 0};
  if (::prlimit(pid_, RLIMIT_AS, &memory, nullptr) != 0 || ::prlimit(pid_, RLIMIT_CORE, &core, nullptr) != 0) {
    err = std::string("cannot limit the grammar checker: ") + std::strerror(errno);
    stop();
    return false;
  }
  ::fcntl(fd_, F_SETFL, O_NONBLOCK);
  std::string line;
  if (read_line(line, Clock::now() + limits_.start) == Io::done && line == "ready") return true;
  stop();
  return err = "the grammar checker did not start" + (line.empty() ? std::string() : ": " + line), false;
}

void GrammarChecker::stop() {
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
  if (pid_ <= 0) return;
  ::kill(pid_, SIGKILL);
  while (::waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {
  }
  pid_ = -1;
}

GrammarChecker::Io GrammarChecker::send(const std::string &bytes, Clock::time_point until) const {
  for (size_t at = 0; at < bytes.size();) {
    if (!ready(fd_, POLLOUT, until)) return Io::timeout;
    const ssize_t n = ::send(fd_, bytes.data() + at, bytes.size() - at, MSG_NOSIGNAL);
    if (n > 0) at += static_cast<size_t>(n);
    else if (errno != EAGAIN && errno != EINTR) return Io::closed;
  }
  return Io::done;
}

GrammarChecker::Io GrammarChecker::read_line(std::string &line, Clock::time_point until) const {
  line.clear();
  char buf[4096];
  while (line.size() < kMaxLine) {
    if (!ready(fd_, POLLIN, until)) return Io::timeout;
    const ssize_t n = ::recv(fd_, buf, sizeof buf, 0);
    if (n == 0 || (n < 0 && errno != EAGAIN && errno != EINTR)) return Io::closed;
    if (n < 0) continue;
    line.append(buf, static_cast<size_t>(n));
    if (line.back() == '\n') return line.pop_back(), Io::done;  // one answer per request: nothing follows it
  }
  return Io::closed;
}

GrammarChecker::Verdict GrammarChecker::check(const std::string &kind, const std::string &source) {
  std::lock_guard<std::mutex> lk(mu_);
  const std::string request = kind + " " + std::to_string(source.size()) + "\n" + source;
  std::string line;
  Io io = Io::closed;
  // a child that died between two requests (the host's out-of-memory killer) is replaced once
  for (int attempt = 0; attempt < 2; ++attempt) {
    const bool fresh = pid_ < 0;
    std::string err;
    if (fresh && !start(err)) return {Outcome::unavailable, err};
    const auto until = Clock::now() + limits_.compile;
    io = send(request, until);
    if (io == Io::done) io = read_line(line, until);
    if (io != Io::closed || fresh) break;
    stop();
  }
  if (io != Io::done) {
    stop();
    if (io == Io::timeout) return {Outcome::refused, "takes longer than " + std::to_string(limits_.compile.count()) + " ms to compile and try"};
    return {Outcome::refused, "the grammar compiler stopped on it (it may need more than " + std::to_string(limits_.memory_bytes >> 20) + " MiB)"};
  }
  json::Value v;
  if (!json::parse(line, v) || !v.is_object()) {
    stop();
    return {Outcome::unavailable, "the grammar checker's answer cannot be read"};
  }
  return verdict_of(v, limits_.mask);
}

}  // namespace xenithium::server
