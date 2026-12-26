---
name: launch-profiles
description: "Use when a kernel launch depends on the card's Xe cores."
version: 0.1.0
author: Xenithium contributors
license: Apache-2.0
platforms: [linux]
metadata:
  tags: [kernels, launch-shapes, xe-cores, b70, b65, b60, b50, occupancy, waves, contributor]
---

# Sizing kernel launches by the card (launch profiles)

Instructions for a coding agent (and its human) who writes or changes a kernel launch whose best shape depends on the
card: how many work-groups make a wave, how many rows or tiles a thread takes, which of a kernel's forms runs. The
engine runs on Arc Pro B70 (32 Xe cores), B65 and B60 (20) and B50 (16) cards. Every such choice reads the **launch
profile** of the queue's device; none is a literal sized for one card.

## When to Use

- A new kernel, or a new form of one (another work-group size, SLM staging, rows per thread, tiles per item).
- A constant that describes the card: 32 cores, 2,048 threads, groups per core, a 2.8 GHz cycle count, "items in
  flight".
- An environment switch you are about to add to pick between bit-neutral forms of a kernel.
- A report from a B65 / B60 / B50 user that you want to reproduce on a B70.

Don't use for: VRAM sizes and the memory plan (skill `sizing-memory`); a new server setting (skill `adding-a-setting`).

## Where it lives

| What | File | Holds |
| --- | --- | --- |
| the cards | `include/xenithium/util/cards.hpp` | `kCards`: key, Xe cores, VRAM, bandwidth, clock, `measured` |
| the profile | `include/xenithium/rt/launch_profile.hpp` | `LaunchProfile`, `derive`, the B70 `static_assert`, `resolve_fabric_profile` |
| the lookup | `include/xenithium/rt/card.hpp` | `launch_profile(device)`: what the fabric installed at open (`src/rt/fabric.cpp`) |
| wave arithmetic | `include/xenithium/rt/occupancy.hpp` | `GroupFootprint`, `LaunchShape`, `groups_per_core`, `waves`, `fewest_waves` |
| launch rules | `include/xenithium/rt/launch_rules.hpp` | `LaunchRule`, `kLaunchRules` (names and forms), `parse_launch_forms` (`XEN_LAUNCH_FORMS`) |
| rules to copy | `kernels/linear_attention/gdn_scan_stage.hpp` | form enum, footprints, `fewest_waves`; also `gdn_core16_form.hpp` there, `kernels/attention/qsa_score_form.hpp` |
| shape functions | `kernels/gemm/w4_decode_body.hpp`, `kernels/residual/hc_up_mix_body.hpp` | host functions of (profile, call) |
| host gates | `tests/test_launch_shapes.cpp`, `tests/test_cards.cpp` | every pick per shipped preset and card; the profiles and overrides |
| the sweep | `tools/probe/tune.cpp` (`xenithium-probe tune`) | times every candidate per shape on one card, prints the engine's pick against the fastest |

The `kernels/...` headers are under `include/xenithium/`; each kernel's launch is in the matching `src/kernels/` file.

## Rules

1. **Read the profile where the launch is planned.** `rt::launch_profile(q.get_device())` on the host, passed to a
   shape function. Never a literal for one card, a device-side branch on the card, or a function-local static that
   caches it. Why: one binary runs on 16-, 20- and 32-core cards; a static keeps the first device's card for every
   fabric.
2. **The B70 keeps its shapes.** A new field or rule must give a B70 exactly the values its kernels were tuned with,
   pinned by a `static_assert` or a `launch-shapes` check. Why: B70 replies and speed are the tested baseline.
3. **Class every constant by reading its code.** Bit-neutral means it only changes how rows or tiles pack into
   threads and groups, so every choice gives the same bits. Bit-changing means it changes a sum's order: k splits,
   split sums, the logprob group size. Only bit-neutral choices follow the card. A bit-changing one keeps the B70's
   value on every card unless a measured gain of 0.5 % or more passes a quality (KL) gate. Why: the same tokens on
   every card and one set of goldens. The attention tail split (`fa_tail_plan`, `src/kernels/attention/gqa_fa.cpp`)
   already follows the cores. Do not add more like it without that gate.
4. **A shape choice is a pure host function of (profile, call)**, in a host-only header next to the kernel (no SYCL
   includes). Price it in the call's own hardware threads against the card's slots (`rt::waves`, `rt::fewest_waves`),
   not with a `cores x constant` threshold. Why: the kernel, the host test and the sweep call the same function, and
   the best shape depends on the model's shapes as well as the card.
5. **Several bit-neutral forms make a launch rule, not an environment switch.** You need:
   - a `rt::LaunchRule` value;
   - a `kLaunchRules` row (the name, and form names in enum order);
   - a form enum with the tuned form first;
   - a rule function that returns `p.forced.forced(rule)` when it is set.
   The one override for an A/B is `XEN_LAUNCH_FORMS=rule=form,...`. Why: one switch reaches every rule on any card,
   the load log's `profile:` line names what is forced, and the host test pins each pick.
6. **A form that wins on every card becomes the only form.** Delete the others and their switch. Why: a kept form is
   an untested branch.
7. **One profile per fabric, from its smallest card.** Kernels read `launch_profile(device)` and never a device's own
   core count. Why: k splits and split sums must agree on every rank of a multi-card setup (`resolve_fabric_profile`
   already picks the smallest).
8. **Clocks come from the profile.** Timestamp conversion uses `timestamp_cycles_per_ms`, and a device wait bound uses
   `rt::wait_bound_cycles(ms)`. Never write a 2.8 GHz cycle count. Why: B60 / B65 cards run at 2,400 MHz and the B50
   at 2,600.
9. **Only the core count changes between these cards.** Every Xe2 card has the same SLM per core (128 KiB) and the same
   threads per core (64 at 128 GRF, 32 at 256). A form that loses a group per core therefore loses on every card at a
   many-wave launch (prefill chunks), so fix that form for all cards. Only launches near one wave (decode, few rows,
   few heads per card) can pick differently per card. Why: the card changes how many cores share the groups, not what
   a core holds.

## Procedure: a launch that depends on the card

1. **Find the choices.** In your diff, grep for numbers that describe the card (`2048`, `32 *`, `64`, `2'800`,
   `MinWorkItems`, `items`) and for reads of `xe_cores` / `thread_slots`. Class each one as bit-neutral, bit-changing,
   or model-fixed (the model sets the thread count, so there is no choice). Done when every hit has a class.
2. **Write the shape function** in a host-only header beside the kernel, following `gdn_scan_stage.hpp`:
   - each form's `rt::GroupFootprint{.threads, .slm_bytes, .grf}` and its `rt::LaunchShape{.group, .groups}`;
   - `static_assert`s for the SLM sizes and for the form count against the rule's names;
   - the rule: `p.forced` first, then `rt::fewest_waves(p, forms, shape_of)`, where a tie keeps the tuned form.

   When forms differ in launch count or serial work per group (one 16-row call vs two 8-row calls), wave counts alone
   do not rank them. Cost each form as the sum over its calls of waves x serial rows per group, and keep the tuned form
   on a tie. Done when the function compiles in a host test.
3. **Register a rule with forms.** Add the `LaunchRule` value and the `kLaunchRules` row (its `static_assert` checks
   the enum order). Describe the new forms in the `XEN_LAUNCH_FORMS` entry (`src/settings/catalog/diagnostics.cpp`),
   then regenerate the docs (skill `adding-a-setting`). Done when `build/xenithium-settings docs --check` exits 0.
4. **Launch by it.** `switch (my_rule(rt::launch_profile(q.get_device()), call))` on the host, as `gdn_scan.cpp`
   does. Done when no literal sized for the card is left in the launch.
5. **Pin the picks** in `tests/test_launch_shapes.cpp`:
   - the B70's pick for every shipped preset and card count the kernel serves;
   - the picks at 20 and 16 cores (`rt::derive(*util::card_by_key("b60"))`, `"b50"`);
   - the forced forms.

   Done when `ctest -L host` passes with the new checks.
6. **Add a sweep field** in `tools/probe/tune.cpp` when a synthetic call can drive the choice: candidates are chosen
   through the installed profile or an explicit parameter, never an environment switch. Done when the plain-B70 run
   prints AGREES for the rule's shapes, and a repeat run gives the same verdicts.
7. **Check on the cards** (next section).

## Checking at another core count on a B70

| Switch | Changes | Keeps the B70's |
| --- | --- | --- |
| `XEN_LAUNCH_PROFILE=b65\|b60\|b50` (`--launch-profile`) | launch shapes | memory, cores that execute, bandwidth, clock |
| `XEN_EMU_CARD=b65\|b60\|b50` (`--emu-card`) | identity, launch shapes, memory hidden to that card's VRAM | cores that execute, bandwidth, clock, L2 |
| `XEN_LAUNCH_FORMS=rule=form` | one rule's form on every card | everything else |

- A profile can only take cores away: a bigger card's profile is refused at start. Read the load log's `profile:` line
  (key, source, cores, thread slots) before counting a run. B65 and B60 have the same 20 cores, so their shapes are
  the same: run `b60` and `b50`.
- **Identity gate.** Compare the new binary with the previous one under the same setting (`auto`, `b60`, `b50`):
  greedy replies with top-5 logprobs, byte-equal. Do not compare against the B70's own bytes, because the attention
  tail split already gives other bits at another core count. Include a call that lands in the band where your choice
  changes, and show the launch really changed (the host test's pick, or a trace). Without that, a broken path still
  reads equal.
- **Forced forms.** Each `XEN_LAUNCH_FORMS` form of a bit-neutral rule must give the same bits as the rule's own pick.
- **Speed at 20 or 16 cores.** A profile changes the shapes but not the cores that execute, so a timing needs the
  compute runtime's thread cap as well: `NEOReadDebugKeys=1 MaximumNumberOfThreads=V`. At 128 GRF the resident threads
  are V x 9/8, rounded up to 16: V = 1138 gives 1,280 slots (20 cores) and V = 910 gives 1,024 (16 cores). These
  values were read with a spin micro on a B70; re-read the resident count after a driver or runtime update before
  trusting them. Label each such number "B70 at N cores' thread slots": bandwidth, clock and L2 stay the B70's.
- **B70 speed.** Run the previous and new binaries paired and interleaved. Every new range must overlap the old one.

## Pitfalls

- A `static` inside a kernel function that remembers the profile, the core count or the device: it keeps the first
  fabric's card for every later fabric.
- A second table of installed profiles. The 128-GRF and 256-GRF kernel libraries read the one header-inline table in
  `rt/card.hpp`. A copy in one `.so` leaves the other library on derived defaults.
- Scaling a k-split target with the cores "for occupancy": it moves fp32 sum orders, so it is bit-changing (rule 3).
- A rule over a thread-count window that also fires on a B70 at presets nobody tested. List every shipped preset in
  `test_launch_shapes.cpp`.
- A wave argument carried from another card by analogy: a split that saves a wave on 20 cores can be slower on a B70
  where no wave is saved. Time both before a rule picks it, and pin the B70's pick.
- Reading an emulated or profiled run's tok/s as the small card's speed: without the thread cap it times a B70.
- Several form changes measured together say nothing about each one. Measure one rule at a time.

## Verification

- `ctest -L host` passes, including `launch-shapes` and `cards` with the new checks.
- B70: replies byte-equal to the previous binary, and the pinned B70 picks unchanged.
- Under `XEN_LAUNCH_PROFILE=b60` and `b50`: new == previous binary, and each forced form == the rule's pick.
- A speed claim carries its kind: measured on the card, or B70 at N cores' thread slots.
- The build has no warnings.
