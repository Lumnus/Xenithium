// Xenithium · the catalog's "Prompt processing & cache" settings: prompt reading and the prefix cache.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kPrefillChunkChoices[] = {{"0", "arch default"}, {"512"}, {"1024"}, {"2048"}, {"4096"}};
constexpr Choice kPrefillStallMsChoices[] = {{"0", "whole chunks"}, {"100"}, {"150"}};
constexpr Choice kPrefillPartMsChoices[] = {{"-1", "arch default"}, {"0", "whole calls"}, {"6"}, {"12"}, {"25"}, {"90"}};
constexpr Choice kPrefillMergeChoices[] = {{"1", "off (a call per prompt)"}, {"4"}, {"8"}, {"16"}};
constexpr Choice kPrefillColdStageChoices[] = {{"0", "off"}, {"16"}, {"32"}, {"64"}, {"128"}};
constexpr Choice kPrefillFetchChoices[] = {{"auto", "auto (one card with cold experts)"}, {"0", "off"}, {"96"}, {"160"}};
constexpr std::string_view kPrefillFetchWords[] = {"auto"};
constexpr Choice kPrefixCacheGibChoices[] = {{"2"}, {"4"}, {"8"}, {"16"}};
constexpr Choice kResumeAlignChoices[] = {{"0", "the prefill chunk"}, {"64"}, {"256"}, {"1024"}};
constexpr Choice kPrefixMarkMinChoices[] = {{"0", "every chat prompt"}, {"1024"}, {"2048"}, {"8192"}};
constexpr Choice kPrefillShareChoices[] = {{"0.33"}, {"0.5"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_PREFILL_CHUNK", .flag = "--prefill-chunk", .label = "Prefill chunk", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .multiple_of = 4, .choices = kPrefillChunkChoices}, .bind = bind<&serve::Options::prefill_chunk>(), .unit = "rows",
     .value_hint = "N", .moves_memory = true,
     .brief = "How many prompt tokens are processed in one go.\n"
         "\n"
         "`0`  the model's default: qwen38 and nemochonk 4,096, qwen35 2,048\n"
         "\n"
         "Gives (bigger): + prompt reading speed on long prompts.\n"
         "Takes (bigger): - VRAM for the prompt buffers.\n"
         "KV context (qwen35): the buffers come out of the auto KV pool: against 2,048, a chunk of 4,096 holds a few percent fewer tokens, 8,192 "
         "about a tenth fewer, 16,384 over a quarter fewer.",
     .docs = "How many prompt tokens are processed in one go.<br><br>`0`  the model's default: qwen38 / nemochonk 4,096, qwen35 / llama / "
        "flint 2,048<br><br>Gives (bigger): + prompt reading speed on long prompts.<br>Takes (bigger): - VRAM for the prompt buffers.<br>KV context "
        "(qwen35): the buffers come out of the auto KV pool: against 2,048, a chunk of 4,096 holds a few percent fewer tokens, 8,192 about a "
        "tenth fewer, 16,384 over a quarter fewer."},
    {.key = "XEN_PREFILL_STALL_MS", .flag = "--prefill-stall-ms", .label = "Prefill stall budget", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kPrefillStallMsChoices}, .bind = bind<&serve::Options::prefill_stall_ms>(), .unit = "ms", .value_hint = "MS",
     .brief = "While other streams are generating, a new long prompt is read in pieces of about this many ms. The running streams then pause at most "
         "about that long per token.\n"
         "\n"
         "`100`  short pauses\n"
         "`0`  whole chunks: the longest pauses, the fastest first token\n"
         "\n"
         "Gives (lower, above 0): + smoothness of the running streams.\n"
         "Takes (lower, above 0): - time to first token of the new request."},
    {.key = "XEN_PREFILL_PART_MS", .flag = "--prefill-part-ms", .label = "Prefill part length", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = -1, .choices = kPrefillPartMsChoices}, .bind = bind<&serve::Options::prefill_part_ms>(), .unit = "ms", .value_hint = "MS",
     .brief = "Splits a long prompt's processing, and the encoding of its images, into parts of about this many ms, with a generation step for the "
         "other streams in between, so running streams stay smooth. When the generation steps take longer than this (many streams, or experts "
         "read from host memory), a part takes about one step instead.\n"
         "\n"
         "`-1`  the model's default (12-90 ms)\n"
         "`0`  no parts\n"
         "\n"
         "Gives (shorter parts): + smoothness and speed of the running streams.\n"
         "Takes (shorter parts): - time to first token of the new request, growing with the number of running streams.\n"
         "Output: identical."},
    {.key = "XEN_PREFILL_MERGE", .flag = "--prefill-merge", .label = "Prompts per prefill call", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 16, .choices = kPrefillMergeChoices}, .bind = bind<&serve::Options::prefill_merge>(), .unit = "prompts",
     .value_hint = "1..16", .needs = {Capability::arch_listed},
     .brief = "qwen35: short prompts that are waiting together are read in one call instead of one call each. Most of a short call's time does not "
         "depend on its length, so a burst of new requests gets its first tokens sooner.\n"
         "\n"
         "`1`  a call per prompt\n"
         "`4`  up to 4 prompts per call\n"
         "`8`  up to 8\n"
         "`16`  up to 16\n"
         "\n"
         "Gives: + tokens per second in all and + mean time to first token when many short requests arrive at once.\n"
         "Takes: - time to first token of the earliest prompts of a small burst: the prompts of a shared call get their first token together.\n"
         "Output: identical. Each prompt's rows are computed as in its own call.\n"
         "Note: only prompts of 33 to 511 tokens share a call, up to 1,023 rows in all."},
    {.key = "XEN_PREFILL_COLD_STAGE", .flag = "--prefill-cold-stage", .label = "Cold-expert staging", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .choices = kPrefillColdStageChoices}, .bind = bind<&serve::Options::prefill_cold_stage>(), .unit = "blobs", .value_hint = "N",
     .needs = {Capability::expert_tiering}, .moves_memory = true,
     .brief = "qwen38: VRAM for this many expert blobs per card, used to copy cold experts once per long prompt instead of reading them over PCIe "
         "again and again. Taken only when some experts stay in host RAM (nothing on four cards, where every expert fits).\n"
         "\n"
         "`0`  off\n"
         "`16` / `32` / `64`  less VRAM; long prompts slower when many experts are cold\n"
         "`128`  enough for 4,096-token chunks\n"
         "\n"
         "Gives: + prompt reading speed when many experts are cold: the more experts live in host RAM, the more `128` gains over `16`-`64`; "
         "nothing when nearly all fit.\n"
         "Takes: - this many experts' worth of VRAM per card (`128`: 0.16 GiB on two cards) out of the experts kept in VRAM: a little decode "
         "speed.\n"
         "Output: identical."},
    {.key = "XEN_PREFILL_FETCH", .flag = "--prefill-fetch", .label = "Prompt experts fetched ahead", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .hi = 512, .choices = kPrefillFetchChoices, .words = kPrefillFetchWords}, .bind = bind_auto<&serve::Options::prefill_fetch, -1>(),
     .unit = "blobs per layer", .value_hint = "auto|N", .needs = {Capability::expert_tiering}, .moves_memory = true,
     .brief = "qwen38 with experts that do not all fit in VRAM: VRAM for this many experts per layer, in three buffers per card (two on one card). "
         "While a long prompt is read in one go (4,096 tokens and more on two cards, 1,792 on one), each layer's experts that live in host memory are "
         "copied to the card in the background while the layers before it compute, so the prompt's experts wait less on PCIe.\n"
         "\n"
         "`auto`  one card: as many as cover a layer's cold experts beside `XEN_PREFILL_COLD_STAGE` (up to 160); two and four cards: off\n"
         "`0`  off: the prompt reads those experts over PCIe in place\n"
         "`96`  enough for 4,096-token chunks on two cards (`XEN_PREFILL_CHUNK` 0 / 4096)\n"
         "`160`  for 8,192-token chunks\n"
         "\n"
         "Worth turning on when many experts are cold and prompts are long (agents, documents): it adds to what `XEN_PREFILL_COLD_STAGE` gives. "
         "One card (a 16 GB card holds about a third of the experts) reads each cold expert once per layer and chunk, beside the compute.\n"
         "\n"
         "Gives: + prompt reading speed on long prompts (two cards: 32K tokens and more, much more with `XEN_PREFILL_CHUNK=8192` and `160`; one "
         "card: every prompt of 1,024 tokens and more).\n"
         "Takes: - 3 x this many experts' worth of VRAM per card (one card: 2 x) out of the experts kept in VRAM (160: 480 experts, 0.6 GiB "
         "per card on two cards): - decode speed (most with several streams), - short prompts; 8,192-token chunks take 2.1 GiB more per card on top.\n"
         "Output: identical. Nothing to do on four cards (every expert in VRAM) or with the MoE CPU path."},
    {.key = "XEN_PREFIX_CACHE", .flag = "--prefix-cache", .label = "Prefix cache", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::prefix_cache>(), .value_hint = "0|1", .moves_memory = true,
     .brief = "Remembers finished conversations, so the next turn with the same start (an agent session, a chat history) only reads what is new.\n"
         "\n"
         "`on`  remember\n"
         "`off`  every prompt is read from the start\n"
         "\n"
         "Gives: + time to first token on every later turn of a conversation. Several requests at once on one document read it once and share it.\n"
         "Takes: - host RAM for the snapshots (`XEN_PREFIX_CACHE_GIB`). - bit-exactness: a reply continued from the cache can differ from one "
         "that read the same prompt from the start.\n"
         "KV context (27B): its staging buffers take 0.2 GiB of VRAM per card from the auto KV pool, 0.3 with DFlash 2, 0.5 with DSpine.\n"
         "Careful: one cache serves every client, API keys too: a request's `cached_tokens` and its time to first token tell whether any client "
         "sent the same start before. Turn it off where clients must not learn of each other's prompts.",
     .docs = "Remembers finished conversations, so the next turn with the same start (an agent session, a chat history) only reads what is "
        "new.<br><br>`on`  remember<br>`off`  every prompt is read from the start<br><br>Gives: + time to first token on every later turn of a "
        "conversation. Several requests at once on one document read it once and share it.<br>Takes: - host RAM for the snapshots "
        "(`XEN_PREFIX_CACHE_GIB`). - bit-exactness on Flash-Next: a reply continued from the cache can differ from one that read the same prompt "
        "from the start. Qwen3.8-27B: the same reply, bit for bit (a request alone); the cache continues from a multiple of 64 tokens, or of the "
        "prefill chunk while `XEN_ATTN_TAIL` is 1 or 2 or the library prefill GEMMs run (`XEN_PREFILL_GEMM`).<br>KV context (27B): its staging "
        "buffers take 0.2 GiB of VRAM per card from the auto KV pool, 0.3 with DFlash 2, 0.5 with DSpine.<br>Careful: one cache serves every "
        "client, API keys too: a request's `cached_tokens` and its time to first token tell whether any client sent the same start before. Turn "
        "it off where clients must not learn of each other's prompts."},
    {.key = "XEN_PREFIX_CACHE_GIB", .flag = "--prefix-cache-gib", .label = "Prefix cache host memory", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .choices = kPrefixCacheGibChoices}, .bind = bind<&serve::Options::prefix_cache_gib>(), .unit = "GiB", .value_hint = "F",
     .moves_memory = true,
     .brief = "Host RAM for the prefix cache's snapshots, shared by all cards.\n"
         "\n"
         "Gives (more): + conversations remembered, so fewer prompts are read again from the start (it matters with many agents at once).\n"
         "Takes (more): - host RAM. One snapshot takes roughly 60-160 MiB, depending on the model and its drafter."},
    {.key = "XEN_PREFIX_MARK_MIN", .flag = "--prefix-mark-min", .label = "Prefix cache mark from", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 0, .choices = kPrefixMarkMinChoices}, .bind = bind<&serve::Options::prefix_mark_min>(), .unit = "tokens", .value_hint = "N",
     .brief = "Chat prompts at least this long are split where the reply starts, so the next turn can resume exactly there.\n"
         "\n"
         "`0`  every chat prompt\n"
         "\n"
         "Gives: + time to first token of the next turn.\n"
         "Takes: - one extra short step per marked prompt."},
    {.key = "XEN_PREFIX_LIVE", .flag = "--prefix-live", .label = "Prefix cache live resumes", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::prefix_live>(), .value_hint = "0|1",
     .brief = "The next turn continues right after the previous reply instead of re-reading it.\n"
         "\n"
         "Gives: + time to first token of the next turn.\n"
         "Takes: - bit-exactness: late tokens may differ slightly from a cache-free run."},
    {.key = "XEN_PF_RESUME_ALIGN", .flag = "--pf-resume-align", .label = "Prefix cache resume points", .group = Group::prompt, .kind = Kind::integer,
     .bounds = {.lo = 64, .hi = 2048, .multiple_of = 64, .choices = kResumeAlignChoices, .zero_is_off = true},
     .bind = bind<&serve::Options::pf_resume_align>(), .unit = "tokens", .value_hint = "0|64..2048", .needs = {Capability::resume_align},
     .output = Output::numerics,
     .brief = "muse_glimmer: how finely the prefix cache can continue a conversation.\n"
         "\n"
         "`0`  at multiples of the prefill chunk (`XEN_PREFILL_CHUNK`): a follow-up turn reads up to a chunk again (the default)\n"
         "`64`  at multiples of 64 tokens: it reads its new text and at most about 190 tokens again\n"
         "`128` .. `2048`  coarser; the prefill chunk must be a multiple of it, at least twice as long\n"
         "\n"
         "Gives (64): + time to first token of follow-up turns.\n"
         "Takes (64): - a small numerics change: prompt calls of 128 rows or more all run the library's rounding, as with `XEN_PREFILL_GEMM_ROWS` "
         "128, which a value here overrides. - some speed of calls that short.\n"
         "Note: a continued prompt gives the reply of one read from the start.\n"
         "Needs: the prefix cache."},
    {.key = "XEN_PC_MARK_LAST", .flag = "--pc-mark-last", .label = "Prefix cache mark the resume point", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::pc_mark_last>(), .value_hint = "0|1", .hidden = true,
     .brief = "Prefix cache policy. The last aligned prompt-call end of a chat prompt, where the next turn resumes, becomes a protected snapshot (a "
         "mark) too; without it that snapshot stays plain, and once the store is full of marks a plain snapshot is not kept at all.\n"
         "\n"
         "`1`  mark it (the default)\n"
         "`0`  off: the plain store\n"
         "\n"
         "Gives (1): + time to first token of the next turns when the store is smaller than the conversations need (many agents, or a draft model "
         "whose snapshots are larger).\n"
         "Takes (1): - with a draft model and without XEN_PC_SLOT_RESERVE, fewer cache hits. Use the two together.\n"
         "Needs: the prefix cache. Output: the same as without the cache; no call boundary moves.",
     .docs = "Prefix cache policy. The last aligned prompt-call end of a chat prompt, where the next turn resumes, becomes a protected snapshot (a "
        "mark) too; without it that snapshot stays plain, and once the store is full of marks a plain snapshot is not kept at all.<br><br>`1`  "
        "mark it (the default)<br>`0`  off: the plain store<br><br>Gives (1): + time to first token of the next turns when the store is smaller "
        "than the conversations need (many agents, or a draft model whose snapshots are larger).<br>Takes (1): - with a draft model and without "
        "`XEN_PC_SLOT_RESERVE`, fewer cache hits (a host trace: 1,264 against 1,456 continued tokens). Use the two together.<br>Needs: the "
        "prefix cache. Output: the same as without the cache; no call boundary moves."},
    {.key = "XEN_PC_SLOT_RESERVE", .flag = "--pc-slot-reserve", .label = "Prefix cache one snapshot per slot", .group = Group::prompt,
     .kind = Kind::toggle, .bind = bind<&serve::Options::pc_slot_reserve>(), .value_hint = "0|1", .hidden = true,
     .brief = "Prefix cache policy. Each slot keeps its newest snapshot that its next turn can continue from against the other slots' snapshots; the "
         "store's least-recently-used rule runs over the rest.\n"
         "\n"
         "`1`  keep one per slot (the default)\n"
         "`0`  off: the plain store\n"
         "\n"
         "Gives (1): + time to first token of the next turns when several conversations share a small store.\n"
         "Takes (1): - a slot that finds the store full of other slots' kept snapshots saves none.\n"
         "Needs: the prefix cache. Output: the same as without the cache."},
    {.key = "XEN_PC_MARK_HEAD", .flag = "--pc-mark-head", .label = "Prefix cache mark the shared head", .group = Group::prompt, .kind = Kind::toggle,
     .bind = bind<&serve::Options::pc_mark_head>(), .value_hint = "0|1", .hidden = true,
     .brief = "Prefix cache policy. Where a chat prompt's system message (with its tools) ends becomes a protected snapshot too, so a new "
         "conversation with the same system prompt and tools, or the next step of an agent that sends only its newest turn, continues from "
         "there instead of reading the head again.\n"
         "\n"
         "`1`  mark it (the default)\n"
         "`0`  off\n"
         "\n"
         "Gives (1): + time to first token of every request that shares a long system prompt with an earlier one.\n"
         "Takes (1): - one extra prompt call per prompt read cold (Qwen4-35B-A3B on one card: about 20 ms), and a snapshot of host RAM per "
         "distinct head.\n"
         "Note: heads from 256 tokens on; `XEN_PREFIX_MARK_MIN` does not apply to them.\n"
         "Needs: the prefix cache. Output: the same as without the cache."},
    {.key = "XEN_PC_FORK_UNSHARED", .label = "Prefix cache reserve after a fork", .group = Group::prompt, .kind = Kind::toggle,
     .bounds = {.empty_ok = true}, .delivery = Delivery::environment,
     .brief = "Prefix cache policy. A snapshot that continues in another slot of a model that shares the pages below the snapshot (Qwen3.8-27B) "
         "reserves only the KV pages past it, after the fork. Without it the whole prompt is reserved first and the shared part given back, a "
         "transient that can evict parked conversations or turn the fork into a full prompt read when the KV pool is tight.\n"
         "\n"
         "`1`  reserve after the fork\n"
         "`0`  off (the default)\n"
         "\n"
         "Gives (1): + cache hits on a tight KV pool.\n"
         "Needs: the prefix cache. Output: the same as without the cache.",
     .docs = "Prefix cache policy. A snapshot that continues in another slot of a model that shares the pages below the snapshot (Qwen3.8-27B) "
        "reserves only the pages past it, after the fork. Today it reserves the whole prompt first and gives the shared part back, a transient "
        "that can evict parked conversations or turn the fork into a full prompt read when the KV pool is tight.<br><br>`1`  reserve after the "
        "fork<br>`0`  today's policy (the default)<br><br>Gives (1): + cache hits on a tight KV pool.<br>Needs: the prefix cache. Output: the "
        "same as without the cache."},
    {.key = "XEN_PREFILL_SHARE", .label = "Prompt time share while decoding", .group = Group::prompt, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 1, .choices = kPrefillShareChoices, .empty_ok = true}, .delivery = Delivery::environment,
     .brief = "How the loop divides its time between reading new prompts and generating for the requests that are already answering. By default every "
         "loop turn runs one prompt call (or one part of a split call) next to the generation step, so a long prompt arriving slows down every "
         "stream that is generating while it is read. With a share `s` between 0 and 1, while any request generates, prompt reading gets about "
         "`s` of the loop's wall time and generation the rest; with nothing generating, prompts run at full speed again.\n"
         "\n"
         "`empty`  off: one prompt call or part every loop turn (the default)\n"
         "`0.33`  about a third of the time for prompts, two thirds for generation\n"
         "\n"
         "Gives: + steadier and faster generation for the users already answering while long prompts arrive (interactive serving with several "
         "users).\n"
         "Takes: - a long prompt can take longer to read while others generate (it gets at most its share).\n"
         "Note: every model. 0 and 1 also mean off.\n"
         "Output: the same."},
};

}  // namespace

std::span<const Setting> prompt() { return kEntries; }

}  // namespace xenithium::settings::entries
