# Muse-Glimmer-1.5-30B on Xenithium

`muse_glimmer` is a dense 30B multimodal arch served by the qwen35 runtime: 52 layers,
hidden 6656, 32 query / 2 kv heads (group 16) at head_dim 128, sliding-2048 and full-NoPE
layers, weightless per-head q/k norms with a query-only ×3.87 scale, a separate sigmoid gate,
a four-norm sandwich, and a soft-capped head (`logits × 0.196116`, then `20·tanh(x/20)`).
The 50-block ViT-G/14 tower is included; it uses InternVL permutation, flipped axial RoPE,
zero-padded grid embedding and a pixel-shuffle merge into 6144 adapter inputs.

## Quantization recipe

Plain GPTQ int4 g128 symmetric, **no AutoRound**. The source was
`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored` @ `20b65fa2a6ff8dd329bb6943aae2a3ea3f84509d`
(BF16, 59.59 GB). The trunk Linears are `qweight`/`scales`/`qzeros` in the qwen35 GPTQ
convention with the `0x77777777` symmetric sentinel and `desc_act=false`; the vision tower,
projector, embeddings and `lm_head` stay bf16.

```python
QuantizeConfig(
    bits=4, group_size=128, sym=True, desc_act=False, lm_head=False,
    dynamic={"visual", "embed_tokens", "lm_head", "projector", "perception_emb_norm"},
    true_sequential=True, offload_to_disk=True,
)
GPTQModel.load(path, qc).quantize(texts, batch_size=1, tokenizer=tok).save(out)
```

`batch_size=8` crashes in sdpa attention; use 1. Calibration used 129 chat-template-formatted
general-text samples. Run inside a `python:3.12-slim` container with gptqmodel 7.3.2,
torch 2.16.0+cpu, transformers 5.24.0 and tokenicer 0.0.30. Transformers 5.24.0 maps
`MuseGlimmerForConditionalGeneration` only through `AutoModelForImageTextToText`, so the
quantizer must register a `MuseGlimmerQModel(BaseQModel)` with that loader and an explicit
trunk `module_tree` that omits vision. Export `quantization_config.quant_method = "gptq"`
with `bits=4`, `group_size=128`, `sym=true`, `format="gptq"`, `pack_dtype="int32"`,
`desc_act=false`.

The verified bake is published as
[`muni501/Muse-Glimmer-1.5-30B-GPTQ-Int4-G128`](https://huggingface.co/muni501/Muse-Glimmer-1.5-30B-GPTQ-Int4-G128).

## Serving with the DFlash 2 drafter

Muse has no MTP layer. Its block drafter is a separate `DFlash2DraftModel` checkpoint
(`meta-models/Muse-Glimmer-1.5-30B-assistant`): hidden 6656, 5 layers, 32q/8kv × head_dim 128,
vocab 202048, block 16, target layers 1/13/25/37/49. The arch profile enables the block
drafter; the runtime clears `mtp_from`, draft trees, the wide path and `draft_vocab`, so the
drafter runs alone as a chain of up to 16 rows with int4 matrices and the target's full lm_head.
Without `XEN_DRAFTER_MODEL` the server runs without a drafter.

The preset `models/presets/muse-glimmer-30b.env` holds these settings (two cards, 16 slots, 32-row steps, 4,096-token prefill
chunks, the drafter and image input):

```bash
XEN_MODEL_ENV=muse-glimmer-30b XEN_MODEL=/path/to/muse-glimmer-1.5-30B-gptq-int4-g128 \
XEN_DRAFTER_MODEL=/path/to/muse-glimmer-1.5-30B-assistant scripts/start-server.sh
```

`XEN_STEP_ROWS=64` is refused for Muse; up to 16 slots share 32-row steps. With 16 slots the auto KV pool
sizes to 4,194,304 tokens on 2 × 32 GB Arc Pro B70 and to about 1,076,000 on one. Chat clients such as ZCode resend ~30K context tokens
each turn: with the prefix cache off and the default 2,048-token chunk, a turn took 75–104 s.
`XEN_PREFIX_CACHE=1` with `XEN_PREFILL_CHUNK=4096` measured 51 s cold and 12 s on a follow-up turn
(28,672 cached tokens) with identical answers. `8192` was also tested: cold prefill improved only
to 50 s, but the cached turn slowed to 28 s (only 24,576 tokens matched) and a 373-token title
prompt took 26 s instead of 15 s, so 4096 is the better setting. The prefix cache is shared across
API clients, so disable it where clients must not infer each other's prompt prefixes.

A follow-up turn continues from a multiple of the prefill chunk, so it reads up to 4,096 tokens again besides its new
text. `XEN_PF_RESUME_ALIGN=64` lets it continue at multiples of 64 tokens: it reads at most about 190 tokens again. All
prompt calls of 128 rows or more then take one GEMM route (oneDNN's rounding under `onednn` / `onednn-all`), so a
continued prompt still gives the reply of one read from the start. The rounding of shorter calls changes against the
preset, which is why it is off by default.

The server accepts top-level `enable_thinking` and `thinking.type` as well as
`chat_template_kwargs`. Disabling thinking also drops `reasoning_effort`. A request without tools (or with `tool_choice: "none"`) then starts
the answer to the user at once. With tools the prompt already holds an empty message to itself, so the
model goes straight to a tool call, a commentary or the answer.

## Page-selected prefill (opt-in)

`XEN_PREFILL_SELECT=1024` makes the 13 full-attention layers read a long prompt selectively. A block of 8 rows keeps
the first page (64 tokens), the last 512 pages in full (32K tokens, `XEN_PREFILL_SELECT_RECENT`) and the best-scoring
older pages, up to 1,024 pages or a third of the context's, whichever is more (`XEN_PREFILL_SELECT_GROW`). The sliding layers
read their window as before, and generated tokens still attend to every page. Selection starts past 97K tokens; a shorter
prompt is read exactly as without the setting. It needs the int8 KV and `XEN_PREFILL_ATTN=auto`, and its key bounds take 8 more bytes
of KV per token, full layer and card.

It is off by default because it changes the answers. Next-token loss against a full read, over 512 tokens
each of 16 documents behind 299K tokens of context (tested downstream, 95 % intervals over the documents):

| How the text was read | Loss |
|---|---:|
| Older text in full, the documents: a third of the pages, no recent window | +0.014 [0.008, 0.022] |
| The same with the last 16K tokens in full | +0.008 [0.001, 0.015] |
| The same with the last 32K tokens in full (the default window) | +0.004 [-0.003, 0.011] |
| Everything past 102K at a third of the pages, no window; the documents in full | +0.058 [0.045, 0.072] |

The last line is the cost that matters for a whole prompt: every call past the budget stores keys and values that were
computed on selected pages, and later text reads those. With the default window that cost was not visible on one prompt of
334K tokens of source code and documentation, read whole at the defaults with every token scored: each band past 97K was
within 0.0005 of the full read, with every interval across 0 (at most +-0.0017). Other kinds of text, and recall of single facts with the
window, were not measured. Leave the setting off where answers depend on fine detail deep in a long prompt.

## Four cards (TP4)

`XEN_TP=4` runs Muse on cards 0-3. With 2 kv heads the cards cannot each hold kv heads of their own, so each pair of
cards holds one kv head whole and takes half of its 16 q heads:
- Cards 2h and 2h + 1 hold kv head h (`DenseSpec::append_heads_each` for k | v).
- The gate columns split with the q heads.
- Each card attends at group 8: `fa_muse<8, ...>` in the prompt's attention, the group-8 decode instances in steps.
- The vocabulary splits four ways, and the pick wire joins the pairs in two hops.

Two kinds of sums run on four cards:
- Each decode step sums on the four-card recursive-doubling mailbox, (p0 + p1) + (p2 + p3).
- A prompt's many-row sums run on the four-card split sum: each card adds its quarter of the rows in the same order,
  then copies the quarter back.
- From 512 rows, as at TP2, the producers send the other cards' rows first. Each card then norms only its own quarter
  and shares that quarter's W4A8 codes in place of the summed rows, which halves the bytes copied back.
  The quarters' cuts are rounded to multiples of 4, so every card's rows start on whole codes.
- From 4,096 rows a prompt call runs as lanes (`prefill_lanes`): up to four, each at least 2,048 rows and each a call of
  its own rows. Each layer runs every lane's sum and own-rows norm before any lane's attention, then the same for the
  MLP. So one lane's partials and codes are on the links while the cards compute the other lanes. Each lane past the
  first has its own split sum buffers; the probe's A/B reads the same logits with lanes as without.

Decode step graphs (`XEN_STEP_GRAPHS`) are on by default at TP4, because an eager four-card step waits on the host's
launches. Draft trees stay off at every card count, since the tree verify's side rows are not window-aware. The DFlash 2
chain runs as at TP2.

```bash
XEN_TP=4 XEN_MODEL_ENV=muse-glimmer-30b XEN_MODEL=/path/to/muse-glimmer-1.5-30B-gptq-int4-g128 \
XEN_DRAFTER_MODEL=/path/to/muse-glimmer-1.5-30B-assistant scripts/start-server.sh
```

At `XEN_TP=4`, `models/presets/muse-glimmer-30b.tp4.env` sets these over the two-card preset:
- 16,384-token prefill chunks, so a long prompt's chunks run as four lanes of 4,096 rows.
- `XEN_PREFILL_GEMM_ROWS=192`: the library GEMMs from 192 rows, so a follow-up turn resumes at multiples of 1,024
  tokens with the cold read's bits (below).
- `XEN_RESERVE=2`: the auto KV pool leaves 2 GiB per card free after the warm-up, for the decode step graphs and the
  drafter's pass graphs (on B70 cards about 3.7M tokens of pool, and no graph is dropped in the standard suite). With
  the default reserve the larger chunk's scratch and sliding-window rings leave the graphs too little VRAM. With 4 GiB,
  four 24 GB cards (`XEN_EMU_CARD=b60`) would hold no full context.
- 256 step graphs and 384 drafter pass graphs kept, since four cards' steps and drafts take more shapes than two.

A prompt resumes from the prefix cache at multiples of 1,024 tokens at TP4, not at multiples of the chunk
(`Model::call_align`). With `onednn-all`, every GEMM part of a four-card call is a card's quarter of the call or more,
and Muse's prompt attention never splits over the context. A quarter can be up to 3 rows short, since the cuts land on
whole codes of 4 rows. So once every quarter reaches `XEN_PREFILL_GEMM_ROWS`, a resumed call rounds every row as the
cold read's longer call did. With 192 rows, a resumed call of 1,024+ rows has quarters of 253+ rows.
- Not finer than 1,024: the library's GEMMs round a row differently in parts of under about 160 rows (with
  `XEN_PREFILL_GEMM_ROWS=128`, resumed calls of 544 to 618 rows differed from a cold read, from 656 rows they matched).
- Not with the base 256 rows: resumed calls of 1,026, 1,027 and 1,031 rows have a 254- or 255-row quarter, which the
  ESIMD GEMMs take, and they differed. `call_align` then keeps 2,048.

Checked against a server with the prefix cache off, by each request's first-token top-20 logprobs, all equal:
- 28 turns of four linear chats from 1.6K to 32K tokens.
- Three chats interleaved turn by turn, a fork from an old turn, a rollback, and six concurrent requests on a shared
  5K head (these need the snapshots' sliding-layer windows: without them a fork and the shared-head requests differed).
- 20 tails of 1.1K to 2K rows resumed after a shared head, and resumed calls of every size from 1,024 to 1,043 rows.

`xenithium-bench --suite standard` on Arc Pro B70 cards, with the shipped presets (16 slots, DFlash 2 chains, vision on):

| Metric | 2 cards (TP2) | 4 cards (TP4) |
|---|---:|---:|
| Single-stream decode (benchmark mix) | 276 tok/s | 398 tok/s |
| Agentic mix | 259 tok/s | 364 tok/s |
| Total tok/s at 1 / 2 / 4 / 8 / 16 streams | 192 / 327 / 511 / 637 / 814 | 290 / 414 / 596 / 779 / 1,006 |
| Prefill at 2K / 8K / 32K | 5,536 / 5,721 / 5,345 tok/s | 6,176 / 7,927 / 8,052 tok/s |
| Prefill at 64K / 128K | 4,864 / 3,980 tok/s | 7,458 / 6,476 tok/s |
| Decode at 32K / 109K of context | 156 / 128 tok/s | 218 / 163 tok/s |
| Chat turn 2, time to first token | 976 ms | 489 ms |
| Document hit at 32K / 109K, time to first token | 561 / 220 ms | 284 / 413 ms |
| Quality (34 answers) | 97.1 % | 97.1 % |

Both servers were started by `scripts/start-server.sh` with only the model, `XEN_TP` and the model paths. Speeds vary
by about 3 % between server starts (decode at depth by more). At 109K a hit reads 1,485 tokens again at TP4 (a resumed
call keeps 1,024+ rows) where TP2 had a snapshot 461 tokens from the document's end.

The split sums still bound the prompt speed at TP4. On this host the four cards share PCIe switch uplinks, about
25 GB/s per card for the sums' pattern. Without lanes each sum ran after the compute it summed: an 8,192-row chunk took
about 45 % longer than its compute alone (the probe with the sums' waits skipped). With four lanes of a 16,384-row chunk
that is about 11 %. The 2K prompt is one call under two lanes' rows, so it runs whole.

## Images

An image over `XEN_VISION_MAX_PIXELS` is scaled down to fit it. Images are encoded in parts between the
other streams' steps. An image sent again (a chat repeats its images every turn) keeps its rows while the
pool holds them, so it is not encoded twice and its prompt prefix can be reused.

For native Muse messages the parser uses the recipient before `<|message|>` to route each
body as it arrives. `to=self` goes to `reasoning` when thinking is enabled and is suppressed
otherwise. `to=commentary` and `to=user` go to `content`. This applies to both streaming and
non-streaming chat responses. Recipient labels in the body are ordinary text. Direct answers
with a prefilled user header and older unframed outputs remain supported.

Only tokenizers without a native `<|message|>` token use the legacy heuristic for recovering
an answer from reasoning. Set `XEN_MUSE_ANSWER_FALLBACK=0` to disable that heuristic.

## Tool calls

The checkpoint was tuned on ZCode agent trajectories and emits tool calls in ZCode's native
`atem` markup rather than the qwen3 XML the other archs use:

```
<atem:function_calls><atem:invoke name="WebFetch">
<atem:parameter name="url">https://…</atem:parameter>
</atem:invoke></atem:function_calls>
```

`muse_glimmer` selects a parser that translates each complete `<atem:invoke>` block into
`<tool_call>/<function>/<parameter>` before handing it to the qwen3 parser. Tool calls therefore
arrive as regular OpenAI `tool_calls` deltas with schema-based argument typing and a
`tool_calls` finish reason. A preceding commentary message may also produce `content`.
In framed output only tool recipients trigger this translation, so examples in the
answer stay literal. With tools offered and `tool_choice=auto`, the URL question that previously showed
raw `<atem:function_calls>` markup in chat now returns a `WebFetch` call; after the tool result is
sent back, Muse produces the normal written answer.

## Benchmark

`xenithium-bench --suite quick`, 2 × Intel Arc Pro B70, TP2, 8 slots, 2M-token KV pool,
DFlash 2 + vision enabled; 125 requests, 0 failures.

| Metric | Result |
|---|---:|
| Single-stream decode (benchmark mix) | 269 tok/s |
| Agentic mix | 255 tok/s |
| Throughput at 1 / 4 / 8 streams | 196 / 427 / 590 tok/s |
| Prefill at 2K / 8K / 32K | 5,462 / 5,172 / 4,785 tok/s |
| Decode at 32K context | 141 tok/s |
| Accepted tokens per speculative step | 4.29 |

The many-row prefill attention runs on the FA body (`gqa_fa.cpp`, `fa_muse`: group 16 at
head_dim 128, the sliding window / ring and the Muse gate, int8 q·k on the int8 KV) — before
that port the prefill used the batch body and read 1,736 / 1,045 / 625 tok/s at 2K / 8K / 32K
(32K cold TTFT 49.6 s; now 6.5 s). Cards with a lower power limit read slower: at 140 W per card the same
prompt path gives 3,357 to 3,724 tok/s on prompts of 1,741 to 16,384 tokens. The decode attention runs the int8 q·k numerics on the
group-16 decode kernel (`attn_seg128`, `XEN_DECODE_ATTN=auto` → `int8-fast` on the int8 KV) —
with exact decode attention the 32K decode was 88 tok/s and the short-context mix 209 tok/s.

The draft chain runs the assistant's 16-row block (`XEN_SEG_ROWS=16`, block 16) with
`XEN_DRAFT_DEPTHS=15,15,9,7,3,3,3,3,2,2,0,0,0,1,1,1` and adaptive depth on; the prefill GEMMs run every matrix
on oneDNN (`XEN_PREFILL_GEMM=onednn-all`, `XEN_PREFILL_GEMM_ROWS=256`) and the owner-rows norm
scheme is on (`prefill_defer`), which together take prefill from ~4.7k to ~5.4k tok/s at 2K.

Many streams at once, 16 slots, short chat and code prompts, 140 W per card, tokens per second in all:

| Streams | With the drafter | Without |
|---|---:|---:|
| 8 | 579 | 396 |
| 12 | 658 | 514 |
| 16 | 772 | 637 |

A `0` in `XEN_DRAFT_DEPTHS` does not stop the drafts at that stream count: a few streams draft deeper and the others
not at all. At 11 to 13 streams that is faster than one draft for each.

Without the drafter, single-stream decode was 69–70 tok/s. Host gates `muse_glimmer`,
`muse-math`, `muse-vision` and `muse-cpu-kernels` pass. The CPU kernels (host-only references for the
prep, int8-fast attention and packed W4A16 rows / swiglu) build without oneAPI; see [CPU kernels](cpu-kernels.md).
