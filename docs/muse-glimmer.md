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
