---
title: "TBCR: Turn-Boundary Context Reconstruction via Bounded Recall Without Auxiliary LLMs"
version: "v0.1"
language: "en"
topic: "tbcr"
date: "2026-12-05"
pdf: "TBCR_v0_1_en.pdf"
keywords: ["tbcr", "turn-boundary-context-reconstruction", "bounded-recall", "long-context", "locomo", "longmemeval", "wikibigedit", "conversational-memory"]
---

# TBCR: Turn-Boundary Context Reconstruction via Bounded Recall Without Auxiliary LLMs

**Altena** — Altena Works  
*Preprint | December 5, 2026*

## Abstract

Long conversations inflate model input, and a summary can drop details that later turns need. TBCR rebuilds the memory part of the prompt once per human turn from a bounded set of source passages, using local encoders and no auxiliary generative call. On all 1,986 LoCoMo questions with gpt-6.2-sol, three budget settings trace a frontier against a full-context baseline that received the same date instruction (0.7050): 0.7051 with 92.35% fewer input tokens, 0.6939 with 95.94% fewer, and 0.6815 with 98.34% fewer. With local models, TBCR scored above full context on a 2.6-bpw model (40.51% vs 37.44%) and on Qwen3.6-35B-A3B (59.63% vs 56.05%) while sending about 97–98% fewer input tokens, and it scored above a standalone memory-native model and five retrieval or compression baselines. On WikiBigEdit T1 with 10,000 stored facts, a provisional 100-query sample reached 99–100% update exact match at 77–134 input tokens per query; rephrase and persona scores were 93–98% and 86–93%, and locality was lower than that of a published logit-level overlay. Single-turn coding trials check harness operation only; recall across coding turns has not been measured.

## 1 Introduction

Coding agents alternate between model calls and tools, and may repeat that loop many times before the user sends another message. Sending the full transcript with every request makes total input grow quadratically in the number of requests when each adds a fixed amount of history. TBCR replaces the earlier transcript in the prompt with evidence selected for the current user message. The full transcript stays in external memory.

Retrieving source text avoids an extra generation call and keeps the wording of the selected passages. It can still omit relevant facts, and the local encoders cost compute. We therefore test TBCR where the missing-evidence risk is visible: question answering over long dated dialogues (LoCoMo), long chat histories (LongMemEval-S) and a stream of 10,000 knowledge edits (WikiBigEdit T1), with a frontier API model and with local open-weight models. A single-turn coding benchmark (TB4) checks that the harness itself works.

Contributions:

- A turn-boundary memory policy: one bounded retrieval per human turn, no auxiliary LLM call, and the current turn's tool trace kept verbatim.
- A four-stage retrieval pipeline with three budget settings, compared on LoCoMo against a full-context baseline that received the same date instruction, with cached and uncached input counted separately.
- Local-model comparisons on LoCoMo against a memory-native model and five retrieval or compression baselines, plus LongMemEval-S and WikiBigEdit T1.
- A single-turn coding check and an explicit list of what remains unmeasured.

## 2 Related Work

Long-context models can struggle to use information in the middle of an input [1]. Summary-based compaction replaces earlier interactions with a condensed account; RECAP trains an agent to generate summaries that preserve its later behavior [2]. TBCR instead rebuilds the memory portion of the prompt at each human turn from excerpts of the original conversation.

External memory lets agents keep more history than fits in a prompt. MemGPT manages memory in tiers [3]. ReadAgent has an LLM write gist memories and can reread the original passages [4]. SeCom indexes topically coherent segments and uses prompt compression to reduce retrieval noise [5]. ContextFact reports that grouping adjacent turns improved evidence access at matched unique-turn budgets [6]. SAG-Mem keeps whole messages in non-overlapping chunks and expands queries lexically [7]. MemPath separates retrieving relevant passages from retrieving enough evidence to answer [8]. SCR gives all in-scope governing facts priority before episodic retrieval [15]. Kim (2026) edits a model's output logits with a side memory and reports WikiBigEdit results that we use as a reference [16].

**Table 1. Memory operation of each method relevant to this comparison**

| Method | Memory operation |
| :--- | :--- |
| MemGPT [3] / ReadAgent [4] | Tier management / LLM-generated gists with access to originals |
| SeCom [5] / ContextFact [6] | Topical segments and compression / grouping adjacent turns |
| SAG-Mem [7] / MemPath [8] | Message chunks with expanded queries / evidence sufficiency |
| SCR [15] / Kim (2026) [16] | Governing facts before episodic recall / logit-level side memory |
| TBCR | One bounded retrieval per human turn, no auxiliary LLM |

## 3 TBCR

### 3.1 User Turn Boundaries

Each human message opens a turn. TBCR retrieves evidence from earlier turns once, at the start of the turn, using the new message as the query. The model receives the current message, the recalled evidence, and the usual system instructions and tools. Within the turn it also receives its own earlier replies, tool calls, tool outputs and returned reasoning items, so a tool-heavy turn is not truncated. The evidence budget bounds the recalled portion only; the current turn can still grow with tool use. Figure 1 shows the flow.

![Figure 1](../figs/fig-1-architecture.png)

*Figure 1. TBCR through one human turn. Retrieval, reranking and the identifier gate run at the turn boundary; the current turn continues with its active history.*

### 3.2 Retrieval and Evidence Selection

All stages run locally and none calls a generative model (Figure 2). **Stage 1.** Source records are indexed in BM25 [10] and e5-large-v2 [11]. The top 30 records of each channel are merged by equally weighted reciprocal rank fusion [12] with one-based ranks and k = 60. **Stage 2.** The bge-reranker-v2-m3 cross-encoder [13] scores the top 20 candidates; for dialogue, each utterance is scored together with its preceding utterance in the same session, which resolves pronouns without extra LLM tokens.

**Stage 3.** Take the three highest raw logits and compute adjusted score = raw logit − 14 × (1 − m), where m is the fraction of query identifiers found in a record. Identifiers are capitalized tokens inside sentences, code-like identifiers and katakana; matching ignores case, accents and possessive endings and lets uppercase acronyms match initials. With no query identifiers, m = 1. With b the highest adjusted score, a record is accepted if its adjusted score is at least max(−3.0, b − 3.0); at most three records are used, and if none passes, the base prompt is used without memory. For session-linked dialogue the absolute threshold is switched off (auto-abstain): in a retrieval-only check on 482 LoCoMo questions, evidence recall at 10 was 82.0% with the soft penalty alone against 82.2% for the baseline, but fell to 60.5% when the −3.0 threshold was applied.

**Stage 4.** The top three hits are kept verbatim. Longer lower-ranked hits (two or more sentences) are pruned with the Provence reranker (naver/provence-reranker-debertav3-v1, 435M parameters) before packing under a budget that depends on the question type. Excerpts are restored to chronological order and grouped by session date.

![Figure 2](../figs/fig-2-pipeline.png)

*Figure 2. Retrieval and evidence selection. Stages 1 to 4 run on local encoders and rules; the identifier penalty reorders the raw top three, and the gate decides which records enter the prompt.*

### 3.3 Dialogue-Specific Components of the Unified Core

The smallest setting, the unified core, adds dialogue-specific components for session-linked episodic text: neighbouring-turn embedding interpolation (weights 0.25 and 0.15), exchange-unit BM25 with speaker-masked event queries, bidirectional reranking windows, a score-variance adaptive budget (500 tokens when the score profile is peaked, 780 when flat) with session-dispersed selection, and a counterfactual speaker-swap check on declaratively rewritten text feeding a two-stage split-conformal abstention gate calibrated only on the three development conversations. Fact stores such as WikiBigEdit do not use these components.

### 3.4 Footprint

The three encoders (e5-large-v2, bge-reranker-v2-m3 and Provence) total about 1.34B parameters and run in fp16 in roughly 2.5–3.5 GB of VRAM for the fact-store retriever and 3.5–4.5 GB with Provence pruning (approximate ranges, not a peak-memory measurement). Indexing needs no backpropagation: one fp16 forward pass of e5-large-v2 plus BM25 insertion. On a single RTX 4080, 10,000 facts were indexed in 3.69 s (0.37 ms per fact; 1.01 ms in the later unified runs, which include the timing of a longer pipeline), and reranking one 20-candidate batch took about 19–28 ms per query.

## 4 Experimental Setup

### 4.1 Benchmarks and Backbones

**Table 2. Experiments in this paper**

| Benchmark | Answering model | Scale | Section |
| :--- | :--- | :--- | :---: |
| LoCoMo-10 | gpt-6.2-sol, medium effort (API) | 1,986 questions; 3 development conversations (497), 7 held out (1,489) | 5.1 |
| LoCoMo-10 | Inkling-2-Mini-Ora 2.6 bpw, Qwen3.6-35B-A3B IQ3_XXS (local, temperature 0) | 1,986 questions | 5.2 |
| LongMemEval-S | Qwen3.6-35B-A3B IQ3_S (local) | 500 questions | 5.3 |
| WikiBigEdit T1 | gpt-6.2-sol (low, medium); Qwen3.6-35B-A3B (local) | 10,000 stored facts; 100 evenly spaced queries | 5.4 |
| TB4 (Harbor) | gpt-6.2-sol, medium effort | 17 tasks × 2 repetitions × 2 harnesses | 5.6 |

### 4.2 Budget Settings

The results use three budget settings of this pipeline, named by their average input per query (Table 3). The two larger settings were run with frozen executables (hashes are recorded in the run protocols); the smallest is the unified core (Section 3.3).

**Table 3. Budget settings evaluated on LoCoMo**

| Name | Route budgets and stages |
| :--- | :--- |
| TBCR 2.4k | 2.0× for list, comparison and inference questions, 0.4× for date questions, 0.8× for others; candidate window 48 for the first group |
| TBCR 1.3k | 1.25× / 0.28× / 0.28× with contextual utterance reranking and two-tier prune-then-pack |
| TBCR 0.5k | Unified core: adaptive 500–780-token budget and the dialogue components above |

### 4.3 Scoring and Token Accounting

LoCoMo [9] scoring uses the project scorer: token-overlap F1 on answerable questions, credit for recognized abstentions on adversarial questions, the mean over comma-separated reference items for category 1, and the first segment before a semicolon for category 3. The local-model runs report this scorer as strict F1 plus adversarial credit; where a model judges answers, we say so. Reference answers, categories and evidence annotations were used only for scoring. The three LoCoMo conversations 26, 30 and 41 informed development; the other seven contribute 1,489 held-out questions.

The frontier comparison uses one shared short-answer instruction for every method. On 304 date-triggered questions all methods also received a date instruction (Appendix A.1). The first full-context run did not have it, so we regenerated those 304 full-context answers and reused the other 1,682. Adding the instruction raised the full-context mean on the 304 questions from 0.7555 to 0.7964 (+5.40%) and on all 1,986 from 0.6988 to 0.7050; every full-context comparison below uses the instruction-matched figure. The instruction text adds roughly 26,600 input tokens over 304 requests (0.043% of the original 61.79M; an estimate of prompt text only). One example in the instruction coincides with two development reference answers, so held-out rows exclude both questions.

Input counts are provider-reported tokens for scored answer requests (system instruction, evidence, question and request formatting), cached tokens included; local retrieval and unreported usage from failed requests are excluded. Token counts were collected in the first full-context run, which lacked the date instruction, and were not repeated when the 304 answers were regenerated.

## 5 Results

### 5.1 LoCoMo with a Frontier Model

With gpt-6.2-sol, the 2.4k setting matched the instruction-matched full-context mean (0.7051 against 0.7050) with 92.35% fewer input tokens. The smaller settings give up some score for fewer tokens (Table 4, Figure 3). The paired difference is +0.0001 for 2.4k (approximate 95% interval −0.0075 to +0.0077 across questions; 206 questions higher, 1,572 tied, 208 lower), −0.0111 for 1.3k (−0.0200 to −0.0022) and −0.0235 for 0.5k. The interval describes variation across questions, not across repeated model runs, and each condition was run once. The 1.3k interval excludes zero, so we describe the smaller settings as a trade of score for tokens, not as parity.

**Table 4. LoCoMo with gpt-6.2-sol, all 1,986 questions. Score difference is from the instruction-matched full context; token columns give the change from the full-context usage run.**

| Method | Mean score | Diff. | Input tokens | Change | Uncached input | Change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full context (date rule) | 0.7050 | — | 61,788,128 | — | 14,284,512 | — |
| TBCR 2.4k | 0.7051 | +0.0001 | 4,726,346 | −92.35% | 4,700,490 | −67.09% |
| TBCR 1.3k | 0.6939 | −0.0111 | 2,511,338 | −95.94% | 2,511,338 | −82.42% |
| TBCR 0.5k | 0.6815 | −0.0235 | 1,025,125 | −98.34% | 1,025,125 | −92.82% |
| SCR Minimum Harness | 0.6020 | −0.1030 | not measured | — | not measured | — |

![Figure 3](../figs/fig-3-frontier.png)

*Figure 3. LoCoMo mean score against input budget with gpt-6.2-sol (all 1,986 questions). Full context received the same date instruction.*

Table 5 separates the held-out conversations and the date questions. On the 304 date questions the 1.3k setting scores 0.7720 against 0.7964 for full context, the largest gap of any split, while 2.4k is level (0.7967). By category (Table 6, Figure 4) the 2.4k setting is within 0.02 of full context everywhere and above it on single-fact and adversarial questions; the smaller settings lose most on inference and list questions, where the answer depends on facts spread over several sessions, and gain on adversarial questions, where abstaining is credited.

**Table 5. Mean score by split (SCR measured with the same instructions as the 2.4k run)**

| Questions | Full context | SCR Minimum | 2.4k | 1.3k | 0.5k |
| :--- | ---: | ---: | ---: | ---: | ---: |
| All (1,986) | 0.7050 | 0.6020 | 0.7051 | 0.6939 | 0.6815 |
| Held out (1,489) | 0.7053 | 0.5982 | 0.7071 | 0.6940 | 0.6798 |
| Date questions (304) | 0.7964 | 0.6697 | 0.7967 | 0.7720 | — |

**Table 6. Mean score by question category, with the instruction-matched full context**

| Category | n | Full context | 2.4k | 1.3k | 0.5k |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 Lists across sessions | 282 | 0.4091 | 0.3918 | 0.3857 | 0.3535 |
| 2 Time | 321 | 0.7862 | 0.7838 | 0.7566 | 0.7247 |
| 3 Inference | 96 | 0.4524 | 0.4471 | 0.3967 | 0.3726 |
| 4 Single fact | 841 | 0.7134 | 0.7174 | 0.7092 | 0.6973 |
| 5 Adversarial | 446 | 0.8722 | 0.8789 | 0.8789 | 0.8946 |

![Figure 4](../figs/fig-4-categories.png)

*Figure 4. TBCR minus instruction-matched full context, overall and by LoCoMo category. Positive values favour TBCR.*

**Budgets above 2.4k.** To see whether a larger budget keeps raising the score, we widened the candidate pool of the unified core (80 first-stage candidates and a wider packing margin; all other settings, the answer model, effort, instruction and scorer unchanged) and set the budget to 3,000–6,000 tokens. The packing then stops at about 4k per question because the pool is exhausted, so the settings are reported by measured tokens, not by their names (Table 7). 3k: 0.6866 at 2,301 tokens per question. Within the same code path the 0.5k setting scored 0.6815 at 516 tokens, so each added token bought little, and the 2.4k setting of the route-budget implementation, which is a different retrieval path, scored 0.7051 at 2,380 tokens. The score is therefore not a simple function of context size here; the question-type budgets and packing of the earlier implementation may matter more than a larger pool, which these runs do not isolate. These runs are single passes with no confidence intervals.

**Table 7. gpt-6.2-sol, widened candidate pool, budgets above 2.4k (all 1,986 questions); reference rows use the earlier implementations**

| Setting | Input tok/q | Mean score | Held out | Abstained |
| :--- | ---: | ---: | ---: | ---: |
| Full context (date-matched) | 31,112 | 0.7050 | 0.7053 | — |
| TBCR 2.4k (route budgets) | 2,380 | 0.7051 | 0.7071 | — |
| TBCR 0.5k (unified core) | 516 | 0.6815 | 0.6798 | 264 |
| Wide pool, budget 3,000 | 2,301 | 0.6866 | 0.6850 | 258 |

**Comparison with SCR.** SCR Minimum Harness is our implementation of Algorithm 1 of stratified context reconstruction [15]: before any question it applies deterministic rules to incoming utterances and has an LLM classify the rest into governing facts (preferences, commitments, roles); for each question it places all governing facts first and appends up to ten BM25-ranked episodic utterances. Each question was an independent human turn, and the three methods shared the answer model, effort, instructions and scorer. TBCR 2.4k scored higher on 532 questions, SCR on 214, and 1,240 tied; the TBCR mean was 17.12% higher (0.7051 against 0.6020). On adversarial questions SCR scored 0.8857 and TBCR 2.4k 0.8789. The comparison holds for these two implementations and this scoring protocol; the original study also measures governing-fact coverage, which we do not.

**Cached and uncached input.** Cached tokens made up 76.88% of full-context input and 0.55% of 2.4k input. With U uncached and C cached input tokens and a cached-to-uncached price ratio r, input charges scale with U + rC. At an illustrative r = 0.10, the full-context run is 19.035M full-price-equivalent tokens and the three settings are 4.703M (−75.29%), 2.511M (−86.81%) and 1.025M (−94.61%). At r = 0 the saving equals the uncached reduction in Table 4; at r = 1 it equals the total reduction. These scenarios exclude output charges, local hardware and latency, and are not billing measurements.

Error examples are given in Appendix A.5.

### 5.2 LoCoMo with Local Models

**2.6-bpw model.** We ran all 1,986 questions on Inkling-2-Mini-Ora-2.6bpw.gguf at temperature 0 (Table 8, Figure 5). TBCR scored 40.51% (39.69% on the held-out conversations) against 37.44% for full context, with 98.23% fewer input tokens (520.7 against 29,446 per question) and 1.36× lower logged latency. By category TBCR is higher on time (43.16 against 34.53) and adversarial questions (55.61 against 35.43) and lower on lists (27.84 against 30.20), inference (13.48 against 15.01) and single-fact questions (38.81 against 44.61). Every retrieval or compression baseline scored lower. SAG-Mem-style, HippoRAG-PPR and Scalaris-style are lightweight reproductions we wrote for this study, not the original systems; LLMLingua-2 is the official model (microsoft/llmlingua-2-xlm-roberta-large-meetingbank) and SCR is the real Minimum Harness store. Devices differed between arms (the device named in each result file), so latency is indicative, not a controlled speed test. A separate Pi-harness integration with two hooks scored 29.94% at 361.6 tokens per question with the fixed system prompt byte-identical in all 1,986 requests (SHA-256 check); it is a different code path and not comparable.

**Table 8. LoCoMo, all 1,986 questions, Inkling-2-Mini-Ora-2.6bpw, temperature 0**

| Method | Score (%) | Input tok/q | Change | Latency (s/q) |
| :--- | ---: | ---: | ---: | ---: |
| TBCR | 40.51 | 520.7 | −98.23% | 0.480 |
| Full context | 37.44 | 29,446 | — | 0.652 |
| SAG-Mem-style | 28.15 | 481.2 | −98.37% | 1.605 |
| HippoRAG-PPR | 25.49 | 321.0 | −98.91% | 3.673 |
| Scalaris-style | 25.26 | 318.6 | −98.92% | 0.376 |
| SCR Minimum (real store) | 21.39 | 424.8 | −98.56% | 4.866 |
| LLMLingua-2 | 9.12 | 447.8 | −98.48% | 4.983 |

![Figure 5](../figs/fig-5-local-2p6bpw.png)

*Figure 5. LoCoMo on a 2.6-bpw local model: score, input tokens and logged latency per question for seven methods (all 1,986 questions).*

**Budget sweep on the 2.6-bpw model.** We also ran TBCR at several budgets on all 1,986 questions (Table 9). The score stayed between 38.41% and 41.34% from 154 to 1,098 tokens per question, above full context (37.44%) at every point, and the lowest value (38.41% at 154 tokens) loses mostly on list questions (18.54% against 27.84% at 0.5k). The nominal 1.3k and 2.4k settings averaged only 1,114 and 1,098 tokens: with this retrieval path the candidate pool, not the budget, limits the context, so they are not larger-context points and should not be read as a budget effect; the 1.3k run scored 38.62% and the 2.4k run 41.33% at nearly the same size; the two runs use different packing settings, so the gap is not explained by context size. A repeat of the 0.5k setting gave 40.65% at 528 tokens, against 40.51% at 521 in the main run.

**Table 9. TBCR budget sweep on Inkling-2-Mini-Ora-2.6bpw (all 1,986 questions, temperature 0); budgets are nominal, tokens are measured**

| Nominal budget | Input tok/q | Score (%) | Held out (%) | Latency (s/q) |
| :--- | ---: | ---: | ---: | ---: |
| 0.1k | 154.2 | 38.41 | 38.12 | 0.222 |
| 0.3k | 328.8 | 40.60 | 39.75 | 0.272 |
| 0.5k | 520.7 | 40.51 | 39.69 | 0.480 |
| 0.7k | 638.1 | 41.34 | 40.44 | 0.414 |
| 0.9k | 768.2 | 41.01 | 40.18 | 0.468 |
| 2.4k | 1097.9 | 41.33 | 40.03 | 0.593 |
| 1.3k | 1114.4 | 38.62 | 36.92 | 0.608 |
| Full context | 29,446 | 37.44 | — | 0.652 |

**Qwen3.6-35B-A3B and a memory-native model.** On the same backbone (Qwen3.6-35B-A3B-UD-IQ3_XXS on an RTX 4080, thinking disabled, temperature 0), TBCR scored 59.63% (60.41% held out) against 56.05% (56.43%) for full context, ahead in 10 of 10 conversations, with 500.6 against 19,668.4 input tokens per question (−97.45%) and 2.06× lower latency (Table 10, Figure 6). Scored by the same local model acting as a deterministic judge, the means were 63.04% and 61.58% (53.70% and 53.44% on categories 1–4); the judge is also the answering model, so this check shares its biases. MemT-1.0-Nano (arXiv:2610.26825), a model trained to hold memory natively, was built from its llama.cpp branch and run standalone in Q4_K_M, a higher precision than the TBCR backbone: it scored 27.41% (59.4 input tokens and 0.755 s per question, plus about 36 s of memory commit per conversation). TBCR needs no training or weight change; indexing a conversation took under 0.5 s.

**Table 10. LoCoMo on Qwen3.6-35B-A3B-UD-IQ3_XXS (temperature 0)**

| Method | Strict F1 + adv. (1,986) | Held out (1,489) | LLM judge | Input tok/q | Latency (s/q) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| TBCR | 59.63 | 60.41 | 63.04 | 500.6 | 0.298 |
| Full context | 56.05 | 56.43 | 61.58 | 19,668.4 | 0.613 |
| MemT-1.0-Nano (Q4_K_M) | 27.41 | 27.22 | — | 59.4 | 0.755 |

![Figure 6](../figs/fig-6-qwen36.png)

*Figure 6. Qwen3.6-35B-A3B backbone: LoCoMo strict F1 and LLM-judge scores, their mean, and LongMemEval-S judge accuracy.*

The ingestion cost of the official Mem0 is given in Appendix A.6.

### 5.3 LongMemEval-S

On the 500 LongMemEval-S questions (about 105,876 estimated history tokens per question) with Qwen3.6-35B-A3B-UD-IQ3_S, TBCR reached 43.00% judge accuracy (39.47% strict F1) at 711.3 input tokens per question (99.33% fewer) and 1.49 s per question (Table 11). The MemT report gives 32.6% for MemT-1.0-Nano and 37.2% for MemT-1.0-Flash; the judge, backbone and protocol may differ, so we treat this as context, not a controlled comparison. Accuracy is high where one session holds the answer and low for multi-session, temporal and preference questions, which matches the category pattern on LoCoMo. Full context was not run on this backbone.

**Table 11. LongMemEval-S by question type (LLM judge accuracy)**

| Question type | Accuracy (%) |
| :--- | ---: |
| Single session assistant | 91.07 |
| Single session user | 85.71 |
| Knowledge update | 53.85 |
| Temporal reasoning | 23.31 |
| Multi session | 21.80 |
| Single session preference | 6.67 |
| All (500) | 43.00 |

### 5.4 WikiBigEdit T1

WikiBigEdit T1 is a continual knowledge-editing stream. We store N = 10,000 sequential facts and follow the exact-match and locality protocol of wtable-lm (Kim, 2026) [16], whose EditOverlay edits a custom 103M model's output logits. Because its checkpoints are not public, we compare against its published results on all 10,000 facts. TBCR is scored on 100 evenly spaced queries (500 model calls), so these numbers are provisional (Table 12, Figure 7). Three TBCR runs are shown: the earlier identifier-gate configuration with gpt-6.2-sol at low effort, and the unified core with gpt-6.2-sol at medium effort and with the local Qwen3.6-35B-A3B at temperature 0.

**Table 12. WikiBigEdit T1 after N = 10,000 sequential facts. TBCR rows use 100 evenly spaced queries; wtable-lm rows are published values on all 10,000 facts (Kim, 2026). Locality is the raw exact-match score. Indexing times come from different hardware (RTX 4080 for TBCR, T4 for wtable-lm) and different operations.**

| Method | Update EM | Rephrase EM | Persona EM | Locality | First 10% | Index ms/fact | Input tok/q |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TBCR + gpt-6.2-sol, earlier gate (low) | 100.0 | 98.0 | 93.0 | 75.0 | 100.0 | 0.37 | 134.4 |
| TBCR unified + gpt-6.2-sol (medium) | 99.0 | 93.0 | 86.0 | 85.0 | 100.0 | 1.01 | 76.8 |
| TBCR unified + Qwen3.6-35B-A3B | 100.0 | 96.0 | 93.0 | 91.0 | 100.0 | 0.99 | 85.9 |
| wtable-lm T + EditOverlay | 99.9 | 97.4 | 89.9 | 98.2 | 99.6 | 12.0 | 0 |
| wtable-lm T, full fine-tuning | 34.3 | 23.8 | 17.6 | 0.0 | — | — | — |
| wtable-lm B, LoRA | 23.9 | 16.0 | 9.4 | 0.4 | — | — | — |

![Figure 7](../figs/fig-7-wikibigedit.png)

*Figure 7. WikiBigEdit T1 exact-match accuracy, locality and early-fact retention. TBCR uses 100 sampled queries; wtable-lm is evaluated on all 10,000 facts. Overall is the mean of update, rephrase, persona and locality.*

Retrieval itself is accurate: for the earlier configuration, Recall@1 was 100.0%, 98.0% and 99.0% (Recall@3 100.0%, 99.0% and 100.0%) for update, rephrase and persona queries. That configuration matched or exceeded the published EditOverlay on update (100.0 against 99.9), rephrase (98.0 against 97.4), persona (93.0 against 89.9) and first-10% retention (100.0 against 99.6); the unified runs were slightly lower on rephrase and persona. Locality is where TBCR is weaker: raw keep rates of 75%, 85% and 91% against 98.2%. For the first run, 92% of locality prompts were left unchanged by the memory path, so part of the gap reflects sampling variance of the API answers on identical prompts; the deterministic local run kept 91%. Full context over 10,000 facts (about 200,679 tokens per query) did not fit on a single 16 GB GPU for the local model. The paradigms are complementary: a logit overlay adds no prompt tokens, while TBCR needs no pretraining or logit access and works with any API model.

### 5.5 Input Volume, Cost and Latency

Figure 8 summarizes input per query for the unified configuration. Reductions range from about 97% to more than 99.9% depending on how long the history is. Retrieval adds local compute: roughly 19–28 ms per query on the fact store, and the logged end-to-end latency per question was lower than full context on the two local backbones (Section 5.2). Per-stage times, p95 latency and peak VRAM were not collected systematically, and no end-to-end speedup is claimed for the frontier API runs, whose latency was not measured.

![Figure 8](../figs/fig-8-tokens.png)

*Figure 8. Average input tokens per query, TBCR unified configuration against full context, on a log scale. Overall is the geometric mean. Full-context counts for LongMemEval-S and WikiBigEdit are estimates.*

### 5.6 Single-Turn Coding Check on TB4

TB4 here means 17 terminal-bench tasks from the frontier-harness-eval collection in our manifest. A Harbor task pairs an instruction and an isolated environment with a verifier [14]. Each trial starts with empty memory and one user instruction, so no earlier turn can supply evidence and retrieval is never exercised. We ran TBCR Harness and Codex CLI 0.172.0 with gpt-6.2-sol at medium effort, twice per task per harness: 68 formal trials, each independently graded, with two preliminary runs recorded separately. The two harnesses use different system instructions and tool definitions (Appendix A.2), so this checks end-to-end operation, and elapsed time (including setup and grading) does not estimate a retrieval effect.

**Table 13. TB4 passes and mean elapsed time per trial. Percentages give the change from Codex within each split.**

| Task split | Codex passes | TBCR Harness passes | Codex mean (s) | TBCR Harness mean (s) |
| :--- | ---: | ---: | ---: | ---: |
| Development | 5/10 | 6/10 (+20.00%) | 374.1 | 348.1 (−6.95%) |
| Held out | 8/24 | 7/24 (−12.50%) | 460.5 | 313.8 (−31.87%) |

The five development tasks and twelve held-out tasks were scored separately. Over the 24 held-out pairs matched by task and repetition, TBCR Harness scored higher in three, Codex in four, and 17 tied. Two Codex development runs exited with status 1 and received zero; both are included. Neither token usage nor cost was measured in this experiment.

## 6 Discussion and Limitations

The measurements support bounded retrieval as a way to cut input by 92–99% on dialogue recall and fact-store tasks while staying close to full context on a frontier model and above it on two local models. The frontier results show a trade: the largest setting matches full context, and each reduction in budget costs score, mostly on questions whose answer is spread over several sessions. Retrieval-only memory is weakest on lists, inference and locality.

Limits of the measurements that were made:

- Each condition has one answer per question, and most benchmarks use one answering model; the paired intervals describe variation across questions, not across runs, and the three LoCoMo settings were chosen by the authors after development runs.
- WikiBigEdit results come from a 100-query sample; wtable-lm values are published figures on all 10,000 facts, and the first TBCR run's locality is affected by API sampling variance.
- The local-model baselines other than LLMLingua-2, SCR and MemT-1.0-Nano are our reproductions, run on devices that differ between arms; latency is indicative only.

Not measured:

- The date instruction, routing vocabulary and prompts were developed for English dialogue QA. Transfer to other domains and languages needs independent evaluation.
- No component ablations, per-stage timings, p95 latency or peak VRAM were collected, so the contribution of each stage and the cost per query are not isolated.
- TB4 never exercises retrieval, and no experiment measures whether an agent recovers an earlier coding decision after an intervening task.

Planned measurements, not yet run: per-stage latency and memory over all LoCoMo conversations on a pinned GPU; ablations that remove reranking, query expansion, per-question budgets, and each retrieval channel, scored on the held-out conversations with a categorized error analysis by two blinded raters; and a multi-turn coding benchmark of 12 held-out tasks in which the final instruction depends on an earlier decision, comparing full-turn input with turn-boundary TBCR inside the same harness, three repetitions each.

## 7 Conclusion

TBCR rebuilds context once per human turn from source excerpts selected by local encoders. On LoCoMo with gpt-6.2-sol it matched an instruction-matched full-context baseline (0.7051 against 0.7050) with 92.35% fewer input tokens, and scored 0.6815 with 98.34% fewer at the smallest setting. It scored above full context on two local models and above a standalone memory-native model, reached 99–100% update exact match on WikiBigEdit T1 in a provisional sample, and ran a single-turn coding check with the harness. Its weaknesses are list and inference questions and locality, and its effect on coding across turns remains to be measured.

## References

- [1] Liu, N. F., et al. (2024). Lost in the Middle: How Language Models Use Long Contexts. Transactions of the Association for Computational Linguistics, 12, 157–173. https://aclanthology.org/2024.tacl-1.9/
- [2] Jiang, Y., Brbic, M., & Moor, M. (2026). RECAP: Training Long-horizon LLM Agents with Context Compaction. arXiv:2611.31258. https://arxiv.org/abs/2611.31258
- [3] Packer, C., et al. (2023). MemGPT: Towards LLMs as Operating Systems. arXiv:2310.08560. https://arxiv.org/abs/2310.08560
- [4] Lee, K.-H., Chen, X., Furuta, H., Canny, J., & Fischer, I. (2024). A Human-Inspired Reading Agent with Gist Memory of Very Long Contexts. Proceedings of ICML, PMLR 235, 26396–26415. https://proceedings.mlr.press/v235/lee24c.html
- [5] Pan, Z., et al. (2025). On Memory Construction and Retrieval for Personalized Conversational Agents. arXiv:2502.05589. https://arxiv.org/abs/2502.05589
- [6] Huang, J., Cai, Y., Li, X., Zhang, Z., & Shi, J. Q. (2026). ContextFact: Remembering Facts in Context for Long-Term Conversational Agents. arXiv:2611.29155. https://arxiv.org/abs/2611.29155
- [7] Wu, Y., Liang, X., Wang, X., Huang, Y., & Wu, Y. (2026). SAG-Mem-1.0 Technical Report. arXiv:2611.33124. https://arxiv.org/abs/2611.33124
- [8] Liu, S., et al. (2026). From Memory Access to Evidence Sufficiency: Diagnosing and Addressing Demand–Evidence Misalignment. arXiv:2611.32088. https://arxiv.org/abs/2611.32088
- [9] Maharana, A., et al. (2024). Evaluating Very Long-Term Conversational Memory of LLM Agents. Proceedings of ACL, 13851–13870. https://aclanthology.org/2024.acl-long.747/
- [10] Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 4(1–2), 1–174. https://doi.org/10.1561/1500000019
- [11] intfloat. e5-large-v2 [Model card]. Hugging Face. https://huggingface.co/intfloat/e5-large-v2
- [12] Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. Proceedings of ACM SIGIR, 758–759. https://doi.org/10.1145/1571941.1572114
- [13] Beijing Academy of Artificial Intelligence. bge-reranker-v2-m3 [Model card]. Hugging Face. https://huggingface.co/BAAI/bge-reranker-v2-m3
- [14] Harbor. Task format and verifier. https://docs.harborframework.com/tasks/overview
- [15] Abeke, O., Mohammad, R., & Mahmoud, H. (2026). Beyond similarity retrieval: governance fidelity, consistency, and minimality in long-term conversational memory. International Journal of Data Science and Analytics, 22, 328. https://doi.org/10.1007/s41060-026-01290-8
- [16] Kim, Y. (2026). A Language Model Architecture Whose Initial Weights an LLM Can Write as Code. Preprints. DOI: 10.20944/preprints202611.3172.v1. https://www.preprints.org/manuscript/202611.3172

## Appendix A. Model Instructions and Input Accounting

### A.1 LoCoMo answer generation with gpt-6.2-sol (Section 5.1)

Each question was a separate model request with no answer-time tools or prior QA history. The system instruction below was common to all methods. A single user message held the evidence, a blank line, and “Question:” followed by the question.

```text
Answer the question in the shortest exact phrase possible (no full sentences) based on the conversation evidence provided. For yes/no 'Would...' questions, start with 'Likely yes' or 'Likely no'. Verify the exact speaker/entity; if the evidence has no relevant information for that person/entity, reply with exactly: No information available
```

Full context supplied the entire dated transcript; TBCR supplied selected utterances with speaker and session date; SCR supplied governing facts followed by up to ten BM25-ranked episodic passages and marked quoted material as evidence. On the same 304 questions every method appended the following instruction (the unified 0.5k run triggers it by question prefix); the other 1,682 used the common instruction alone. The first full-context usage run did not include it.

```text
For time questions, anchor the speaker's words to that session's date: 'last Friday' -> 'The Friday before 15 July 2023'; 'last week' -> 'The week before 15 July 2023'; 'last weekend' -> 'The weekend before 15 July 2023'; 'yesterday' -> '14 July 2023'; 'last year' -> '2022'; 'next month' -> 'August 2023'. Otherwise give the date as 'D Month YYYY'.
```

SCR also used a separate LLM instruction at indexing time, before any QA: for utterances the rules left over, the classifier identified explicitly stated identities, preferences, constraints, commitments and roles, kept the speaker and source text, and returned structured facts. It was not sent to the answering model. Token totals: full context 61,788,128 (47,503,616 cached); 2.4k 4,726,346 (25,856 cached); 1.3k 2,511,338; 0.5k 1,025,125. No component-wise counts were taken, and none were collected for SCR indexing or answering.

### A.2 TB4 coding trials (Section 5.6)

TBCR Harness used the following fixed system instruction in all 34 of its trials.

```text
You are a coding agent working in a Linux container. Use the shell tool to inspect files, edit them and run commands. When the task for this turn is complete, reply with a short final answer and do not call any tool.
```

Both harnesses received the same Harbor task for a given pair, starting with empty conversation memory. TBCR declared one shell tool; later requests kept the current turn's model replies, returned reasoning items, tool calls and shell output. Codex CLI 0.172.0 used its native instructions and built-in tool definitions, with project instructions, skills and external tools disabled. An offline preflight identified built-ins including command execution and patch editing; the production audit checked history retention without recording every transmitted request, so a verbatim production Codex prompt is unavailable. Input can grow across tool calls even with a single human prompt.

### A.3 Data splits and scoring protocol

The QA release is LoCoMo-10 [9]: development conversation IDs 26, 30 and 41; evaluation IDs 42, 43, 44, 47, 48, 49 and 50. Answers are paired by conversation ID and zero-based question index. Retrieval settings and the ten SCR indexes were frozen before scoring. The TB4 manifest fixes the model, reasoning effort, five development tasks and twelve held-out tasks, two repetitions per harness, and independent grading.

### A.4 Local-model prompt template (Section 5.2)

The following template was used for all arms of the local LoCoMo runs.

```text
Answer the question based ONLY on the conversation below. If the answer is not mentioned, reply 'Not mentioned'. Reply with only the short factual answer.

{retrieved_excerpts}

Question: {question}
Short Answer: 
```

A low-confidence hint appended after {retrieved_excerpts} when the top adjusted reranker score was below 1.0 did not help on conversation 26 with an earlier TBCR version (31.08% to 29.01%), and was not used in the reported runs.

```text
Note: Retrieval confidence is low; if the exact answer is not explicitly stated in the excerpts above, reply 'Not mentioned'.
```

### A.5 Error examples (Section 5.1)

**Error examples.** Two held-out list questions show different failure modes. For the sport John liked besides basketball (conversation 43, question 11, zero-based) the reference and full-context answer were “surfing” and TBCR abstained; the evidence spans sessions 1–3, which is consistent with a coverage failure, although the prediction alone does not show that the selector omitted it. For Nate’s turtle count (conversation 42, question 69) TBCR answered “Three turtles” and full context “Three”; token F1 gives the former 0.6667 despite the correct count. These examples illustrate mechanisms, not their prevalence; a categorized error analysis is planned (Section 6).

### A.6 Mem0 ingestion (Section 5.2)

**Mem0 ingestion.** Running the official mem0ai 2.2.1 on one LoCoMo conversation (conv-26) with the same local backbone took 956.4 s across 75 add calls, and the extraction step returned no valid memories (0 stored) with this local reasoning model, so we report only the ingestion cost and do not compare its answer accuracy.
