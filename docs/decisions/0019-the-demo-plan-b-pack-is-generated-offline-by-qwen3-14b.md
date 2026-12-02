# 0019. The demo plan B pack is generated offline by qwen3-14b

- Status: Accepted
- Date: 2026-12-02

## Context

The demo plan B (LOG-24) is a pack of 20 Markdown notes, 5 per area, each with a base ENEM question and three pre-generated derived questions, so the SR2 demo works without live generation. The pack was meant to come from the minimum model, `qwen3:1.7b`, but it kept only about 12% of its items through the generator's checks, and `llama3.2:3b` kept 3 of 24 on 8 base questions. Neither could give 5 full triples per area. Julia decided (2026-12-02, issue #52) to generate the pack with a larger model, and chose the app-catalog Qwen that already generates the training dataset ([0007](0007-derived-questions-are-sibling-items-generated-with-qwen3-14b.md)), because the app generates with Qwen.

## Decision

- The committed pack in `data/plan-b/` is generated offline by `qwen/qwen3-14b` through OpenRouter with `geracao.py gerar`, with the same checks as before, and written by `geracao.py planb` (whose default model is now `qwen/qwen3-14b`).
- Each note names the model above its derived questions and marks them as synthetic.
- The demo still never calls a model live for the pack, and `qwen3:1.7b` stays the minimum model for the live part and the benchmark.
- The derived questions are reviewed by a person before the demo.

## Consequences

- The pack no longer shows what the minimum model produces; the benchmark (`bench`) is what speaks for the minimum hardware.
- Regenerating the pack needs an OpenRouter key and a little credit (330 API calls for 107 generations this time).
