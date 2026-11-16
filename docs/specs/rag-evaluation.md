# RF08 — RAG evaluation

Issue #122 / LOG-19 evaluates the ENEM question retriever and General Chat separately. The offline `logbook-ml` commands reuse the production retrievers and general-chat service in a dedicated experiment workspace. They do not download models, change retrieval ordering, or add an LLM judge.

## Corpus and relevance contracts

- Version 40 ENEM queries and 20 General Chat queries as JSONL. Each has a unique id/query, relevant source ids, corpus fingerprint, real/synthetic provenance, explicit human-review flag and rater id.
- The committed templates are synthetic candidates, not a completed human benchmark. They have no relevance labels and cannot produce academic metrics until reviewed by the team.
- `rag-eval -prepare` exports the full embedded corpus for annotation, without model requests or ranked suggestions. Reviewers judge relevance independently of the retriever's preferred answers. Revising a query does not change its synthetic origin.
- ENEM ids come from RF01. Versioned chat chunk identity hashes source kind, normalized managed relative file path, occurrence index, title and text. Distinct files and repeated chunks within a file remain distinct. Rebuilding the same source-file inventory with different SQLite ids preserves identities; moving the workspace root does too. Renaming/reimporting files under different managed paths changes the inventory and requires annotation review. Missing or ambiguous source identities fail closed. Raw source paths are not exported in aggregate reports.
- Unembedded records are outside the evaluation snapshot. Import and finish embedding the entire selected corpus first; inventory counts must be checked before annotation. ENEM questions remain outside General Chat.

## Metrics

- Hit@8 is the fraction of queries with at least one human-relevant result in the first eight results.
- MRR averages the reciprocal position of the first relevant result in the full eligible production ranking; missing relevant results score zero. General RAG retains its production exclusion of nonpositive similarities. The UI limits remain 8 by default, capped at 20 for chat and 50 for ENEM.
- Retrieval targets apply separately to both corpora: Hit@8 >= 0.80 and MRR >= 0.50.
- Both raters judge each of the 20 generated chat answers. Faithfulness passes for an answer only when both raters mark it faithful; report disagreements. Target: >= 0.80 (at least 16/20).
- Citation precision uses `turn-reference-human-alignment-v2`: supported displayed references divided by all displayed references, averaged across both raters. Retrieved context (`sources`), displayed turn references (`cited_sources`), and references humans align to answer claims are distinct. The aggregate reports their counts; human-aligned counts sum both sheets. Retrieved-only context is outside the precision denominator. Every displayed reference requires judgment; no references means precision zero.
- A positive reference judgment requires a verbatim answer claim (`sentence`) and a verbatim excerpt of that reference's captured source (`source_excerpt`). Validation checks both excerpts against the correct texts and rejects missing/duplicate/uncaptured source identities. Humans must still judge whether the excerpt supports the claim; substring matching alone is not semantic proof. Unaligned references receive `false`.
- This protocol measures turn-reference support after independent human alignment. It does not measure model-produced inline citation accuracy, attribution of every claim, or claim coverage; the app does not emit guaranteed sentence-level citation markers. Reaching this proxy target must not be reported as proof of inline citation accuracy. Both raters remain independent; no LLM judge is used.
- Answer relevance is the mean of the 40 ratings on a closed 1–5 scale. Target: >= 4. Citation-precision target: >= 0.80.

## Evidence and execution

- A run records revision, model ids, corpus sizes/fingerprints, query and pre-prompt fingerprints, rankings and provenance. Generated answers are synthetic even when the sources are real.
- The local evidence bundle contains the exact contexts captured from production General Chat and generated answers, plus two CSV judgment sheets. Keep these files under ignored `ml/experiments/`; never put their content in logs or aggregate reports.
- Fingerprints detect changed/replayed evidence; they do not authenticate human reviewers or certify truthful labels. Two distinct people must independently fill the sheets.
- Runs freeze the citation protocol version. Earlier protocol bundles/CSV layouts cannot be scored as the current protocol; generate new evidence and fresh independent sheets. Older artifacts remain untouched.
- Incomplete/stale labels, duplicate ids, unknown corpus ids, missing citation judgments, invalid ratings and failed retrieval/generation withhold the aggregate. Output files are never overwritten.
- Tooling/tests can be complete while the academic benchmark remains pending. Only actual Ollama execution and completed human judgments support target-achievement claims. See `ml/docs/rag/README.md`.
