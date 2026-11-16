# 2026-11-10 — Downloading the Socratic model turns on Socratic mode

The maintainer decided that the Socratic model is one of the two downloadable predictive models of the ML track, and that downloading it is what turns on Socratic mode, replacing the fallback to the current instruction.

- App: Settings → AI and Chat → Predictive models lists the Socratic model next to the ENEM model. It is pulled through Ollama (`hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M`), is allowlisted with `ai.AllowModel` without joining the chat catalog, and shows "Not published yet" until `socratic.Published` is set. Without it the Socratic mode button is disabled with a hint; with it, Socratic turns in note chat and general chat use it.
- Evaluation: `logbook-ml socratic-eval` compares the model with the base `qwen3:1.7b` under the same Socratic instruction on 60 stratified 2024 scenarios (valid turn, leakage, Portuguese, exact McNemar) and writes the blind A/B sheet for the 1–5 rating.
