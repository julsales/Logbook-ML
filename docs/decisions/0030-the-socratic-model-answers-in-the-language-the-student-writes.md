# 0030. The Socratic model answers in the language the student writes

- Status: Accepted
- Date: 2026-12-08

## Context

[0029](0029-the-socratic-model-trains-on-portuguese-conversations-generated-from-enem-questions.md) trained the Socratic model only on Portuguese conversations, and the evaluation counted a reply as valid only if it was in Portuguese. The app's prompts (system prompt and Socratic instruction) are in English and the app's language follows the operating system, so a student may write in English. Julia asked (2026-12-08) for the tutor to work well in both English and Portuguese, replying in the language the student writes.

## Decision

- The tutor replies in the student's language. The automatic score now checks that the reply is in the student's language (`languageMatch`), not that it is in Portuguese; the Portuguese evaluation is unchanged.
- English material comes from translating the text-only ENEM questions with DeepSeek V4.1 Flash on OpenCode Go (`src/socratic/traduzir_enem.py`, output `data/enem-en/`, same format as `data/enem/`). Passages already in English or Spanish stay as they are; a translation is kept only if it has 5 options, reads as English and keeps every number of the original.
- `gerar_dialogos.py --idioma en` (and `--busca --idioma en`) generates English conversations with the same rules as the Portuguese ones. In the retrieval format the sources are the translated questions, as an English-speaking student's notes would be.
- In about 20% of the note-format conversations of each language (`--outro-idioma`), the note is in the other language: an English student with a Portuguese question, and the reverse. Without these, the model could learn to answer in the note's language instead of the student's.
- A reply that copies the correct option of either version of the question (original or translated) counts as revealing the answer.
- The model trains on the four sets together (Portuguese and English, note and retrieval formats). The evaluation runs once per language against the same base model: `avaliacao.py --idioma en` (English student, English question), `--idioma en --nota outro` (English student, Portuguese question) and `--busca --idioma en`. Each writes its own report and blind sheet.
- Batch generation checks the OpenCode Go quota before starting and stops when the API starts billing the pay-as-you-go balance (`--permitir-saldo` overrides it), and DeepSeek's reasoning is off by default (`--raciocinio none`), which costs about three times fewer tokens.

## Consequences

- The training set roughly doubles, and so does the training time.
- The English data are translated and synthetic: the translation itself is not reviewed by a person, and the language check is a function-word count, so a short mixed-language reply can be misjudged.
- Conversations with a Portuguese note and an English tutor share few words with the note, so the "tied to the question" check uses the words of both versions.
- The blind human rating (0029) still decides promotion; an English blind sheet comes out of the English evaluation.
