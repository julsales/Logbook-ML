# Treinamento do modelo socrático (RF09)

Ainda não implementado. Este é o lugar do pipeline de treino do modelo socrático, que não compartilha código com o app e por isso fica fora do Logbook.

Plano, conforme `specs/features/ml-track.md` (Frente B) no Logbook:

1. Preparar o `facat/Socratic` (cópia do SocraticChat), invertendo os papéis: o modelo aprende a fazer a próxima pergunta do tutor.
2. Checar plausibilidade em 100 perguntas amostradas (meta ≥ 60% funcionam como pergunta de tutor).
3. Filtrar e dividir por conversa em treino/validação/teste 90/5/5 (cerca de 4.214 conversas).
4. Ajustar o `Qwen3-1.7B` com QLoRA.
5. Exportar em GGUF `Q4_K_M` e publicar em `hf.co/julsales/logbook-socratic-qwen3-1.7b`. O app baixa pelo Ollama a tag `hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M` (`socratic.ModelID` em `internal/ml/socratic/socratic.go` no Logbook). Depois de publicar, mude `socratic.Published` para `true` no Logbook.

A avaliação com e sem o modelo continua sendo o comando `logbook-ml socratic-eval` do Logbook; o resultado vai para `../../evals/socratic/`.
