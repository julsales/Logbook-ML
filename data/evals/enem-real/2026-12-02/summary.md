# Avaliação com geração real (provisória)

Rótulos de um juiz de IA, não de pessoas. Protocolo fixado na issue #62 (LOG-56) antes de gerar. Medido uma vez.

- Bases na medida principal: 123; candidatas: 615; válidas pelo juiz: 194
- Limiar fixo: 0.1773
- **Medida principal** (válida da escolhida menos média das candidatas): 0.132 [0.067, 0.195]
  - válida da escolhida 0.447, média das candidatas 0.315
- AUC dentro da base (pares válida x inválida, 358 pares): 0.740 [0.669, 0.804]
- Bases servidas sem fallback (escolhida abaixo do limiar): 0.260 [0.187, 0.341]; válidas entre elas: 0.719 [0.562, 0.865]
- Com 3 candidatas sorteadas (123 bases): 0.095 [0.041, 0.152]
- Critério de sucesso (extremo inferior > 0): ATINGIDO
- Juiz, segundoJuiz (substituído pelo DeepSeek): 40 itens, concordância 0.525, kappa 0.191, válidas 13 (principal) contra 30
- Juiz, segundoJuizDeepSeek: 40 itens, concordância 0.875, kappa 0.731, válidas 13 (principal) contra 16
- Juiz, juizPrincipalDeNovo: 30 itens, concordância 0.933, kappa 0.865, válidas 12 (principal) contra 14
