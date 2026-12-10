# Engenharia de Software

## **Definição de Engenharia de Software:**

- Investigação e proposta de soluções para desenvolver sistemas de software complexos e de grande porte de forma produtiva e com qualidade. Surgiu como resposta às demandas desafiadoras enfrentadas na produção desses sistemas.

## **Início da Engenharia de Software:**

- O termo foi usado pela primeira vez na Conferência da OTAN em 1968, reconhecendo as dificuldades únicas enfrentadas na produção de sistemas complexos. Isso marcou o reconhecimento da necessidade de uma abordagem disciplinada e sistemática para desenvolver software.

## **Áreas de Estudo em Engenharia de Software:**

1. **Engenharia de Requisitos:** Compreende atividades como especificação, análise, documentação e validação dos requisitos do sistema, garantindo que atendam às necessidades dos clientes.
2. **Projeto de Software:** Define os principais componentes e interfaces do sistema, estabelecendo a arquitetura e estrutura geral.
3. **Construção de Software:** Envolve a implementação do sistema, considerando algoritmos, estruturas de dados, ferramentas e padrões de codificação.
4. **Testes de Software:** Verifica se o programa produz os resultados esperados, incluindo testes manuais e automatizados para garantir a qualidade.
5. **Manutenção de Software:** Inclui atividades corretivas, preventivas, adaptativas e evolutivas, garantindo a eficácia contínua do software ao longo do tempo.
6. **Gerência de Configuração:** Controla as versões do código-fonte e facilita a recuperação de versões antigas, garantindo integridade e rastreabilidade.
7. **Gerência de Projetos:** Envolve negociação de contratos, gerenciamento de recursos humanos, riscos e outras atividades para garantir o sucesso do projeto.
8. Processos de Desenvolvimento de Software: Define as atividades para a construção do sistema, incluindo modelos como Waterfall, Espiral e Ágil, cada um com abordagens diferentes.
9. Modelagem de Software: Usa representações de alto nível para facilitar a compreensão, documentação e manutenção do sistema.
10. Qualidade de Software: Considera atributos internos e externos que determinam a qualidade do software, como correção, robustez e modularidade.
11. Prática Profissional: Engloba aspectos éticos, certificações, regulamentação e educação na área de engenharia de software.
12. Aspectos Econômicos: Incluem retorno de investimento, monetização do software e escolha adequada de licenças, considerando questões financeiras e comerciais.

## **Tipos ABC de Sistemas:**

- Sistemas C (Casuais): Pequenos e não críticos, desenvolvidos por um ou dois engenheiros, muitas vezes descartáveis e sem grande importância estratégica.
- Sistemas B (Business): Importantes para uma organização, beneficiam-se das práticas de engenharia de software e podem se tornar ativos valiosos quando bem desenvolvidos.
- Sistemas A (Acute): Críticos, com alto risco associado a falhas, podendo ter impacto significativo em termos de vidas humanas ou financeiras. Geralmente requerem certificações e especificações formais, estando fora do escopo de um curso padrão de engenharia de software.

## Requisitos de Software

- Requisitos: o que o software precisa fazer para atender seus clientes com qualidade de serviço
- Engenharia de Requisitos: atividades onde os requisitos de um sistema são **especificados**, **analisados**, **documentados** e **validados**.

## Requisitos Funcionais vs Não Funcionais

### Funcionais

- **É o que o sistema deve fazer**
    - Inclui funcionalidades ou serviços que o sistema possui

### Não Funcionais

- **É como um sistema deve operar**
    - São as características arquiteturais do programa
    - Em quais “restrições” e qualidade de serviço ele irá ser feito

**Exemplos de Requisitos não funcionais:**

- Desempenho: Tempo de resposta médio de até 1 segundo
- Disponibilidade: estar no ar 99.99% do tempo
- Capacidade: armazenar dados de 1M de clientes
- Tolerância a falhas: continuar operando se São Paulo cair XD
- Segurança: Proteção contra vazamento de dados durante a troca de mensagens entre agências
- Privacidade: não armazenar localização dos usuários
- Interoperabilidade: se integrar com os sistemas do BACEN (banco do Brasil)
- Manutenibilidade: Incidentes devem ser analisados e solucionados em até 24h
    - Ps: sistemas legados (ou desatualizados) podem demorar muito mais e usar muito mais recursos
- Usabilidade: Acessível através de smartphones e tablets

## Construção de software

- Implementação (codificação) do sistema
    - Algumas preocupações:
    - Algoritmos e estruturas de dados
    - Ferramentas: IDEs, depuradores, etc
    - Bibliotecas e frameworks
    - Padrões de nome

## Testes de software

- Verificam se um programa apresenta um resultado esperado, ao ser executado com casos de teste
    - Podem ser manuais ou automatizados (nosso foco)

### Verificação x Validação

Verificação: estamos implementando o sistema corretamente?

- De acordo com os requisitos e especificações

Validação: estamos implementando o sistema correto?

- O sistema que os clientes querem / precisam
- Testes de aceitação com os usuários

### Manutenção de Software

- Correção
    - Correção de bugs já existentes
- Preventiva
    - Previne que novos problemas apareçam. Também melhora a confiabilidade ou oferece uma estrutura melhor para futuras manutenções
    - Ex: Y2K bug, na virada de século
- Adaptativa
    - Adaptação no software para acomodar as constantes mudanças ocorridas em seu ambiente externo
- Refactoring
    - Mudanças no código e/ou nas variáveis, não pode ser feito ao mesmo tempo que as outras manutenções
- Evolutiva
    - Modificações não previstas no documento de requisitos original do software.
