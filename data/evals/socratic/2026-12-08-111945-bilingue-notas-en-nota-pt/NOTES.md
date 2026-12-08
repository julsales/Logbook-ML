# Avaliação do modelo socrático com e sem o modelo, 2026-12-08

- Logbook-ML: bc78f6cf5a25e1ee95abfed0615c9845de12b4e6
- Comando: NOME=bilingue-notas-en-nota-pt src/socratic/avaliar.sh --com logbook-socratic-bilingual:teste --idioma en --nota outro
- SHA-256 do socratic-eval.json: 1872cf1b0a82bb0d07749349c164fc9a245b156fa9ec32f4c32a34b97f72aa0b
- Modelos, cenários, semente e temperatura: veja "manifest" em socratic-eval.json.
- O aluno é roteirizado (uma mensagem fixa, ou tirada do enunciado com --busca), então o resultado é sintético.
