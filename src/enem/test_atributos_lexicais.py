import unittest

import atributos_lexicais as al

BASE = {"id": "b1", "area": "humanas", "year": 2022,
        "stem": "A industrialização transformou as cidades europeias no século XIX e alterou o trabalho.\nO texto sugere que:",
        "alternatives": ["uma mudança", "uma permanência", "um acaso", "um mito", "uma lenda"], "answerKey": "A"}


def item(comando="O texto indica que a industrialização trouxe:", chave="B", alts=None, area="humanas"):
    return {"itemId": "i1", "baseId": "b1", "area": area, "question": comando, "derivedKey": chave,
            "alternatives": alts or ["Uma queda do trabalho.", "Mudanças nas cidades europeias.", "Um acaso.", "Um mito.", "Uma lenda."]}


def valor(vetor, nome):
    return vetor[al.NOMES.index(nome)]


class AtributosTest(unittest.TestCase):
    def test_tamanho_bate_com_os_nomes(self):
        self.assertEqual(len(al.atributos(item(), BASE)), len(al.NOMES))

    def test_comando_cortado_e_pergunta(self):
        v = al.atributos(item(comando="Qual foi a consequência da"), BASE)
        self.assertEqual(valor(v, "cmd_pendente"), 1.0)
        self.assertEqual(valor(al.atributos(item(comando="Qual foi a consequência?"), BASE), "cmd_termina_pergunta"), 1.0)

    def test_negacao_no_comando(self):
        self.assertEqual(valor(al.atributos(item(comando="Todas as opções são verdadeiras, EXCETO:"), BASE), "cmd_tem_negacao"), 1.0)

    def test_resposta_apoiada_no_texto(self):
        v = al.atributos(item(), BASE)
        self.assertGreater(valor(v, "resp_apoio_no_texto"), valor(v, "alt_apoio_no_texto"))
        self.assertGreater(valor(v, "resp_apoio_diferenca"), 0)

    def test_resposta_mais_longa(self):
        alts = ["Curta.", "Uma resposta bem mais longa que todas as outras alternativas juntas.", "Um.", "Dois.", "Tres."]
        self.assertEqual(valor(al.atributos(item(alts=alts), BASE), "resp_mais_longa"), 1.0)

    def test_alternativas_duplicadas(self):
        alts = ["Um acaso.", "Um acaso.", "Outro.", "Mais um.", "Fim."]
        self.assertEqual(valor(al.atributos(item(alts=alts), BASE), "alt_duplicadas"), 1.0)

    def test_area_e_posicao(self):
        v = al.atributos(item(chave="E", area="matematica"), BASE)
        self.assertEqual(valor(v, "area_matematica"), 1.0)
        self.assertEqual(valor(v, "posicao_gabarito"), 1.0)

    def test_aumentar_junta_ao_vetor_e_descarta_sem_item(self):
        linhas = [{"itemId": "i1", "baseId": "b1", "features": [0.1, 0.2]}, {"itemId": "sem", "baseId": "b1", "features": [0]}]
        saida = al.aumentar(linhas, [item()], [{"question": BASE}])
        self.assertEqual(len(saida), 1)
        self.assertEqual(len(saida[0]["features"]), 2 + len(al.NOMES))


if __name__ == "__main__":
    unittest.main()
