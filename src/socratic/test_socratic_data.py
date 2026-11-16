"""Testes do preparo do SocraticChat. Rode com: python3 -m unittest -v (dentro de training/socratic/)."""

import unittest

import socratic_data as sd
import plausibility


def sharegpt(*pairs):
    turns = []
    for q, a in pairs:
        turns.append({"from": "human", "value": q})
        turns.append({"from": "gpt", "value": a})
    return {"conversations": turns}


GOOD = sharegpt(("What makes plants green, do you think?", "Chlorophyll."),
                ("And why would chlorophyll absorb red light?", "Because of its electron structure."))


class Prepare(unittest.TestCase):
    def test_invert_turns_socratic_questions_into_tutor_turns(self):
        ex = sd.invert(sd.turns_of(GOOD))
        roles = [m["role"] for m in ex["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "user", "assistant"])
        self.assertEqual(ex["messages"][2]["content"], "What makes plants green, do you think?")
        self.assertEqual(ex["messages"][3]["content"], "Chlorophyll.")
        self.assertEqual(ex["messages"][0]["content"], sd.SYSTEM_PROMPT)

    def test_messages_format_is_also_read(self):
        record = {"messages": [{"role": "user", "content": "q?"}, {"role": "assistant", "content": "a"}]}
        self.assertEqual(sd.turns_of(record), [("socratic", "q?"), ("answer", "a")])

    def test_unknown_format_is_counted_not_raised(self):
        _, stats = sd.prepare([{"text": "x"}], seed=1)
        self.assertEqual(stats["unrecognized"], 1)

    def test_filters(self):
        self.assertTrue(sd.keep(sd.turns_of(GOOD)))
        one = sharegpt(("What makes plants green, do you think?", "Chlorophyll."))
        self.assertFalse(sd.keep(sd.turns_of(one)), "precisa de duas perguntas")
        statement = sharegpt(("Tell me about photosynthesis now.", "ok"), ("And why would chlorophyll absorb red light?", "x"))
        self.assertFalse(sd.keep(sd.turns_of(statement)), "pergunta sem interrogação")

    def test_split_is_by_conversation_and_stable(self):
        splits, stats = sd.prepare([GOOD, GOOD], seed=7)
        self.assertEqual(stats["kept"], 1)
        self.assertEqual(stats["duplicates"], 1)
        cid = sd.conversation_id(sd.turns_of(GOOD))
        self.assertEqual(sd.split_of(cid, 7), sd.split_of(cid, 7))

    def test_split_ratios_are_close_to_90_5_5(self):
        counts = {"train": 0, "validation": 0, "test": 0}
        for i in range(20000):
            counts[sd.split_of(f"c{i}", 1)] += 1
        self.assertAlmostEqual(counts["train"] / 20000, 0.90, delta=0.01)
        self.assertAlmostEqual(counts["test"] / 20000, 0.05, delta=0.01)

    def test_plausibility_sample_is_seeded(self):
        splits, _ = sd.prepare([GOOD], seed=1)
        examples = [e for rows in splits.values() for e in rows]
        a = sd.plausibility_sample(examples, 1, seed=3)
        self.assertEqual(a, sd.plausibility_sample(examples, 1, seed=3))
        self.assertEqual(a[0]["pergunta_tutor"], "And why would chlorophyll absorb red light?")
        self.assertEqual(a[0]["contexto_aluno"], "Chlorophyll.")


class Plausibility(unittest.TestCase):
    def test_score_and_gate(self):
        rows = [{"plausivel": "1"}] * 6 + [{"plausivel": "não"}] * 4
        r = plausibility.score(rows)
        self.assertEqual((r["rate"], r["meetsTarget"]), (0.6, True))

    def test_incomplete_sheet_does_not_pass(self):
        r = plausibility.score([{"plausivel": "1"}, {"plausivel": ""}])
        self.assertFalse(r["meetsTarget"])


class FingerprintTest(unittest.TestCase):
    def test_changes_with_data(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "train.jsonl"
            f.write_text('{"a": 1}\n')
            first = sd.fingerprint(f)
            self.assertEqual(first, sd.fingerprint(f))
            f.write_text('{"a": 2}\n')
            self.assertNotEqual(first, sd.fingerprint(f))


if __name__ == "__main__":
    unittest.main()
