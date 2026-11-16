import unittest

from log_run import KINDS, flatten


class FlattenTest(unittest.TestCase):
    def test_numbers_bools_and_text(self):
        m, p = flatten({"kappa": 0.68, "meetsTarget": True, "model": "qwen3:4b", "n": 3}, "agreement")
        self.assertEqual(m, {"agreement.kappa": 0.68, "agreement.meetsTarget": 1.0, "agreement.n": 3.0})
        self.assertEqual(p, {"agreement.model": "qwen3:4b"})

    def test_list_items_named_by_identity(self):
        m, _ = flatten({"results": [{"family": "logistic", "test": {"f1": 0.66}},
                                    {"family": "knn", "test": {"f1": 0.61}}]}, "validity")
        self.assertEqual(m["validity.results.logistic.test.f1"], 0.66)
        self.assertEqual(m["validity.results.knn.test.f1"], 0.61)

    def test_rows_with_model_and_split(self):
        m, _ = flatten([{"model": "qwen3:4b", "split": "dev", "formatRate": 0.97}], "derive")
        self.assertEqual(m["derive.qwen3:4b/dev.formatRate"], 0.97)

    def test_scalar_lists_become_params(self):
        m, p = flatten({"disagreements": ["item-001", "item-007"]}, "agreement")
        self.assertEqual(m, {})
        self.assertEqual(p["agreement.disagreements"], "item-001,item-007")

    def test_every_kind_has_reports(self):
        for kind, (experiment, files) in KINDS.items():
            self.assertTrue(experiment.startswith("logbook-"), kind)
            self.assertTrue(files and all(f.endswith(".json") for f in files), kind)


if __name__ == "__main__":
    unittest.main()
