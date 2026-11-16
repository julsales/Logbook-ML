import json
import unittest
from pathlib import Path

from models import FEATURE_NAMES, ValidityClassifier


class ParityTest(unittest.TestCase):
    """O Python dá as mesmas previsões que o código Go do app."""

    def test_same_predictions_as_go(self):
        data = json.loads((Path(__file__).parent / "testdata" / "parity.json").read_text())
        self.assertEqual(len(data["models"]), 3)
        for m in data["models"]:
            c = ValidityClassifier(m["classifier"])
            self.assertEqual(m["classifier"]["featureNames"], FEATURE_NAMES)
            for x, p, inv in zip(data["features"], m["proba"], m["invalid"]):
                got_inv, got_p = c.invalid(x)
                self.assertAlmostEqual(got_p, p, places=12, msg=m["classifier"]["family"])
                self.assertEqual(got_inv, inv)


class NextTagTest(unittest.TestCase):
    def test_counts_existing_releases(self):
        import tempfile

        from registry import next_tag

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(next_tag("enem", root), "v1")
            (root / "enem-v1").mkdir()
            (root / "enem-v3").mkdir()
            (root / "socratico-v7").mkdir()
            self.assertEqual(next_tag("enem", root), "v4")
            self.assertEqual(next_tag("socratico", root), "v8")


if __name__ == "__main__":
    unittest.main()
