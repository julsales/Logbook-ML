import sqlite3
import tempfile
import unittest
from pathlib import Path

import migrar_do_logbook


class MigrarDoLogbookTest(unittest.TestCase):
    def test_copies_data_and_store_and_rewrites_artifact_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp).resolve()
            logbook, repo = tmp / "Logbook", tmp / "logbook-ml"
            exp = logbook / "ml" / "experiments"
            old = exp / "mlflow"
            (old / "artifacts").mkdir(parents=True)
            (exp / "labelled.jsonl").write_text("local\n")
            (exp / "same.txt").write_text("igual\n")
            (exp / "other.txt").write_text("do logbook\n")
            (repo / "data").mkdir(parents=True)
            (repo / "data" / "same.txt").write_text("igual\n")
            (repo / "data" / "other.txt").write_text("daqui\n")
            with sqlite3.connect(old / "mlflow.db") as conn:
                conn.execute("CREATE TABLE experiments (artifact_location TEXT)")
                conn.execute("CREATE TABLE runs (artifact_uri TEXT)")
                conn.execute("CREATE TABLE model_versions (source TEXT)")
                conn.execute("INSERT INTO experiments VALUES (?)", ((old / "artifacts" / "enem").as_uri(),))
                conn.execute("INSERT INTO runs VALUES (?)", ((old / "artifacts" / "enem" / "r1").as_uri(),))
                conn.execute("INSERT INTO model_versions VALUES (?)", ("models:/m/1",))

            differ = migrar_do_logbook.main(["--logbook", str(logbook), "--repo", str(repo)])

            self.assertTrue((old / "mlflow.db").exists(), "a origem não pode ser apagada")
            self.assertEqual((repo / "data" / "labelled.jsonl").read_text(), "local\n")
            self.assertEqual((repo / "data" / "other.txt").read_text(), "daqui\n")
            self.assertEqual(differ, [repo / "data" / "other.txt"])
            self.assertFalse((repo / "data" / "mlflow").exists())
            new = repo / "mlruns"
            with sqlite3.connect(new / "mlflow.db") as conn:
                self.assertEqual(conn.execute("SELECT artifact_location FROM experiments").fetchone()[0],
                                 (new / "artifacts" / "enem").as_uri())
                self.assertEqual(conn.execute("SELECT artifact_uri FROM runs").fetchone()[0],
                                 (new / "artifacts" / "enem" / "r1").as_uri())
                self.assertEqual(conn.execute("SELECT source FROM model_versions").fetchone()[0], "models:/m/1")


if __name__ == "__main__":
    unittest.main()
