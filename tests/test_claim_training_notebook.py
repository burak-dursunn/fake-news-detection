"""Offline regression checks for the claim-only Colab notebook. No model is loaded."""
import ast
from collections import Counter
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/FLAN_T5_Iddia_Cikarma_Colab.ipynb"
CELLS = {cell["id"]: "".join(cell["source"]) for cell in json.loads(NOTEBOOK.read_bytes())["cells"]
         if cell["cell_type"] == "code"}


def functions(cell, names, ns):
    selected = [n for n in ast.parse(CELLS[cell]).body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=selected, type_ignores=[]), cell, "exec"), ns)


class ClaimNotebookTests(unittest.TestCase):
    def test_manual_start(self):
        for name, code in CELLS.items():
            if name != "kurulum":
                compile(code, name, "exec")
        ns = {}
        exec(CELLS["ayarlar"], ns)
        self.assertIs(ns["EGITIMI_BASLAT"], False)
        exec(CELLS["training"], ns)
        self.assertIsNone(ns["model"])

    def test_claim_metrics(self):
        samples = [dict(id=i, source=src, input="A rainy day", output=["A", "B"], target_text="A || B")
                   for i, src in enumerate(["mCLAN", "mCLAN", "CED-1K", "AVeriTeC-DCE"])]
        ns = dict(re=re, Counter=Counter, val_rows=samples, SOURCES=sorted({s["source"] for s in samples}))
        functions("puanlar", {"words", "key", "parts", "word_f1", "score_row", "summarize", "evaluate_texts"}, ns)
        rows, summary = ns["evaluate_texts"](["A || B", "A || B", "C || C", ""])
        self.assertEqual(summary["macro_f1"], 1/3)
        self.assertEqual(summary["overall"]["word_f1"], .5)
        self.assertTrue(rows[2]["duplicate_rate"])
        self.assertTrue(rows[3]["empty_rate"])
        self.assertEqual(ns["score_row"](samples[0], "A rainy day")["gain_vs_copy"], 0)
        with self.assertRaises(ValueError):
            ns["evaluate_texts"](["A || B"])

    def test_last_complete_checkpoint(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            ns = dict(CHECKPOINTS=Path(temp))
            functions("state", {"last_checkpoint"}, ns)
            self.assertIsNone(ns["last_checkpoint"]())
            for i in (5, 10, 20):
                folder = Path(temp) / f"checkpoint-{i}"
                folder.mkdir()
                for name in ["trainer_state.json", "model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"]:
                    (folder / name).touch()
                if i != 20:
                    (folder / "complete.txt").write_text(str(i))
            self.assertEqual(ns["last_checkpoint"](), str(Path(temp) / "checkpoint-10"))


if __name__ == "__main__":
    unittest.main()
