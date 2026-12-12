"""Offline integrity checks and an optional CPU smoke test of the Colab cells."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks/FLAN_T5_Researcher_Colab.ipynb"
CELLS = {c["id"]: "".join(c["source"]) for c in json.loads(NB.read_bytes())["cells"]
         if c["cell_type"] == "code"}


def local_bytes(name):
    return (ROOT / name).read_bytes().replace(b"\r\n", b"\n")


class ResearcherTests(unittest.TestCase):
    def test_notebook_inputs(self):
        for name, code in CELLS.items():
            if name != "install":
                compile(code, name, "exec")
        for name in ("scripts/researcher_data.py", "configs/researcher_v1.json"):
            self.assertIn(sha256(local_bytes(name)).hexdigest(), CELLS["bootstrap"])

    def test_grouped_split(self):
        plan = json.loads(local_bytes("configs/researcher_v1.json"))
        held = set(plan["validation_groups"])
        all_groups = set()
        for source, size, count in [("xclaim", 2395, 240), ("dce", 273, 27), ("averitec", 2251, 225)]:
            rows = plan[source]
            self.assertEqual(len({r[0] for r in rows}), size)
            self.assertEqual(len(rows), size)
            self.assertEqual(sum(r[1] in held for r in rows), count)
            all_groups.update(r[1] for r in rows)
        self.assertTrue(held <= all_groups)
        self.assertEqual(sum(len(r[2]) for r in plan["averitec"]), 4016)
        self.assertEqual(sum(len(r[2]) for r in plan["dce"]), 308)

    @unittest.skipUnless(os.environ.get("RESEARCHER_SMOKE") == "1",
                         "Set RESEARCHER_SMOKE=1 with notebook dependencies and cached data.")
    def test_cpu_training(self):
        import torch
        from transformers import T5Config, T5ForConditionalGeneration
        cache = ROOT / "artifacts/researcher"
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            shutil.copytree(cache / "raw", work / "raw")
            for name in ("scripts/researcher_data.py", "configs/researcher_v1.json"):
                (work / Path(name).name).write_bytes(local_bytes(name))
            shutil.copyfile(ROOT / "data/averitec/flan_cache/flan-t5-base-7bcac57.json",
                            work / "tokenizer.json")
            ns = dict(WORK=work, DRIVE=Path(tmp) / "drive", USE_BF16=False)

            def run(*names):
                for name in names:
                    exec(compile(CELLS[name], name, "exec"), ns)

            threads = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, threads)
            torch.set_num_threads(2)
            run("settings", "bootstrap", "data", "tokenize")
            self.assertEqual((len(ns["train_data"]), len(ns["val_data"])), (4427, 492))
            # Verify the optional ZIP produces exactly the same two hashes, too.
            shutil.copyfile(cache / "researcher_v1.zip", Path(tmp) / "researcher_v1.zip")
            ns["QUICK_TEST"] = True
            ns["EPOCHS"] = 2
            ns["ACCUM"] = 2
            run("bootstrap", "data", "tokenize", "run-state")
            tiny = T5Config(vocab_size=len(ns["tokenizer"]), d_model=32, d_ff=64, num_heads=2,
                            d_kv=16, num_layers=1, num_decoder_layers=1, decoder_start_token_id=0,
                            pad_token_id=0, eos_token_id=1)
            with patch.object(T5ForConditionalGeneration, "from_pretrained",
                              return_value=T5ForConditionalGeneration(tiny)):
                run("model")
            callback = ns["CompletedCheckpoint"]
            on_save = callback.on_save

            def interrupt(*args, **kwargs):
                on_save(*args, **kwargs)
                raise InterruptedError("simulated runtime disconnect")

            with patch.dict(os.environ, {"ACCELERATE_USE_CPU": "true"}):
                with patch.object(callback, "on_save", interrupt), self.assertRaises(InterruptedError):
                    run("training")
                self.assertTrue(ns["last_checkpoint"]().endswith("checkpoint-3"))
                self.assertFalse(ns["DONE"].exists())
                ns["model"] = T5ForConditionalGeneration(tiny)
                run("training")
            self.assertTrue(ns["DONE"].exists())
            self.assertEqual(json.loads(ns["DONE"].read_bytes())["steps"], 6)
            ns["model"] = T5ForConditionalGeneration.from_pretrained(ns["BEST"])
            ns["MAX_TARGET"] = 8  # Bound the random model's generation time.
            run("training", "generation", "evaluation", "demo")
            self.assertEqual(Counter(r["source"] for r in ns["predictions"]),
                             {"xclaim_en": 2, "averitec_dce": 2, "averitec": 2})
            self.assertEqual(ns["scores"]("A || B", "a || b")["word_f1"], 1.0)
            self.assertTrue((ns["OUT"] / "metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
