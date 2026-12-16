"""Offline contract checks for Qwen3 evaluation. No weights, Colab or Drive needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


NB = Path(__file__).resolve().parents[1] / "notebooks/Qwen3_4B_Researcher_Colab_Test.ipynb"
CELLS = {c["id"]: "".join(c["source"]) for c in json.loads(NB.read_bytes())["cells"]
         if c["cell_type"] == "code"}


class QwenTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ns = {}
        exec(CELLS["settings"], self.ns)
        self.assertFalse(self.ns["TESTI_BASLAT"])
        self.ns["ROOT"] = tmp.name
        for name in ("imports", "prompts", "scores"):
            exec(compile(CELLS[name], name, "exec"), self.ns)

    def test_format(self):
        parse = self.ns["parse_output"]
        self.assertEqual(parse("claims", '{"claims": []}'), ([], "ok"))
        self.assertEqual(parse("queries", '{"queries": []}'), ([], "invalid_count"))
        self.assertEqual(parse("claims", '{"queries": ["text"]}'), ([], "invalid_schema"))
        self.assertEqual(parse("claims", '{"claims": [null]}'), ([], "invalid_item"))
        self.assertEqual(parse("claims", '{"claims": ['), ([], "invalid_json"))
        values, status = parse("queries", '{"queries": ["x","x"]}')
        self.assertEqual((values, status), (["x", "x"], "ok"))

    def test_one_to_one(self):
        score = self.ns["score"]
        row = {"output": ["Red", "Blue"], "input": "Text"}
        self.assertEqual(score("claims", row, ["Blue", "Red"])["matched_f1"], 1)
        repeated = score("claims", row, ["Red", "Red"])
        self.assertEqual(repeated["matched_f1"], .5)
        self.assertEqual(repeated["duplicate_rate"], 1)
        self.assertEqual(score("claims", row, [])["matched_f1"], 0)
        self.assertEqual(score("queries", row, ["X"]*3 + ["Blue"])["best_query_f1"], 0)

    def test_inputs_and_resume(self):
        for name, code in CELLS.items():
            if name != "install":
                compile(code, name, "exec")
        record = dict(id="av:1", source="averitec", input="input", output=["gold"], generated="baseline")
        self.ns["FLAN"]["queries"].parent.mkdir(parents=True)
        for task, path in self.ns["FLAN"].items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "uyuşmuyor"):
            exec(CELLS["data"], self.ns)
        self.ns["HASHES"] = {task: [self.ns["digest"]([{k:record[k] for k in fields}])
                                    for fields in (("id","source","input","output"), ("id","generated"))]
                             for task in ("queries","claims")}
        exec(CELLS["data"][CELLS["data"].index("samples = "):], self.ns)
        self.assertEqual(self.ns["jobs"]["queries"], [("av:1","input")])
        messages = str(self.ns["messages"]("queries", "input"))
        self.assertNotIn("gold", messages)
        self.assertNotIn("baseline", messages)
        self.ns["OUT"].mkdir(parents=True)
        self.ns.update(RUN_HASH="test", BATCH=1)
        from tqdm import tqdm
        self.ns["tqdm"] = tqdm
        code = CELLS["inference"]
        exec(code[code.index("def run_task"):code.index("if TESTI_BASLAT:")], self.ns)
        calls = []

        def generate(task, batch):
            calls.append(batch)
            return [dict(id=rid, task=task, run_hash="test", status="ok") for rid, _ in batch]

        self.ns["generate_batch"] = generate
        run = self.ns["run_task"]
        self.assertEqual(run("queries"), run("queries"))
        self.assertEqual(len(calls), 1)
        self.ns["RUN_HASH"] = "changed"
        with self.assertRaises(ValueError):
            run("queries")


if __name__ == "__main__":
    unittest.main()
