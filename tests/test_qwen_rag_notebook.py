"""Exercise the Colab cells without external services, GPUs or private datasets."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.verification import query_comparison as abc


NB = Path(__file__).resolve().parents[1] / "notebooks/Qwen3_4B_RAG_ABC_Colab.ipynb"
CELLS = {c["id"]: "".join(c["source"]) for c in json.loads(NB.read_bytes())["cells"]
         if c["cell_type"] == "code"}


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.ns = {}
        for name in ("settings", "imports", "prompts"):
            exec(CELLS[name], self.ns)

    def test_cells(self):
        for name, code in CELLS.items():
            if name != "install":
                compile(code, name, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        self.assertFalse(self.ns["TESTI_BASLAT"] or self.ns["CANLI_ARAMA"])
        self.assertEqual(self.ns["WEB_ADET"], 10)
        self.assertEqual(self.ns["parse_output"]("queries", '{"queries":["a","b"]}'), (["a","b"],"ok"))
        self.assertEqual(self.ns["parse_output"]("claims", '{"claims":["a","b","c","d"]}')[1],
                         "invalid_count")

    def test_context(self):
        fields = self.ns["query_fields"]
        meta = " | speaker: Reporter | date: 2020-01-01"
        text = "Ada Smith won on 23 May 2019."
        self.assertEqual(fields(text + meta), {"claim": text})
        self.assertEqual(fields("I won last year." + meta), dict(
            claim="I won last year.", speaker="Reporter", context_date="2020-01-01"))
        quote = 'Ada Smith said "I won in 2019."'
        self.assertEqual(fields(quote + meta), {"claim": quote})
        self.assertEqual(json.loads(self.ns["messages"]("queries", text + meta)[1]["content"]),
                         {"claim":text})
        self.assertIn(text, self.ns["messages"]("claims", text)[1]["content"])

    def test_saved_report_without_matches(self):
        from src.verification.sources import SourceRegistry
        registry = SourceRegistry.from_file(NB.parents[1] / "configs/verification_sources.json")
        with TemporaryDirectory() as tmp:
            case = dict(spec=dict(id="av:1", claim="Example claim", domains=[], plan=abc.plans("Example claim", [])),
                        arms={k:dict(evidence=[], urls=[], fetch_report=[]) for k in abc.ARMS})
            self.ns.update(OUT=Path(tmp), abc=abc, registry=registry, cases=[case], web_ids=["av:1"],
                           TESTI_BASLAT=True, CANLI_ARAMA=True)
            code = CELLS["web-scores"]
            self.ns["annotations_for"] = lambda ids: {"av:1":dict(questions=[])}
            exec(code[code.index("def print_table"):], self.ns)
            exec(CELLS["review"], self.ns)
            metrics = json.loads((Path(tmp) / "web_metrics.json").read_bytes())
            self.assertEqual(metrics["summary"]["B"]["url_hit_at_5"], dict(n=0, mean=None))
            self.assertEqual(metrics["summary"]["A"]["empty"]["mean"], 1)
            self.assertEqual(self.ns["manual"]["A"]["direct_hit_at_5"]["mean"], 0)
