"""Exercise the Colab cells without external services, GPUs or private datasets."""
import ast
import json
from statistics import mean
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
from tqdm import tqdm

from src.verification import query_comparison as abc


NB = Path(__file__).resolve().parents[1] / "notebooks/Qwen3_4B_RAG_ABC_Colab.ipynb"
CELLS = {c["id"]: "".join(c["source"]) for c in json.loads(NB.read_bytes())["cells"]
         if c["cell_type"] == "code"}


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.ns = {}
        for name in ("settings", "imports", "prompts", "pairing", "checks", "runner", "scores", "reports"):
            exec(CELLS[name], self.ns)
        self.ns.update(np=np, tqdm=tqdm, mean=mean)
        exec(CELLS["semantic"][CELLS["semantic"].index("def semantic_scores"):], self.ns)
        exec(CELLS["inference"].split("@torch.inference_mode")[0],self.ns)

    def test_cells(self):
        for name, code in CELLS.items():
            if name != "install":
                compile(code, name, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        self.assertFalse(self.ns["TESTI_BASLAT"] or self.ns["CANLI_ARAMA"])
        self.assertEqual(self.ns["WEB_ADET"], 10)
        self.assertEqual(self.ns["parse_output"]("queries", '{"evidence":"b","event":"a"}'), (["a","b"],"ok"))
        self.assertEqual(self.ns["parse_output"]("claims", '{"claims":["a","b","c","d"]}')[1],
                         "invalid_count")
        self.assertEqual(self.ns["parse_output"]("claims", '{"claims":[]}'), ([], "ok"))
        self.assertEqual(self.ns["parse_output"]("claims", '{"claims":["main","extra"]}'),
                         (["main","extra"],"ok"))
        self.assertEqual(self.ns["parse_output"]("queries", '{"event":"missing evidence"}')[1], "invalid_schema")

    def test_context(self):
        fields = self.ns["query_fields"]
        meta = " | speaker: Reporter | date: 2020-01-01"
        text = "Ada Smith won on 23 May 2019."
        self.assertEqual(fields(text + meta), {"claim": text})
        self.assertEqual(fields("I won last year." + meta), dict(
            claim="I won last year.", speaker="Reporter", resolved_time="2019"))
        self.assertEqual(fields("It happened yesterday." + meta)["resolved_time"], "2019-12-31")
        quote = 'Ada Smith said "I won in 2019."'
        self.assertEqual(fields(quote + meta), {"claim": quote})
        self.assertEqual(json.loads(self.ns["messages"]("queries", text + meta)[1]["content"]),
                         {"claim":text})
        self.assertIn(text, self.ns["messages"]("claims", text)[1]["content"])

    def test_resume_config_serialized_hashes(self):
        model = CELLS["model"]
        exec(model[model.index("def configure"):model.index("model = tokenizer")], self.ns)
        with TemporaryDirectory() as tmp:
            self.ns.update(OUT=Path(tmp), BATCH=4, DTYPE="bf16", transformers=Mock(__version__="test"),
                           HASHES={"claims":("a","b")}, pairs={}, jobs={"claims":[("id","input")]})
            self.assertEqual(self.ns["configure"](),self.ns["configure"]())
            self.ns["jobs"]["claims"][0] = ("id","different")
            with self.assertRaises(ValueError):
                self.ns["configure"]()

    def test_checks(self):
        assess = self.ns["assessed"]
        def query(event, evidence):
            return assess("queries","The port carried 80,000 passengers last year. | date: 2019-07-30",
                          json.dumps(dict(event=event,evidence=evidence)))
        self.assertEqual(query("Port 80000 passengers 2018","port passenger report")["status"], "ok")
        for bad in ("2019 port report","2018 port 500","2018 February report"):
            result = query("port passengers 2018",bad)
            self.assertEqual(result["status"],"partial")
            self.assertEqual(result["roles"],dict(event="port passengers 2018",evidence=None))
        self.assertEqual(query("port report 2018","2018 report port")["predicted"],["port report 2018"])
        self.assertFalse(query("port 2017","records 2022")["predicted"])
        self.assertEqual(query("port 2017","records 2018")["roles"],dict(event=None,evidence="records 2018"))
        self.assertEqual(query("port 2018",None)["predicted"],["port 2018"])
        self.assertEqual(assess("queries","port","{\"evidence\":\"records\"}")["predicted"],["records"])
        self.assertFalse(assess("claims","The port was closed in 2014.",
                                '{"claims":["The port was closed since 2014."]}')["predicted"])
        ref = "Ava did not vote in 2018."
        pred = "Kay voted in 2019."
        flags = self.ns["review_claim"]([ref],[pred],{t:np.ones(1) for t in (ref,pred)})
        for key in ("negation_review","actor_review","number_review","time_review"):
            self.assertTrue(flags[key])

    def test_chain_pairing_and_no_reference_in_retry(self):
        claims = [dict(id=f"d{i}",source="AVeriTeC-DCE",output=[f"Hidden target {i}."]) for i in range(15)]
        queries = [dict(id=f"q{i}",input=f"hidden target {i} | date: 2019-01-01") for i in reversed(range(15))]
        links = self.ns["match_pairs"](dict(claims=claims,queries=queries))
        self.assertEqual(links,{f"d{i}":f"q{i}" for i in range(15)})
        with self.assertRaises(ValueError):
            self.ns["match_pairs"](dict(claims=claims,queries=queries+queries))
        with TemporaryDirectory() as tmp:
            inputs = {k:dict(predicted=["Primary only","secondary"]) for k in links}
            inputs["d0"]["predicted"] = []
            def fake(task,batch,hints=None,*,thinking):
                self.assertEqual(task,"queries")
                self.assertEqual({text for _,text in batch},{"Primary only"})
                self.assertNotIn("Hidden",str(hints))
                raw = "malformed" if hints is None else '{"event":"event","evidence":"records"}'
                return [dict(id=rid,run_hash="run",task=task,thinking=thinking,batch_seconds_per_item=1,
                             **self.ns["assessed"](task,text,raw)) for rid,text in batch]
            gen = Mock(side_effect=fake)
            self.ns.update(OUT=Path(tmp),BATCH=15,generate_batch=gen,RUN_HASH="run")
            results = self.ns["run_chain"](inputs,links,"thinking_off")
            self.assertEqual(results["d0"]["status"],"missing_primary")
            self.assertEqual(results["d1"]["first_attempt"]["status"],"invalid_json")
            self.assertEqual(results,self.ns["run_chain"](inputs,links,"thinking_off"))
            self.assertEqual(gen.call_count,2)
            other = self.ns["run_chain"](inputs,links,"thinking_on")
            self.assertEqual(gen.call_count,4)
            self.assertTrue(other["d1"]["thinking"])
            self.assertFalse(results["d1"]["thinking"])
            inputs["d2"]["predicted"] = ["changed"]
            with self.assertRaises(ValueError):
                self.ns["run_chain"](inputs,links,"thinking_on")

    def test_only_decode_final_answer(self):
        tok = Mock()
        tok.convert_tokens_to_ids.side_effect = {"<think>":1,"</think>":2}.__getitem__
        tok.decode.return_value = '{"claims":[]}'
        final = self.ns["final_answer"]
        self.assertIsNone(final([1,3,4],tok,True))
        self.assertIsNone(final([1,3],tok,False))
        tok.decode.assert_not_called()
        for ids,mode in [([1,3,2,5,6],True),([3,2,5,6],True),([5,6],False)]:
            self.assertEqual(final(ids,tok,mode),'{"claims":[]}')
            tok.decode.assert_called_with([5,6],skip_special_tokens=True)

    def test_retry_can_only_replace_invalid_role(self):
        text = "A port reopened."
        for initial,retry,expected in [
            ({"event":"port 2023","evidence":"port records"}, {"event":"port open","evidence":"replacement"},
             {"event":"port open","evidence":"port records"}),
            ({"event":"port open","evidence":"port records 2023"}, {"event":"replacement","evidence":"open port"},
             {"event":"port open","evidence":None}),
            ({"event":"port open","evidence":"port records 2023"}, None,
             {"event":"port open","evidence":None})]:
            def row(obj):
                return dict(id="r",batch_seconds_per_item=1,**self.ns["assessed"]("queries",text,json.dumps(obj)))
            self.ns["generate_batch"]=Mock(side_effect=[[row(initial)],[row(retry)]])
            output = self.ns["generate_checked"]("queries",[("r",text)],True)[0]
            self.assertEqual(output["roles"],expected)
            self.assertEqual(output["batch_seconds_per_item"],2)

    def test_evidence_only_keeps_its_role(self):
        r = self.ns["assessed"]("queries","Port data",'{"event":"port 2023","evidence":"port records"}')
        scored = self.ns["scored_row"]("queries",dict(id="p",input="Port data",source="sample",
            output=["port records"]),r,{"port records":np.ones(1)})
        self.assertIsNone(scored["roles"]["event"])
        self.assertEqual(scored["qwen_metrics"]["first_query_f1"],0)
        self.assertEqual(scored["qwen_metrics"]["best_query_f1"],1)
        self.assertEqual(scored["qwen_metrics"]["partial_rate"],1)

    def test_all_pairs_scored_even_on_failure(self):
        links = {f"d{i}":f"q{i}" for i in range(15)}
        data = {k:[] for k in ("claims","queries")}
        records = {k:{} for k in data}
        chain = {}
        for cid,qid in links.items():
            for task,rid,target in [("claims",cid,"Ada won"),("queries",qid,"result")]:
                data[task].append(dict(id=rid,source="test",input="Ada won",output=[target]))
                records[task][rid] = dict(status="ok",issues=[],raw="",predicted=[target])
            chain[cid] = records["queries"][qid]
        records["claims"]["d0"]["predicted"] = []
        chain["d0"] = dict(status="missing_primary",predicted=[],issues=[],raw="")
        vectors = {t:np.ones(1) for t in ("result","Ada won")}
        report,_,paired = self.ns["evaluate"](data,records,chain,links,vectors)
        self.assertEqual(len(paired),15)
        self.assertEqual(report["chain"]["missing_primary"],1)
        for key in ("best_query_f1","reference_coverage_cosine"):
            self.assertAlmostEqual(report["chain"]["delta"][key],-1/15)

    def test_paired_comparison_uses_ids_and_keeps_empty_cases(self):
        def experiment(values):
            def metrics(x):
                return {"empty_rate":int(not x),"matched_f1":x}
            rows = [dict(id=i,task=t,qwen_metrics=metrics(x))
                    for t in ("claims","queries") for i,x in values]
            chain = [dict(claim_id=i,chain_metrics=metrics(x),control_metrics=metrics(1))
                     for i,x in values]
            return {},rows,chain
        runs = {"thinking_off":experiment([("a",0),("b",.5)]),
                "thinking_on":experiment([("b",.25),("a",.75)])}
        comparison = self.ns["paired_summary"](runs)
        for key in ("claims","queries","chain"):
            self.assertEqual(comparison[key]["metrics"]["matched_f1"]["delta"],.25)
            self.assertEqual(comparison[key]["both_nonempty_metrics"]["matched_f1"]["delta"],-.25)
        runs["thinking_on"] = experiment([("b",.25)])
        with self.assertRaises(ValueError):
            self.ns["paired_summary"](runs)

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
