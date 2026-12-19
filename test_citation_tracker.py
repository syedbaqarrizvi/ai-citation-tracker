"""Tests for citation_tracker. Run with:  python -m unittest -v

The API tests use a small local server that returns documented response shapes,
so no API key or internet connection is needed.
"""
import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import citation_tracker as ct

OPENAI = {
    "model": "gpt-6-luna",
    "output": [
        {"type": "web_search_call", "status": "completed",
         "action": {"type": "search", "queries": ["best dentist dubai"],
                    "sources": [{"type": "url", "url": "https://www.acmedental.ae/"},
                                {"type": "url", "url": "https://rivalclinic.com/"},
                                {"type": "url", "url": "https://guide.example.org/top"}]}},
        {"type": "message", "role": "assistant", "content": [{
            "type": "output_text",
            "text": "Top picks include Acme Dental and Rival Clinic. Acme is known for implants.",
            "annotations": [
                {"type": "url_citation", "url": "https://guide.example.org/top", "title": "Guide", "start_index": 0, "end_index": 10},
                {"type": "url_citation", "url": "https://www.acmedental.ae/implants", "title": "Acme", "start_index": 11, "end_index": 20},
            ]}]},
    ],
}
ANTHROPIC = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
    "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 20},
    "content": [
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "best dentist dubai"}},
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [
            {"type": "web_search_result", "url": "https://rivalclinic.com/", "title": "Rival", "encrypted_content": "x", "page_age": None},
            {"type": "web_search_result", "url": "https://news.example.net/a", "title": "News", "encrypted_content": "y", "page_age": None},
        ]},
        {"type": "text", "text": "Rival Clinic is often recommended. ", "citations": [
            {"type": "web_search_result_location", "url": "https://rivalclinic.com/", "title": "Rival",
             "cited_text": "Rival Clinic", "encrypted_index": "z"}]},
        {"type": "text", "text": "Many patients also like smaller practices.", "citations": None},
    ],
}
PERPLEXITY = {
    "model": "perplexity/sonar",
    "output": [
        {"type": "search_results", "queries": ["q"], "results": [
            {"id": 1, "title": "Acme", "url": "https://acmedental.ae/about", "snippet": "s", "source": "web"},
            {"id": 2, "title": "Rival", "url": "https://blog.rivalclinic.com/x", "snippet": "s", "source": "web"},
            {"id": 3, "title": "Unused", "url": "https://unused.example.com/", "snippet": "s", "source": "web"},
        ]},
        {"type": "message", "role": "assistant", "status": "completed", "content": [
            {"type": "output_text", "text": "ACME DENTAL is popular [web:1]. Rival too [web:2][web:1].", "annotations": []}]},
    ],
}
CONFIG = {
    "brand": {"name": "Acme Dental", "aliases": ["Acme"], "domains": ["acmedental.ae"]},
    "competitors": [{"name": "Rival Clinic", "domains": ["rivalclinic.com"]}, {"name": "Nobody", "domains": ["nobody.com"]}],
    "prompts": ["best dentist in dubai", "dental implants dubai"],
}


class Handler(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        Handler.calls.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        path = self.path.split("?")[0]
        if path == "/v1/responses":
            out = OPENAI if body.get("input") != "fail" else None
        elif path == "/v1/messages":
            out = ANTHROPIC
        elif path == "/v1/agent":
            out = PERPLEXITY
        else:
            out = None
        if out is None:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error": "boom"}')
            return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class ParseTests(unittest.TestCase):
    def test_parse_openai(self):
        a = ct.parse_openai(OPENAI)
        self.assertIn("Acme Dental", a.text)
        self.assertEqual(a.citations, ["https://guide.example.org/top", "https://www.acmedental.ae/implants"])
        self.assertEqual(len(a.sources), 3)

    def test_parse_anthropic(self):
        a = ct.parse_anthropic(ANTHROPIC)
        self.assertEqual(a.text, "Rival Clinic is often recommended. Many patients also like smaller practices.")
        self.assertEqual(a.citations, ["https://rivalclinic.com/"])
        self.assertEqual(a.sources, ["https://rivalclinic.com/", "https://news.example.net/a"])
        self.assertEqual(a.model, "claude-opus-5-5")

    def test_parse_anthropic_search_error_block(self):
        data = dict(ANTHROPIC, content=[{"type": "web_search_tool_result", "tool_use_id": "s",
                                         "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}},
                                        {"type": "text", "text": "No results."}])
        a = ct.parse_anthropic(data)
        self.assertEqual((a.text, a.sources), ("No results.", []))

    def test_parse_perplexity_markers(self):
        a = ct.parse_perplexity(PERPLEXITY)
        self.assertEqual(a.citations, ["https://acmedental.ae/about", "https://blog.rivalclinic.com/x"])
        self.assertEqual(len(a.sources), 3)


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.brand = ct.Entity.from_config(CONFIG["brand"])
        self.comps = [ct.Entity.from_config(c) for c in CONFIG["competitors"]]

    def test_domains(self):
        self.assertTrue(ct.on_domain("https://www.acmedental.ae/x", ["acmedental.ae"]))
        self.assertTrue(ct.on_domain("https://blog.acmedental.ae/", ["https://www.acmedental.ae/"]))
        self.assertFalse(ct.on_domain("https://notacmedental.ae/", ["acmedental.ae"]))

    def test_names_whole_words(self):
        self.assertTrue(self.brand.mentioned("I like ACME  dental a lot"))
        self.assertTrue(self.brand.mentioned("Acme's clinic"))
        self.assertFalse(self.brand.mentioned("Acmeville clinic"))

    def test_score(self):
        s = ct.score(ct.parse_openai(OPENAI), self.brand, self.comps)
        self.assertEqual((s["mentioned"], s["cited"], s["citation_rank"]), (1, 1, 2))
        self.assertEqual(s["competitors_mentioned"], "Rival Clinic")
        self.assertEqual(s["competitors_cited"], "")
        self.assertEqual(s["cited_domains"], "guide.example.org acmedental.ae")
        s2 = ct.score(ct.parse_anthropic(ANTHROPIC), self.brand, self.comps)
        self.assertEqual((s2["mentioned"], s2["cited"], s2["citation_rank"]), (0, 0, ""))
        self.assertEqual(s2["competitors_cited"], "Rival Clinic")


class SummaryTests(unittest.TestCase):
    def test_summarize(self):
        rows = [
            {"date": "2026-12-01", "run_id": "A", "engine": "openai", "prompt": "p1", "mentioned": "1", "cited": "0",
             "citation_rank": "", "competitors_mentioned": "Rival Clinic", "cited_domains": "x.com", "error": ""},
            {"date": "2026-12-01", "run_id": "A", "engine": "openai", "prompt": "p2", "mentioned": "0", "cited": "0",
             "citation_rank": "", "competitors_mentioned": "", "cited_domains": "", "error": ""},
            {"date": "2026-12-08", "run_id": "B", "engine": "openai", "prompt": "p1", "mentioned": "1", "cited": "1",
             "citation_rank": "2", "competitors_mentioned": "Rival Clinic; Other", "cited_domains": "x.com acme.ae", "error": ""},
            {"date": "2026-12-08", "run_id": "B", "engine": "openai", "prompt": "p2", "mentioned": "1", "cited": "0",
             "citation_rank": "", "competitors_mentioned": "", "cited_domains": "x.com", "error": ""},
            {"date": "2026-12-08", "run_id": "B", "engine": "anthropic", "prompt": "p1", "error": "HTTP 529"},
        ]
        s = ct.summarize(rows)
        self.assertEqual((s["latest"], s["previous"], s["errors"]), ("B", "A", 1))
        e = s["engines"]["openai"]
        self.assertEqual((e["answers"], e["mention_rate"], e["citation_rate"], e["avg_rank"]), (2, 100.0, 50.0, 2.0))
        self.assertEqual(e["previous"]["mention_rate"], 50.0)
        self.assertEqual(s["share_of_voice"][0], {"name": "(your brand)", "mentions": 2, "share": 50.0})
        self.assertEqual(s["top_domains"][0], {"domain": "x.com", "answers": 2})
        self.assertEqual([t["citation_rate"] for t in s["trend"]], [0.0, 50.0])
        self.assertEqual(s["prompts"][0]["prompt"], "p2")

    def test_empty(self):
        out = io.StringIO()
        ct.print_summary(ct.summarize([]), out)
        self.assertIn("No successful answers", out.getvalue())


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        base = f"http://127.0.0.1:{cls.srv.server_port}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.env = {"OPENAI_BASE_URL": base + "/v1", "ANTHROPIC_BASE_URL": base, "PERPLEXITY_BASE_URL": base,
                   "OPENAI_API_KEY": "test-openai", "ANTHROPIC_API_KEY": "test-anthropic", "PERPLEXITY_API_KEY": "test-pplx"}
        cls.old = {k: os.environ.get(k) for k in cls.env}
        os.environ.update(cls.env)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        for k, v in cls.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def setUp(self):
        Handler.calls.clear()

    def test_openai_request_shape(self):
        a = ct.ask_openai("q", "gpt-6-luna", "test-openai")
        self.assertEqual(a.error, "")
        path, headers, body = Handler.calls[0]
        self.assertEqual(path, "/v1/responses")
        self.assertEqual(headers["authorization"], "Bearer test-openai")
        self.assertEqual(body["tools"], [{"type": "web_search"}])
        self.assertEqual(body["include"], ["web_search_call.action.sources"])

    def test_openai_error(self):
        self.assertTrue(ct.ask_openai("fail", "m", "k").error.startswith("HTTP 500"))

    def test_anthropic_request_shape(self):
        a = ct.ask_anthropic("q", "claude-opus-5-5", "test-anthropic")
        self.assertEqual(a.error, "", a.error)
        self.assertEqual(a.citations, ["https://rivalclinic.com/"])
        path, headers, body = Handler.calls[0]
        self.assertTrue(path.startswith("/v1/messages"))
        self.assertIn("test-anthropic", headers.get("x-api-key", "") + headers.get("authorization", ""))
        self.assertIn("server-side-fallback-2026-07-01", headers.get("anthropic-beta", ""))
        self.assertEqual(body["tools"][0]["type"], "web_search_20260318")
        self.assertEqual(body["fallbacks"], "default")

    def test_perplexity_request_shape(self):
        ct.ask_perplexity("q", "perplexity/sonar", "test-pplx")
        path, headers, body = Handler.calls[0]
        self.assertEqual(path, "/v1/agent")
        self.assertEqual(body["tools"], [{"type": "web_search"}])

    def test_cli_run_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "tracker.json")
            out = os.path.join(d, "c.csv")
            with open(cfg, "w", encoding="utf-8") as fh:
                json.dump(CONFIG, fh)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                code = ct.main(["run", "-c", cfg, "-o", out, "--delay", "0"])
                self.assertEqual(code, 0)
                code = ct.main(["run", "-c", cfg, "-o", out, "--delay", "0", "--engines", "openai"])
            rows = ct.read_csv(out)
            self.assertEqual(len(rows), 6 + 2)
            self.assertEqual(sorted({r["engine"] for r in rows}), ["anthropic", "openai", "perplexity"])
            p = [r for r in rows if r["engine"] == "perplexity"][0]
            self.assertEqual((p["mentioned"], p["cited"], p["citation_rank"]), ("1", "1", "1"))
            s = ct.summarize(rows)
            self.assertEqual(list(s["engines"]), ["openai"])  # the latest run asked OpenAI only
            self.assertEqual(s["engines"]["openai"]["citation_rate"], 100.0)
            self.assertIn("Latest run", buf.getvalue())

    def test_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "tracker.json")
            with open(cfg, "w", encoding="utf-8") as fh:
                json.dump(CONFIG, fh)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(ct.main(["run", "-c", cfg, "--dry-run", "--repeats", "2"]), 0)
            self.assertIn("= 12 request(s)", err.getvalue())
            self.assertEqual(Handler.calls, [])


if __name__ == "__main__":
    unittest.main()
