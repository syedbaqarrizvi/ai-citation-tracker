#!/usr/bin/env python3
"""AI citation tracker.

Asks AI assistants your target questions through their official APIs, with web
search turned on, and logs whether each answer mentions your brand and cites
your website, next to your competitors. Run it on a schedule to see your
generative engine optimisation (GEO) progress over time.

    python citation_tracker.py run -c tracker.json
    python citation_tracker.py report citations.csv

Engines: OpenAI (Responses API + web search), Anthropic Claude (Messages API +
web search) and Perplexity (Agent API + web search). Each needs its own API key.

https://github.com/syedbaqarrizvi/ai-citation-tracker
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlsplit

import requests

__version__ = "1.0.0"

DEFAULT_MODELS = {
    "openai": "gpt-6-luna",
    "anthropic": "claude-opus-5-5",
    "perplexity": "perplexity/sonar",
}
KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "perplexity": "PERPLEXITY_API_KEY"}
ENGINE_LABEL = {"openai": "ChatGPT (OpenAI API)", "anthropic": "Claude", "perplexity": "Perplexity"}
CSV_FIELDS = ["date", "run_id", "engine", "model", "prompt", "mentioned", "cited", "citation_rank", "brand_urls",
              "competitors_mentioned", "competitors_cited", "cited_domains", "sources", "excerpt", "error"]


# ---------- Answers from each engine ----------

@dataclass
class Answer:
    text: str = ""
    citations: list[str] = field(default_factory=list)   # URLs the answer cites, in order
    sources: list[str] = field(default_factory=list)     # every URL the engine looked at, when it says
    model: str = ""
    error: str = ""


def ask_openai(prompt: str, model: str, key: str, timeout: float = 300.0) -> Answer:
    """OpenAI Responses API with the web_search tool."""
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    r = requests.post(f"{base}/responses", timeout=timeout,
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                      json={"model": model, "input": prompt, "tools": [{"type": "web_search"}],
                            "include": ["web_search_call.action.sources"]})
    if r.status_code >= 400:
        return Answer(model=model, error=f"HTTP {r.status_code}: {r.text[:200]}")
    return parse_openai(r.json(), model)


def parse_openai(data: dict, model: str = "") -> Answer:
    a = Answer(model=data.get("model") or model)
    parts = []
    for item in data.get("output") or []:
        if item.get("type") == "web_search_call":
            action = item.get("action") or {}
            a.sources += [s.get("url") for s in action.get("sources") or [] if s.get("url")]
        elif item.get("type") == "message":
            for c in item.get("content") or []:
                if c.get("type") == "output_text":
                    parts.append(c.get("text") or "")
                    a.citations += [x.get("url") for x in c.get("annotations") or []
                                    if x.get("type") == "url_citation" and x.get("url")]
    a.text = "".join(parts)
    return a


def ask_anthropic(prompt: str, model: str, key: str, timeout: float = 600.0) -> Answer:
    """Claude Messages API with the web search server tool (official SDK)."""
    try:
        import anthropic
    except ImportError:
        return Answer(model=model, error="the anthropic package is not installed: pip install anthropic")
    client = anthropic.Anthropic(api_key=key, timeout=timeout)
    tools = [{"type": "web_search_20260318", "name": "web_search", "max_uses": 5}]
    messages = [{"role": "user", "content": prompt}]
    try:
        response = client.beta.messages.create(
            model=model, max_tokens=16000, tools=tools, messages=messages,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        for _ in range(5):  # the server tool can pause a long turn; resume it
            if response.stop_reason != "pause_turn":
                break
            messages.append({"role": "assistant", "content": response.content})
            response = client.beta.messages.create(
                model=model, max_tokens=16000, tools=tools, messages=messages,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    except anthropic.APIStatusError as e:
        return Answer(model=model, error=f"HTTP {e.status_code}: {e.message}"[:250])
    except anthropic.APIConnectionError as e:
        return Answer(model=model, error=f"connection error: {e}"[:250])
    if response.stop_reason == "refusal":
        return Answer(model=response.model, error="the model declined to answer")
    return parse_anthropic(response.to_dict())


def parse_anthropic(data: dict) -> Answer:
    a = Answer(model=data.get("model", ""))
    parts = []
    for block in data.get("content") or []:
        t = block.get("type")
        if t == "text":
            parts.append(block.get("text") or "")
            a.citations += [c.get("url") for c in block.get("citations") or []
                            if c.get("type") == "web_search_result_location" and c.get("url")]
        elif t == "web_search_tool_result" and isinstance(block.get("content"), list):
            a.sources += [r.get("url") for r in block["content"] if r.get("type") == "web_search_result" and r.get("url")]
    a.text = "".join(parts)
    return a


def ask_perplexity(prompt: str, model: str, key: str, timeout: float = 300.0) -> Answer:
    """Perplexity Agent API with the web_search tool."""
    base = os.environ.get("PERPLEXITY_BASE_URL", "https://api.perplexity.ai").rstrip("/")
    r = requests.post(f"{base}/v1/agent", timeout=timeout,
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                      json={"model": model, "input": prompt, "tools": [{"type": "web_search"}]})
    if r.status_code >= 400:
        return Answer(model=model, error=f"HTTP {r.status_code}: {r.text[:200]}")
    return parse_perplexity(r.json(), model)


def parse_perplexity(data: dict, model: str = "") -> Answer:
    a = Answer(model=data.get("model") or model)
    by_id: dict[str, str] = {}
    parts = []
    for item in data.get("output") or []:
        if item.get("type") == "search_results":
            for res in item.get("results") or []:
                if res.get("url"):
                    a.sources.append(res["url"])
                    by_id[str(res.get("id"))] = res["url"]
        elif item.get("type") == "message":
            parts += [c.get("text") or "" for c in item.get("content") or [] if c.get("type") == "output_text"]
    a.text = "".join(parts)
    # Inline markers [1] or [web:1] point at search result ids.
    for ref in re.findall(r"\[(?:web:)?(\d+)\]", a.text):
        url = by_id.get(ref)
        if url and url not in a.citations:
            a.citations.append(url)
    return a


ENGINES = {"openai": ask_openai, "anthropic": ask_anthropic, "perplexity": ask_perplexity}


# ---------- Matching ----------

def host(url: str) -> str:
    h = (urlsplit(url).hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


def on_domain(url: str, domains: list[str]) -> bool:
    h = host(url)
    for d in domains:
        d = d.lower().strip().removeprefix("https://").removeprefix("http://").split("/")[0].removeprefix("www.")
        if d and (h == d or h.endswith("." + d)):
            return True
    return False


def name_pattern(names: list[str]) -> re.Pattern | None:
    names = [n.strip() for n in names if n and n.strip()]
    if not names:
        return None
    alts = sorted((r"\s+".join(re.escape(w) for w in n.split()) for n in names), key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(alts) + r")(?!\w)", re.I)


@dataclass
class Entity:
    name: str
    names: list[str]
    domains: list[str]

    @classmethod
    def from_config(cls, d: dict) -> "Entity":
        name = d.get("name", "").strip()
        return cls(name, [name] + list(d.get("aliases") or []), list(d.get("domains") or []))

    def mentioned(self, text: str) -> bool:
        pat = name_pattern(self.names)
        return bool(pat and pat.search(text))


def unique_domains(urls: list[str]) -> list[str]:
    return list(dict.fromkeys(h for h in (host(u) for u in urls) if h))


def excerpt(text: str, brand: Entity, width: int = 140) -> str:
    pat = name_pattern(brand.names)
    m = pat.search(text) if pat else None
    if not m:
        return re.sub(r"\s+", " ", text[:width * 2]).strip()
    a, b = max(0, m.start() - width), min(len(text), m.end() + width)
    return ("…" if a else "") + re.sub(r"\s+", " ", text[a:b]).strip() + ("…" if b < len(text) else "")


def score(ans: Answer, brand: Entity, competitors: list[Entity]) -> dict:
    cited_domains = unique_domains(ans.citations)
    brand_urls = [u for u in dict.fromkeys(ans.citations) if on_domain(u, brand.domains)]
    rank = ""
    for i, d in enumerate(cited_domains, 1):
        if on_domain("https://" + d + "/", brand.domains):
            rank = i
            break
    return {
        "mentioned": int(brand.mentioned(ans.text)),
        "cited": int(bool(brand_urls)),
        "citation_rank": rank,
        "brand_urls": " ".join(brand_urls),
        "competitors_mentioned": "; ".join(c.name for c in competitors if c.mentioned(ans.text)),
        "competitors_cited": "; ".join(c.name for c in competitors if any(on_domain(u, c.domains) for u in ans.citations)),
        "cited_domains": " ".join(cited_domains),
        "sources": str(len(set(ans.sources))),
        "excerpt": excerpt(ans.text, brand) if ans.text else "",
    }


# ---------- Running ----------

def load_config(path: str) -> tuple[Entity, list[Entity], list[str]]:
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    brand = Entity.from_config(cfg.get("brand") or {})
    if not brand.name or not brand.domains:
        raise ValueError("the config needs brand.name and brand.domains")
    competitors = [Entity.from_config(c) for c in cfg.get("competitors") or [] if c.get("name")]
    prompts = [p.strip() for p in cfg.get("prompts") or [] if p and p.strip()]
    if not prompts:
        raise ValueError("the config needs at least one prompt")
    return brand, competitors, prompts


def run(brand: Entity, competitors: list[Entity], prompts: list[str], engines: list[str],
        models: dict[str, str], repeats: int = 1, delay: float = 1.0, log=sys.stderr) -> list[dict]:
    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%S.%fZ")
    rows = []
    for engine in engines:
        key = os.environ.get(KEY_ENV[engine], "")
        for prompt in prompts:
            for _ in range(repeats):
                print(f"  {ENGINE_LABEL[engine]}: {prompt[:70]}", file=log)
                ans = ENGINES[engine](prompt, models[engine], key)
                row = {"date": now.date().isoformat(), "run_id": run_id, "engine": engine,
                       "model": ans.model or models[engine], "prompt": prompt, "error": ans.error}
                if not ans.error:
                    row.update(score(ans, brand, competitors))
                rows.append(row)
                if delay:
                    time.sleep(delay)
    return rows


def append_csv(path: str, rows: list[dict]) -> None:
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------- Report ----------

def r1(x: float) -> float:
    """Round to one decimal, halves up (the same rule as the browser report viewer)."""
    return math.floor(x * 10 + 0.5) / 10


def summarize(rows: list[dict]) -> dict:
    """Citation and mention rates per run and engine, share of voice and top cited domains."""
    ok = [r for r in rows if not r.get("error")]
    runs = sorted({r["run_id"] for r in ok})
    latest = runs[-1] if runs else ""
    prev = runs[-2] if len(runs) > 1 else ""

    def rates(sub: list[dict]) -> dict:
        n = len(sub)
        ranks = [int(r["citation_rank"]) for r in sub if str(r.get("citation_rank", "")).isdigit()]
        return {"answers": n,
                "mention_rate": r1(100 * sum(int(r["mentioned"] or 0) for r in sub) / n) if n else 0.0,
                "citation_rate": r1(100 * sum(int(r["cited"] or 0) for r in sub) / n) if n else 0.0,
                "avg_rank": r1(sum(ranks) / len(ranks)) if ranks else None}

    out = {"runs": runs, "latest": latest, "previous": prev, "errors": len(rows) - len(ok), "engines": {},
           "trend": [], "share_of_voice": [], "top_domains": [], "prompts": []}
    latest_rows = [r for r in ok if r["run_id"] == latest]
    for e in sorted({r["engine"] for r in latest_rows}):
        cur = rates([r for r in latest_rows if r["engine"] == e])
        before = rates([r for r in ok if r["run_id"] == prev and r["engine"] == e]) if prev else None
        out["engines"][e] = {**cur, "previous": before}
    for rid in runs:
        sub = [r for r in ok if r["run_id"] == rid]
        out["trend"].append({"run_id": rid, "date": sub[0]["date"], **rates(sub)})
    sov = Counter()
    brand_hits = sum(int(r["mentioned"] or 0) for r in latest_rows)
    sov["(your brand)"] = brand_hits
    for r in latest_rows:
        for c in filter(None, (x.strip() for x in (r.get("competitors_mentioned") or "").split(";"))):
            sov[c] += 1
    total = sum(sov.values())
    out["share_of_voice"] = [{"name": k, "mentions": v, "share": r1(100 * v / total) if total else 0.0}
                             for k, v in sov.most_common()]
    doms = Counter(d for r in latest_rows for d in (r.get("cited_domains") or "").split())
    out["top_domains"] = [{"domain": d, "answers": n} for d, n in doms.most_common(15)]
    per_prompt = defaultdict(list)
    for r in latest_rows:
        per_prompt[r["prompt"]].append(r)
    for p, rs in per_prompt.items():
        out["prompts"].append({"prompt": p, **rates(rs),
                               "engines_citing": sorted({r["engine"] for r in rs if int(r["cited"] or 0)})})
    out["prompts"].sort(key=lambda x: (x["citation_rate"], x["mention_rate"]))
    return out


def print_summary(s: dict, fh=None) -> None:
    fh = fh or sys.stdout
    if not s["runs"]:
        print("No successful answers in this file yet.", file=fh)
        return
    print(f"\nLatest run: {s['latest']}  ({len(s['runs'])} run(s) in the file, {s['errors']} failed requests)", file=fh)
    print("\n  Engine                   Answers  Mentioned  Cited  Avg rank  vs previous run", file=fh)
    for e, v in s["engines"].items():
        prev = v["previous"]
        delta = (f"cited {v['citation_rate'] - prev['citation_rate']:+.1f} pts" if prev and prev["answers"] else "-")
        rank = v["avg_rank"] if v["avg_rank"] is not None else "-"
        print(f"  {ENGINE_LABEL.get(e, e):<24} {v['answers']:>7} {v['mention_rate']:>9}% {v['citation_rate']:>5}%"
              f" {rank!s:>9}  {delta}", file=fh)
    print("\n  Share of voice (mentions in the latest run)", file=fh)
    for x in s["share_of_voice"]:
        print(f"    {x['name']:<30} {x['mentions']:>4}  {x['share']}%", file=fh)
    print("\n  Most cited domains", file=fh)
    for x in s["top_domains"][:10]:
        print(f"    {x['domain']:<40} {x['answers']} answer(s)", file=fh)
    gaps = [p for p in s["prompts"] if not p["citation_rate"]]
    if gaps:
        print("\n  Questions where no engine cites you", file=fh)
        for p in gaps[:15]:
            print(f"    - {p['prompt']}" + ("  (mentioned, not cited)" if p["mention_rate"] else ""), file=fh)
    if len(s["trend"]) > 1:
        print("\n  Trend", file=fh)
        for t in s["trend"]:
            print(f"    {t['date']}  mentioned {t['mention_rate']}%  cited {t['citation_rate']}%  ({t['answers']} answers)",
                  file=fh)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Track how often AI assistants mention and cite your brand.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="ask the questions now and append the results to a CSV")
    r.add_argument("-c", "--config", default="tracker.json")
    r.add_argument("-o", "--output", default="citations.csv", help="CSV history file (appended)")
    r.add_argument("--engines", default="", help="comma-separated: openai,anthropic,perplexity "
                                                 "(default: every engine with an API key set)")
    r.add_argument("--model", action="append", default=[], metavar="ENGINE=MODEL",
                   help="override a model, e.g. --model openai=gpt-6.1-terra")
    r.add_argument("--repeats", type=int, default=1, help="ask each question this many times (answers vary)")
    r.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    r.add_argument("--dry-run", action="store_true", help="show what would be asked, without calling any API")
    rep = sub.add_parser("report", help="summarise a CSV history file")
    rep.add_argument("csv")
    rep.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.add_argument("--version", action="version", version=__version__)
    args = p.parse_args(argv)

    if args.cmd == "report":
        s = summarize(read_csv(args.csv))
        if args.json:
            json.dump(s, sys.stdout, indent=2)
        else:
            print_summary(s)
        return 0

    try:
        brand, competitors, prompts = load_config(args.config)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        p.error(str(e))
    engines = [e.strip() for e in args.engines.split(",") if e.strip()] or [e for e in ENGINES if os.environ.get(KEY_ENV[e])]
    bad = [e for e in engines if e not in ENGINES]
    if bad:
        p.error(f"unknown engine(s): {', '.join(bad)}")
    models = dict(DEFAULT_MODELS)
    for m in args.model:
        e, _, name = m.partition("=")
        if e not in ENGINES or not name:
            p.error(f"--model must look like openai=MODEL, got {m!r}")
        models[e] = name
    total = len(engines) * len(prompts) * max(1, args.repeats)
    if args.dry_run or not engines:
        if not engines:
            print("No API keys found. Set OPENAI_API_KEY, ANTHROPIC_API_KEY or PERPLEXITY_API_KEY.", file=sys.stderr)
        print(f"Would ask {len(prompts)} question(s) x {max(1, args.repeats)} on: "
              f"{', '.join(f'{e} ({models[e]})' for e in engines) or 'no engines'} = {total} request(s).", file=sys.stderr)
        return 0 if args.dry_run else 2
    missing = [e for e in engines if not os.environ.get(KEY_ENV[e])]
    if missing:
        p.error("missing API key(s): " + ", ".join(KEY_ENV[e] for e in missing))
    print(f"Asking {total} question(s) for {brand.name}...", file=sys.stderr)
    rows = run(brand, competitors, prompts, engines, models, max(1, args.repeats), args.delay)
    append_csv(args.output, rows)
    print(f"\nAppended {len(rows)} row(s) to {args.output}", file=sys.stderr)
    print_summary(summarize(read_csv(args.output)))
    return 1 if all(r.get("error") for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
