# AI Citation Tracker

**A free Python script that asks AI assistants your target questions and logs whether their answers mention your brand and cite your website, next to your competitors.** Run it every week to measure your generative engine optimisation (GEO) progress: citation rate, mention rate, share of voice and the sites AI answers rely on.

It uses the official APIs with web search turned on:

| Engine | API | Default model |
|---|---|---|
| `openai` | OpenAI Responses API with the `web_search` tool | `gpt-6-luna` |
| `anthropic` | Claude Messages API with the web search server tool (official `anthropic` SDK) | `claude-opus-5-5` |
| `perplexity` | Perplexity Agent API with the `web_search` tool | `perplexity/sonar` |

**See a report in your browser:** [AI Citation Tracker on baqarrizvi.net](https://baqarrizvi.net/tools/ai-citation-tracker/) reads the CSV this script writes and turns it into charts. The file stays in your browser.

```
$ python citation_tracker.py run -c tracker.json

Latest run: 20261221T060000.512031Z  (3 run(s) in the file, 0 failed requests)

  Engine                   Answers  Mentioned  Cited  Avg rank  vs previous run
  Claude                         8      62.5%   37.5%       2.3  cited +12.5 pts
  ChatGPT (OpenAI API)           8      50.0%   25.0%       3.0  cited +0.0 pts
  Perplexity                     8      75.0%   50.0%       1.8  cited +25.0 pts

  Share of voice (mentions in the latest run)
    (your brand)                     15  41.7%
    Bluebay Smiles                   12  33.3%
    Cedar Dental Care                 9  25.0%

  Questions where no engine cites you
    - How much does teeth whitening cost in Dubai?  (mentioned, not cited)
```

*(The output above is illustrative, for the fictional brand in `tracker.example.json`.)*

## What it records

For every question and engine, one row in a CSV history file:

| Column | Meaning |
|---|---|
| `mentioned` | 1 if the answer names your brand or one of its aliases (whole words, any case) |
| `cited` | 1 if the answer cites a URL on one of your domains (subdomains count) |
| `citation_rank` | Position of your domain among the distinct domains the answer cites (1 = first) |
| `brand_urls` | Which of your pages were cited |
| `competitors_mentioned`, `competitors_cited` | The same checks for each competitor |
| `cited_domains` | Every domain the answer cited, in order |
| `sources` | How many pages the engine looked at, when the API reports it |
| `excerpt` | The sentence around your brand name, or the start of the answer |

`report` turns that file into per-engine rates, the change since the previous run, share of voice, the most cited domains and the questions where no engine cites you yet. Those questions are your content gaps.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/syedbaqarrizvi/ai-citation-tracker.git
cd ai-citation-tracker
pip install -r requirements.txt
cp tracker.example.json tracker.json   # then edit it
```

Set an API key for each engine you want to track. Engines without a key are skipped.

```bash
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
export PERPLEXITY_API_KEY=...
```

## Usage

```bash
# See what would be asked and how many requests that is, without calling any API
python citation_tracker.py run -c tracker.json --dry-run

# Ask every question on every engine with a key, and append to citations.csv
python citation_tracker.py run -c tracker.json

# Only some engines, a different model, and each question twice (answers vary between runs)
python citation_tracker.py run -c tracker.json --engines openai,perplexity --model openai=gpt-6.1-terra --repeats 2

# Summarise the history file
python citation_tracker.py report citations.csv
python citation_tracker.py report citations.csv --json
```

To run it every week without a server, copy [`examples/weekly-github-action.yml`](examples/weekly-github-action.yml) into a private repository with your `tracker.json`, and add your API keys as repository secrets.

## Writing good questions

- Ask what your customers ask, in their words: "best dental clinic in Dubai Marina", not "Northwind Dental reviews".
- Mix stages: discovery ("best ... in ..."), comparison ("X vs Y"), price ("how much does ... cost") and problem questions ("why does my ...").
- Keep the list stable so runs are comparable. Add new questions rather than editing old ones.
- 10 to 50 questions is plenty. Each question costs one API call per engine per run.

## Read the results with care

- **API answers are not app answers.** The ChatGPT, Claude and Perplexity apps may use other models, settings, memory and personalisation. API results are a consistent, repeatable sample, not a copy of what every user sees.
- **Answers vary.** The same question can give different sources minutes apart. Use `--repeats` and look at trends over several runs, not a single answer.
- **Location matters.** Results default to each provider's own location settings. Local businesses should phrase questions with the place name.
- **Costs are yours.** Each request uses your API credits, including the web search tool fees each provider charges. Check `--dry-run` first.

## Why there is no Gemini engine

Google's Gemini API terms for Grounding with Google Search restrict storing and analysing grounded results, and require showing Google's search suggestions alongside them. A tracker that saves and analyses those answers would not fit those terms, so Gemini is left out.

## Run the tests

```bash
python -m unittest -v
```

The tests use a small local server that returns the documented response shapes of each API, so no API key or internet connection is needed.

## More free tools

- [llms.txt Checker](https://github.com/syedbaqarrizvi/llms-txt-checker)
- [AI Crawler Checker](https://github.com/syedbaqarrizvi/ai-crawler-checker)
- [Internal Link Finder](https://github.com/syedbaqarrizvi/internal-link-finder)
- [Schema Markup Checker](https://github.com/syedbaqarrizvi/schema-markup-checker)
- [Redirect Chain Checker](https://github.com/syedbaqarrizvi/redirect-chain-mapper)
- All tools: [baqarrizvi.net/tools](https://baqarrizvi.net/tools/)

## License

MIT. Built by [Baqar Rizvi](https://baqarrizvi.net/), technical SEO and GEO consultant.
