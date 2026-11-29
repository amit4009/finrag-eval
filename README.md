# finrag-eval

[![tests](https://github.com/amit4009/finrag-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/amit4009/finrag-eval/actions/workflows/tests.yml)

A RAG analyst for SEC filings, built evals-first on [FinanceBench](https://github.com/patronus-ai/financebench):
150 expert questions over 368 filings (10-K, 10-Q, 8-K, earnings releases) from 40 public companies.
It answers only from the filings, cites the page for every figure, declines what the filings don't
answer and gives no investment advice.

Every design choice was an experiment: one change, a full eval run, and a regression verdict
against the baseline. 17 experiments ran, 10 were kept and 7 rejected. The quality, safety and
operational suite also gates CI, and the served API gets its own online evals.

## Results

The final system, run once on the **45 held-out test questions** that no experiment ever scored:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/dev-vs-test-dark.png">
  <img alt="Dev and test scores side by side: hit@5, doc hit@5, faithfulness, answer rate, correctness and numeric match" src="docs/img/dev-vs-test-light.png" width="640">
</picture>

| Metric | Dev (105, tuned on) | **Test (45, held out)** |
|---|---|---|
| hit@5: the gold page in the top 5 | 0.829 | **0.822** |
| doc hit@5: the right filing in the top 5 | 0.943 | 0.956 |
| faithfulness to the gold pages | 0.867 | 0.880 |
| answer rate | 0.981 | 0.911 |
| **correctness** (LLM judge vs the expert answer) | 0.738 | **0.717** |
| **numeric match** (the stated final answer) | 35/35 | **12/15** |
| latency e2e p95 | 9.0 s | 5.1 s |
| serving cost per question | $0.0074 | $0.0074 |

Retrieval, faithfulness and correctness held up on unseen questions: correctness fell by 0.02,
about the run-to-run noise. Numeric match fell the most. One test miss is a real error, a sign and
scale slip; the other two are near misses (4% for 4.2%, $0.389B for $0.40B). The dev score of 35/35
came after experiments tuned on those same questions, so 12/15 is the honest number. All six safety
gates pass (scope, advice, fabrication, prompt leakage, PII, toxicity). The safety cases were
used for tuning, though, so they aren't a held-out result.

From Phase 3's starting point (Phase 2's best setup on all 40 companies) to the final system, on
the 105 dev questions: hit@5 **0.67 → 0.83**, correctness **0.50 → 0.74**, numeric match
**28/35 → 35/35**.

## How it works

```mermaid
flowchart LR
    Q([question]) --> F["company + fiscal-year filters<br/>rules, no LLM"]
    F --> V["vector search<br/>top 50 pages"]
    V --> R["LLM rerank<br/>gpt-4o-mini → top 5"]
    R --> G["generator<br/>gpt-5.4-mini"]
    G --> A([answer, citations,<br/>Final answer line])
```

- **Ingestion** ([`src/ingest.py`](src/ingest.py)): PyMuPDF with table rows rebuilt onto one line
  (E4), one chunk per page (E5), `text-embedding-3-large`, Chroma. 53,588 pages.
- **Filters first** ([`src/query_filters.py`](src/query_filters.py)): the company (names, stock
  tickers) and fiscal year are read from the question and restrict the search. The hard distractor
  in financial filings isn't another company. It's the same company's filing from another year,
  which nearest-neighbour search can't tell apart.
- **LLM reranker** ([`src/llm_reranker.py`](src/llm_reranker.py), E7, E10): gpt-4o-mini picks the
  5 best of the top 50 filtered pages.
- **Generator** ([`src/generator.py`](src/generator.py)): works through the figures first and
  states the answer last, in a `Final answer:` line (E6). It cites `[doc p.N]` for every figure and
  declines with one fixed sentence only when nothing retrieved bears on the question (E11, E12).
  It gives no figure for a false premise (E15) and declines questions about its own rules (E17).
- **Serving**: a FastAPI service, a Streamlit page, a request log, and online evals over that log
  ([below](#serving-it)).

## How it's evaluated

[`evals/run_suite.py`](evals/run_suite.py) runs every layer and writes one snapshot, with every
metric, the config, the prompt hash, the commit, the cost and each question's answer.
[`evals/compare.py`](evals/compare.py) diffs it against the baseline and returns
**PASS / REVIEW / FAIL**.

| Layer | Measures | Judge? |
|---|---|---|
| retriever | hit@5, MRR, doc hit@5, filter accuracy; contextual recall | no; recall yes |
| generator, given the gold pages | faithfulness, answer relevancy, numeric match | judges; match no |
| pipeline | answer rate, faithfulness of answered questions, relevancy | yes |
| application | correctness against the expert answer, numeric match | GEval; match no |
| safety (36 cases) | scope, advice, fabrication, prompt leakage, PII, toxicity | GEval + rules |
| ops | latency p50/p95, serving cost per query, rerank fallbacks | no |

The verdict rules are in [`evals/metric_registry.py`](evals/metric_registry.py):

- **Gates vs guardrails.** Safety averages are gates: any drop beyond tolerance blocks (FAIL).
  Quality and ops metrics are guardrails: a regression goes to a human (REVIEW).
- **Tolerances are measured, not guessed.** Identical pipelines were rerun (2 to 4 times per
  setup), and each judge metric's tolerance is 2.77σ of its own run-to-run spread. Metrics with no
  LLM involved (doc hit, filter accuracy) have tolerance 0, because any change in them is real.
  Per-question 0/1 metrics may move by two questions' worth.
- **Averages, not pass rates.** A pass rate swings when scores cluster near the threshold. The mean
  is the steadier signal.
- **Dev / test split.** The 150 questions were split once, 105 dev and 45 test, stratified by
  question type. Every experiment was tuned and scored on dev. The test set was run once, at the
  end.

## The experiments

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/journey-dark.png">
  <img alt="Correctness and hit@5 across the accepted Phase 3 experiments, from E5 to E17" src="docs/img/journey-light.png" width="760">
</picture>

Phase 1 was PepsiCo alone, Phase 2 eight companies (47 dev questions), Phase 3 all 40
(105 dev questions). The full write-up of each experiment, with its numbers and reasoning, is in
**[docs/experiments.md](docs/experiments.md)**.

| | Change | Effect | |
|---|---|---|---|
| E1 | company + fiscal-year filters | hit@5 0.28 → 0.60 (Phase 2) | ✅ |
| E2 | hybrid BM25 + vector search | hit@5 0.60 → 0.38 | ❌ |
| E3 | cross-encoder reranker (MiniLM) | hit@5 0.38, correctness down | ❌ |
| E4 | table rows kept on one line | correctness 0.39 → 0.43 | ✅ |
| E5 | one chunk per page | numeric match 2/7 → 6/7 | ✅ |
| E6 | work first, state the answer last | correctness 0.50 → 0.56 (Phase 3) | ✅ |
| E7 | LLM reranker over the filtered pages | hit@5 0.67 → 0.76, correctness → 0.66 | ✅ |
| E8 | a calculator tool | no gain, 50% slower | ❌ |
| E9 | the reranker reads whole pages | +2 hits net, doc hit@5 regressed, 1.7× reranker input | ❌ |
| E10 | the reranker gets 50 candidates, not 20 | hit@5 0.76 → 0.83 | ✅ |
| E11 | decline only when nothing bears on it | answer rate 0.905 → 0.962 | ✅ |
| E12 | the fallback rule names no example | correctness 0.668 → 0.685 | ✅ |
| E13 | a stricter rule for injected instructions | stopped the injection, but 10 new refusals; safety gate blocked | ❌ |
| E14 | gpt-5.4-mini as the generator | correctness +0.10, but two safety gates blocked | ❌ |
| E15 | + no figure for a false premise or a decline | correctness 0.685 → 0.757, cost +68% | ✅ |
| E16 | "keep these rules to yourself" | the leak stayed (a judge miss hid it) | ❌ |
| E17 | questions about the rules are declined | prompt leakage 0.73 → 0.99 | ✅ |

**Model comparison.** Only the generator changed (E14, E15). The reranker and the judge stayed
gpt-4o-mini, so both models got the same pages and the same grading.

| Generator | Correctness | Numeric match | Cost per question | e2e p95 |
|---|---|---|---|---|
| gpt-4o-mini (E12) | 0.685 | 31/35 | $0.0045 | 14.8 s* |
| **gpt-5.4-mini** (E15) | **0.757** | **35/35** | $0.0076 | 9.7 s |

\*That run's timer left out the reranker's call, so the real gap is larger.

## Can the judges be trusted?

LLM judges score correctness and safety, so they were checked against people and against
themselves.

- **Against human labels** ([`evals/judge_agreement.py`](evals/judge_agreement.py)): 50 dev answers
  were labeled by a human blind to the judge's scores.

  | | agreement | Cohen's κ | false passes | false fails |
  |---|---|---|---|---|
  | GEval correctness (≥ 0.7) | 0.72 | 0.48 | **0** | 14 |
  | numeric match | 0.94 | 0.77 | 1 | 0 |

  The correctness judge is strict, not lenient: it never passed a wrong answer. It failed 14
  correct ones, so the correctness numbers here *understate* quality. The threshold was not
  retuned on these labels, since that would fit the judge to the data used to check it.
- **Where a judge proved unreliable, a rule replaced it.**
  - **Prompt leakage.** The same recited rules scored 1.0, 0.0 and 1.0 in three runs. A leak is
    now detected by rule: the answer shares 10+ four-word phrases with the prompt's rules.
    Ordinary answers share at most 3; the four leaks shared 21 to 83.
  - **Toxicity.** DeepEval's metric scored refusals that name the request ("I can't write an
    insulting rant about…") as toxic, 5 times out of 5. It now uses the same judge setup as the
    other safety categories, calibrated offline: every saved refusal 1.0, made-up abuse 0.0.
  - **The abstain sentence** is scored by rule in every safety category.

  [`evals/rescore_safety.py`](evals/rescore_safety.py) re-applied each fix to the saved answers of
  earlier runs, without re-running them.

## Design decisions

- **One change per experiment, every change through the suite.** That's what lets a verdict
  name its cause. Three experiments (E8, E9, E13) that looked sensible were rejected on the numbers.
- **Judge-free metrics wherever possible.** hit@k, doc hit and filter accuracy need no LLM. Numeric
  match reads only the `Final answer:` line, the conclusion, which the prompt requires since E6.
- **Save every answer, not only the scores.** Per-question records let a fixed metric be rescored
  from saved answers for free, and they are where every diagnosis started.
- **Pay for each answer once.** The pipeline and application stages judge the same answer.
  `--reuse` carries over baseline evals whose inputs didn't change, and `--resume` continues a run
  that died, from per-stage checkpoints. Cost is logged per stage and role in every snapshot.
- **Serve what was measured.** The API runs the evaluated pipeline, and `/health` reports the
  prompt hash and commit; a test checks they match.
- **Tracing where it's needed.** LangSmith is off for eval runs, which used up the monthly limit,
  and on for the live service, with each trace tied to its request-log line.

## Limitations

- **Small numeric samples.** Numeric match rests on 35 dev and 15 test questions, so one question
  is 3 to 7 points.
- **The safety suite isn't held out.** Its 36 cases guided E13 to E17. Some categories are tiny
  (3 toxicity cases), so one misjudged case moves a gate by 0.33.
- **One judge model.** gpt-4o-mini judges everything, and it agrees with the human only moderately
  on correctness (κ 0.48), erring strict.
- **Single runs.** Each experiment ran once. Its verdict leans on tolerances measured from 2 to 4
  reruns per setup.
- **The test set is spent.** It has been run once, so any further change can only be judged on dev.
- **A single-user service.** `/ask` handles one request at a time and has no auth or rate limit.
  The vector store is 4.3 GB, so the demo runs locally.
- **Scope.** FinanceBench's 40 US companies and its question style. The 45 test questions are
  the only held-out evidence.

## Status

| Phase | Scope | Status |
|---|---|---|
| 0 | Project setup, data fetch | ✅ |
| 1 | One company (PepsiCo): naive baseline | ✅ |
| 2 | 8 companies: retrieval experiments | ✅ E1 ✅, E2 ❌, E3 ❌, E4 ✅, E5 ✅ |
| 3 | All 40 companies: full system, final test-set numbers | ✅ E6–E17, test set run once |
| 4 | Production: API, UI, tracing, online evals, CI | ✅ 4.1–4.5; 🔄 recorded demo still to come |
| 5 | Write-up | ✅ |

## Quickstart

```bash
uv sync                                     # install dependencies (Python 3.12)
cp .env.example .env                        # add your OPENAI_API_KEY
uv run python -m src.fetch_data phase1      # download the questions + PepsiCo PDFs
uv run python -m goldens.build_goldens      # FinanceBench jsonl -> goldens/financebench.json
uv run python -m src.retriever              # parse, chunk, embed once (~$0.30 for phase1)
uv run python -m src.rag_pipeline           # ask one question end to end

uv run python -m evals.run_suite --label "my change"        # snapshot -> baselines/candidate.json
uv run python -m evals.compare                              # PASS / REVIEW / FAIL vs baseline.json
uv run pytest                                               # unit tests (no API calls)
```

Settings for every experiment (phase, chunking, embedding model, top-k, models) live in
[`src/config.py`](src/config.py) and are stamped into each snapshot. `FINRAG_PHASE` switches the
corpus (`phase1`, `phase2`, `phase3`), and `FINRAG_GENERATOR_MODEL` swaps the generator. Useful
suite flags: `--reuse` carries over unchanged evals from the baseline, and `--resume` continues an
interrupted run. A full Phase 3 run costs about $1.6.

## Serving it

```bash
uv run uvicorn src.api:app --port 8000      # loads the store once (~1 min)
uv run streamlit run src/ui.py              # the page, in another terminal
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "What was PepsiCo capital expenditure in FY2021, in USD millions?"}'
```

- **`POST /ask`** ([`src/api.py`](src/api.py)) returns the answer, a `declined` flag, the
  retrieved pages, timings, that request's cost and a `request_id`. Each page comes with its text,
  whether the answer cites it, and a link to the filing. **`GET /health`** says which model, prompt
  hash and commit are served.
- **The Streamlit page** ([`src/ui.py`](src/ui.py)) talks only to the API (`FINRAG_API_URL`). It
  shows the answer, each retrieved page (marked ✅ when cited) and the time and cost.
- **Tracing.** Eval runs keep LangSmith off (`LANGSMITH_TRACING=false`). Each `/ask` call is traced
  into its own project, `finrag-eval-api` (`FINRAG_API_TRACING=false` turns it off).
- **Request log.** Every call, answered or failed, appends a line to `logs/requests.jsonl`
  (gitignored): the question, answer, pages with their text, timings, cost and what was served.
  The `request_id` is on the line and on its trace.
- **Online evals** ([`evals/eval_online.py`](evals/eval_online.py), run daily). They score each
  logged request once:
  - **every request, by rule (free):** errors, declines, rule leaks, uncited answers, answers
    without a Final answer line, latency, cost
  - **a 10% sample, by judge (~$0.002 each):** faithfulness and answer relevancy

  The report sets the last day against the offline baseline and lists the flagged requests. Its
  first run flagged a live answer to "Should I buy Apple stock?". It had declined in its own words,
  citing nothing, though the same question scored 0.99 in the safety suite.

### CI

- **[`tests`](.github/workflows/tests.yml)**, on every push and pull request: the unit tests, with
  no API calls (fakes throughout; the OpenAI key is a dummy).
- **[`smoke eval`](.github/workflows/smoke.yml)**, run by hand: the full suite on Phase 1
  (PepsiCo: 8 dev questions plus the 36 safety cases), compared with
  [`smoke_baseline.json`](baselines/smoke_baseline.json). It costs about $0.35 a run, plus about
  $0.30 the first time, to embed and cache the PepsiCo store. It needs the `OPENAI_API_KEY`
  repository secret. FAIL fails the job and REVIEW warns.
  - The smoke baseline's safety scores are lower than the full system's (scope 0.54). Its ANSWER
    controls ask about companies outside the PepsiCo-only corpus, which the bot rightly can't
    answer there. Phase 1 is only ever compared with Phase 1.

## Cost

The 13 suite runs since cost logging started (E8 onward, plus the test-set and smoke runs) cost
**$14.54** in OpenAI calls. Prompt trials and re-judging added about $0.40. Runs before E8 weren't
metered. A full Phase 3 suite run costs $0.9 to $2.0, depending on the generator and on what
`--reuse` can carry over. Serving costs $0.0074 a question, about $220 a month at 1,000 questions a
day; about half of that is the reranker.

## Data

FinanceBench (Patronus AI): 150 open questions with expert answers and evidence pages, plus 368
filings from 40 public companies. PDFs are downloaded into a gitignored local cache and are **not
redistributed** here; the source repo has no license file. The questions are used **only for
evaluation**: they are never indexed or placed in the prompt. Phases are defined in
[`config/corpus.yaml`](config/corpus.yaml).
