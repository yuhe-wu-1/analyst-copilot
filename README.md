# Analyst Copilot

A tool that helps an investor form a view on a company and keep checking whether it still holds.
It is built in parts. Parts 1-3 are done.

## Setup (once)

```bash
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name your.email@example.com"    # required by the SEC
export ANTHROPIC_API_KEY="sk-ant-..."                        # only for --classify
python -m pytest -q                                          # should say 483 passed
```

`export` lines only last for the current terminal window.

## What's new in v37: capex that can fade, and the checks Microsoft showed were missing

The first real run (Microsoft, October 2026) gave \$240 a share against a \$525 price, and no
warning. The cause was the model, not the market: capex of 25% of revenue against D&A of 10%, held
into the terminal value, i.e. an investment peak lasting forever with 3% growth. The terminal
value implied 6.4x EBITDA against 21x today. Now:

- **EBIT margin, D&A and capex take one number or one per year**, so a peak can fade:
  `capex_pct_revenue = [0.25, 0.22, 0.19, 0.16, 0.14]`, `da_pct_revenue = [0.10, 0.11, 0.12, 0.12, 0.12]`.
  The terminal value uses the last year's. Any forecast length works: 10 years that fade growth
  toward the terminal rate avoid a cliff after year 5.
- **Two new warnings**: the last year's capex over 1.5x its D&A while terminal growth is low; a
  terminal EV/EBITDA under half of today's (the assumed steady state is far from how the market
  values the company).
- **Working capital subtracts deferred revenue** (new XBRL metric `deferred_revenue_current`):
  subscription prepayments are a source of cash, large at software companies. Re-run
  `scripts.ingest` for a company to load it.

## What's new in v36: forward DCF

```bash
python -m scripts.dcf MSFT --init       # writes assumptions/MSFT.toml: history as comments, growth left blank
#   edit the file: revenue_growth under [base] (and [bull]/[bear] if you want them)
python -m scripts.dcf MSFT              # scenarios, sensitivity, and what the market implies
python -m scripts.dcf MSFT --as-of 2025-06-30
```

The reverse DCF asks what growth the price implies; this asks what the company is worth if your
forecast is right. Read them together: the gap between your base case and the market's implied
growth is the thesis, and it has to be argued.

- **You give the growth.** `revenue_growth` (one rate per year) has no default: nothing invents a
  forecast, and no AI is involved. Every other setting you leave out (EBIT margin, tax rate, D&A,
  capex, working capital) is the company's own 3-year average from its filings, and is labelled
  "3-year average (history, not a forecast)" in the output. `[bull]` and `[bear]` take `[base]`'s
  settings for anything they don't set. WACC and terminal growth default to the reverse DCF's 9% and 3%.
- **Method** (`copilot/analysis/dcf.py`): free cash flow = EBIT x (1 - tax) + D&A - capex - change
  in working capital, from trailing-twelve-month revenue; Gordon terminal value; equity = EV - net
  debt; per share on the point-in-time share count. EBIT is after stock-based compensation.
- **What the market implies, in the same model**: the single growth rate that makes the base case's
  value equal today's enterprise value, with all its other assumptions unchanged. So "you expect 8%,
  the price assumes 3.5%" compares like with like.
- **Sensitivity**: value per share for WACC +/-1 point x terminal growth +/-1 point.
- **Checks that warn** (each needs a reason, none blocks): terminal value over 85% of EV; terminal
  growth over 4%; WACC within 2 points of terminal growth; a year's growth above anything in the last
  5 years; a margin over 5 points outside its 5-year range; a terminal EV/EBITDA above today's or
  under half of it; last-year capex over 1.5x D&A with low terminal growth (v37).
  **Checks that stop it**: a bank or insurer (free cash flow isn't meaningful), terminal growth not
  below WACC, negative terminal-year cash flow, an unknown key or an impossible value in the file
  (`14` instead of `0.14`). A typo is never silently ignored.
- **Tests** (`tests/test_dcf.py`): a two-year case worked by hand; with no working capital and
  constant growth the forward DCF must equal the reverse DCF's formula; implied growth round-trips;
  history defaults, file validation, point-in-time.
- New XBRL metrics `income_tax` and `pretax_income` give the effective tax rate. Re-run
  `scripts.ingest` for a company to load them.

Limits: the bridge from EV to equity deducts net debt only, not leases, minority interests,
preferred stock or pension deficits. Capex is "payments for property and equipment"; finance
leases (large at Microsoft) aren't in it. Not for banks and insurers.

## What's new in v32-v33: earnings call transcripts

```bash
python -m scripts.ingest_transcript MSFT call.pdf --dry-run    # read and check, save nothing
python -m scripts.ingest_transcript MSFT call.pdf              # save: searchable with ask and the agent
python -m scripts.ingest_transcript --list MSFT
python -m scripts.ingest_transcript --remove transcript:MSFT:20251029
```

`pip install -r requirements.txt` again first (adds `pdfplumber`). Load the company's filings first
(`scripts.ingest`): its fiscal calendar decides which quarter a call covers.

The call isn't in any SEC filing, and the Q&A is often where a quarter is really explained. A
transcript (PDF with a text layer, HTML or text) becomes speaker-labelled paragraphs, searched next
to the filings (`copilot/data/transcripts.py`). No AI and no number extraction: the text is
evidence, cited like a filing passage, and the verifier checks numbers against it as usual.

- **Speakers** are read from the common layouts: "Name -- Title" or "Name - Firm - Title" lines
  (Motley Fool, LSEG StreetEvents), "Name: ..." and "NAME, Firm: ..." prefixes (company sites), a
  name on its own line (with a participants list at the top), and a name line with a title line
  under it between dotted rules (FactSet CallStreet, many company PDFs). Company or analyst comes
  from the participants lists, then the title (does it name the company, another firm, or
  "Analyst"?), then the operator's introduction ("from Keith Weiss with Morgan Stanley"). Every paragraph starts with its speaker, "Keith Weiss (analyst, Morgan Stanley): ...",
  so an analyst's claim is never read as the company's. Operator lines are dropped.
- **Prepared remarks and Q&A** are separate sections (`call_remarks`, `call_qa`), split at the Q&A
  heading or the operator's first question.
- **PDFs:** running headers, footers and page numbers are removed, paragraphs rebuilt from the
  layout, and each paragraph keeps its page, shown in citations ("Q&A, pages 3-4"). A scanned PDF
  (no text layer) is refused: OCR errors would go into search unnoticed.
- **Checks before saving**, each stopping the load with its reason (`--force` after checking):
  the call date from the header (or `--date`, which must agree with it); the quarter, taken from the
  fiscal calendar (last quarter end before the call), must match the one the transcript names
  ("Q1 2026", "fiscal year 2026 first quarter"); a call over 120 days after its quarter; the same
  call with different text (`--replace`), or two calls for one quarter; a name-like line not taken as
  a speaker, whose words would otherwise go to the previous speaker. Every speaker found is printed.
  The same call loaded as PDF and as text is recognised as identical.
- **Time:** a transcript covers its quarter, so "Q1 fiscal 2026" searches the 10-Q, the release and
  the call. "The last earnings call" searches only calls. With `--as-of` a call is seen from 23:59
  Eastern on its day (`--available` to change).
- Transcripts are search-only: change detection, briefs and the health check don't see them.
- **Cost note:** the agent's search tool description now mentions transcripts, so cached agent
  answers no longer match; `scripts.agent_eval` pays once to re-run. `ask` prompts change only when
  a transcript passage is retrieved.

**Tested on real transcripts** (not kept in the repository; they're copyrighted): JPMorgan's own
PDF, Walmart's FactSet PDF, Target's LSEG PDF and Microsoft's investor-relations web page. All four
pass every check with every speaker on the right side, and a sentence-by-sentence comparison with
the PDFs' text found nothing missing except operator lines and page furniture. What they exposed,
now fixed: analysts written "MARK MURPHY, JP Morgan:" were silently given to the previous speaker; a
title line "Analyst, UBS Securities LLC" was read as a participants heading, cutting the call short;
dotted rules and speakers heading several pages were removed as running headers; "Director" at a
bank was read as a company director; disclaimers and the rest of a web page (menus, "END") were
taken as speech; "20-Aug-2026" wasn't read as a date. Each has a test on an invented file with the
same layout (`tests/fixtures/transcripts/`, rebuilt by `make_pdfs.py`).

**Measuring search on calls.** `eval/rag_transcripts.json` has 24 questions on the four calls above
(JPM 3Q26, WMT Q2 FY27, TGT Q2 2026, MSFT Q1 FY26), in five kinds: guidance, an answer only given in
Q&A, an analyst's premise (the analyst states a figure, management gives a different one: "$2
billion on AI" vs "$700 million"), who said it (CEO vs CFO), and a call named by period. Each names
the words a correct passage must contain, that they must come from a transcript, and who must be
speaking them; the answer's words in an analyst's question count as a miss.

```bash
python -m scripts.ingest JPM WMT TGT MSFT                          # their filings, if not loaded
python -m scripts.ingest_transcript JPM 3q26-earnings-transcript.pdf    # and the other three
python -m scripts.rag_eval --questions eval/rag_transcripts.json --show-misses
python -m scripts.rag_eval --questions eval/rag_holdout.json --forms 10-K,10-Q,8-K   # without calls
python -m scripts.rag_eval --questions eval/rag_holdout.json                         # with calls
python -m scripts.agent_eval --questions eval/agent_transcripts.json    # uses the AI: costs money
```

The last two `rag_eval` lines show whether loading calls pushed filing passages out of answers to
filing questions (on real data they didn't: the hold-out results were identical with and without
the four calls).

First real run (four calls plus each company's filings): 18 of 24. Of the six misses, one was a
bug: "2027 expenses on the last earnings call" took 2027 as a period with no filings and widened
the search to every recent filing; now a forecast year beside a period that resolves no longer
widens it. Four were wrong questions: three asked about Microsoft in the present tense ("What Azure
growth is Microsoft guiding to?") although the loaded call is a year older than its latest 10-K, and
one was answered in Target's earnings release as well as the call. They now name the call or its
quarter. One is a real miss: "What's the FY26 capex growth outlook?" ranks other Amy Hood passages
above the one that answers it, which says "total spend" rather than "capex"; it stays as it is. With the calls alone in the index (no filings), all 24 questions were found
(MRR 0.70); that is the easy case, and the questions were written after reading the calls, so
they flatter it. Questions written by someone else, before looking, are the honest test.

Not supported: investor presentations; OCR. If a real transcript is refused or a speaker misread,
add a cut-down copy with invented words to `tests/fixtures/transcripts/` with a test.

## What's new in v30

**After updating, re-run `python -m scripts.ingest` for your companies** (or `python -m scripts.rag_testbed --refresh`).
Filing documents come from the download cache, so it's quick; earnings press releases are new downloads.
Without it, the new table and press-release sections don't exist yet.

- **Tables are kept, as readable rows.** Number tables used to be deleted. Each is now written out row by row,
  every value with its column heading and unit ("Intelligent Cloud: Three Months Ended December 31, 2024
  $25,544 million"), in its own `<section>_tables` section. Segment figures and operating statistics, which
  XBRL company facts doesn't have, become searchable and checkable. Ordinary sections are unchanged, and
  change detection, briefs and the health check ignore table sections.
- **Earnings press releases are searched,** labelled with the quarter they report. They're where a quarter,
  Q4 especially, is discussed on its own.
- **Hybrid search with the neural model is the default** for `ask` and the agent (BM25 if
  sentence-transformers isn't installed; `COPILOT_RETRIEVAL` overrides). Confirm on more questions with
  `python -m scripts.rag_eval --questions eval/rag_generated.json --compare --embedder st`.
- **Questions are understood once, as a structure** (`copilot/analysis/query.py`), shown above the answer:
  "I understood: MSFT · metric: gross margin · period: Q1-Q3 fiscal 2025 · start versus end". Its kind picks the
  evidence: passages; plus the metric's values; plus calculated changes; plus detected filing changes.
- **Change questions must name a period,** or are answered with what to add ("over the last 4 quarters",
  "since fiscal 2023"). Events ("since the pandemic") must be given as a date. Quarter ranges and lists are
  read correctly: "Q1 to Q3 fiscal 2025", "Q1, Q2 and Q3", "Q4 FY24 to Q2 FY25".
- **Change evidence:** a named metric's values per period, with the changes calculated in code; and every
  detected change on the topic (added, deleted, reworded paragraphs, before and after), searched directly
  rather than through the AI labels. The agent has the same search as a new tool, `search_changes`.
- **Change questions share slots by period,** always including the first and last, in time order. Passages
  are tagged quarter, year to date or full year (carried from headings), and matching ones get a boost.
- **Search:** synonyms scored once per phrase (a long expansion can't outweigh the question's own words);
  "securities", "sales" and "customs" no longer merge with other words; long passages are embedded in
  pieces, so nothing is lost to the model's 512-token limit; an optional re-ranker (`--rerank`).
- **More checks on answers** (flagged, not removed): "rose" against a fall, a sentence naming a period but
  citing another, counts and years in claims ("for 3 years"), and sentences with no citation. One retry when
  sentences are removed; an optional faithfulness check by a second model call (`--faithfulness`).
- **Smaller:** fiscal years named by their start year (Target, Home Depot, Lowe's); `rag_eval --rerank`;
  `scripts.table_threshold` to measure the table rule on real filings.

## Industry research: semiconductors

```bash
python -m scripts.industry_report --prepare          # first time: load and diff the 8 companies
python -m scripts.industry_report --summarize        # report + a verified AI summary
```

Writes `reports/semiconductors_YYYYMMDD.md`: key metrics; how much each company's risk factors and MD&A
changed versus the 10-K a year earlier; a matrix of new and rewritten paragraphs by theme (export controls
and China, AI demand, customer concentration, supply chain, tariffs, Taiwan, CHIPS funding, inventory,
energy); the most informative changes, quoted with their source; and revenue recognition changes. Every
line comes from the data. Default companies: NVDA, AMD, INTC, AVGO, QCOM, MU, AMAT, LRCX (`--tickers` to change).

## Market snapshot: stocks, rates, credit, FX, commodities, crypto

```bash
python -m scripts.market_snapshot --fetch            # download 2 years of prices (+ FRED if FRED_API_KEY)
python -m scripts.market_snapshot --summarize        # report + a verified AI note
python -m scripts.market_snapshot --as-of 2026-11-06 # as it looked at that day's close
```

Tracks the watchlist in `copilot/data/watchlist.json`: equity indices, Treasury and credit ETFs, the
dollar, EUR/USD, USD/JPY, gold, oil, Bitcoin, Ether, a spot bitcoin ETF and Coinbase (yfinance), plus
the fed funds rate, 2- and 10-year Treasury yields, investment-grade and high-yield credit spreads and
the VIX (FRED, free key). Reports returns over 1 week, 1 month, year to date and 1 year; basis-point
changes for yields and spreads; the 2s10s curve; volatility; distance from the 1-year high; the week's
largest moves; and 3-month correlations (Bitcoin with the Nasdaq and gold, stocks with bonds and the
dollar). Every number is calculated in code and point in time; the optional note quotes them with fact
IDs and is checked by the verifier, and describes what moved, not why. The agent has the same data as
its `market_move` tool, so it can combine price moves with what companies' filings say.

## Market risk: banks

```bash
python -m scripts.ingest JPM BAC C WFC GS MS        # if not loaded (v30 or later, so tables are kept)
python -m scripts.market_risk                         # extract, save, flag, report
```

Reads each bank's 10-K and 10-Q market-risk section (Item 7A) and MD&A, where many banks put their
"Market Risk Management" disclosures, and extracts: VaR by risk type (interest rate, FX, equity,
commodity, credit, diversification, total) and statistic (average, high, low, period end); net interest
income and economic value of equity sensitivity by rate shock (+200bp, -100bp...); backtesting
exceptions; trading loss days; and VaR confidence level and holding period. Saved to the
`risk_metrics` table, each with its source. Flags: total VaR up over 20%; a risk type up over 50%;
backtesting exceptions rising, or at 5+ (the Basel yellow zone); a sensitivity changing sign; a change
in VaR methodology. Writes `reports/market_risk_YYYYMMDD.md` and a CSV of every number.
Layouts differ by bank: the report starts with extraction coverage, so check banks with few numbers.

## Part 1: collect the data

```bash
python -m scripts.ingest AAPL MSFT --max-filings 8
```

Downloads each company's filings, splits them into sections (risk factors, MD&A, ...),
pulls quarterly financials, and saves everything in `store/copilot.duckdb`.

## Part 2: analyse it

```bash
python -m scripts.analyze AAPL MSFT                   # free: no AI involved
python -m scripts.analyze AAPL --show-changes         # see what changed in the latest filing
python -m scripts.analyze AAPL --classify --limit 40  # AI labels up to 40 changes (asks first)
```

What it does, in order:

1. **Finds what changed.** Each filing is compared with the same filing a year earlier
   (this year's 10-K vs last year's; Q2 vs last year's Q2). Every paragraph is marked as
   unchanged, reworded, added, deleted, moved, or "numbers only" (same sentence, new figures).
   Only reworded, added and deleted paragraphs go to the AI; the rest is routine.
   Heavily rewritten paragraphs are matched in a second pass. When a match is confident it's
   recorded as reworded; when it's ambiguous, the added or deleted paragraph is sent to the AI
   together with its likely counterpart, so a rewrite isn't mistaken for a removal.
2. **Computes the financials.** Growth, margins, free cash flow, cash conversion, receivable and
   inventory days, leverage, return on equity, using only data public at the time.
3. **Raises flags.** Simple rules such as "gross margin down more than 200bp" or "inventory days
   15% above average". Thresholds are listed in `copilot/analysis/financials.py`.
4. **Labels the changes (optional, uses the AI).** For each change: topic, whether it's good or
   bad news for shareholders, how material it is (0 to 3), and one sentence on why. The AI is not
   told which company it is reading, so it has to judge from the text alone.

Results are cached: re-running never pays twice for the same change.

**After upgrading the diff, re-run `scripts.analyze` for each ticker.** Some changes get a new
type (a "deleted" that was really a rewrite becomes "modified"), which gives them a new ID. Labels
on the old IDs stay in the database but no longer match anything. On the AAPL/MSFT data this
affected 4 of 60 blind-scored changes. To re-label just the changes about one topic, cheaply:

```bash
python -m scripts.analyze MSFT --classify --match OpenAI
```

## Part 3: write a brief

```bash
python -m scripts.brief MSFT --facts-only      # free: the fact sheet only
python -m scripts.brief MSFT                   # the full brief (uses the AI writer)
python -m scripts.brief MSFT --as-of 2025-06-01  # as an investor would have seen it then
```

Output goes to `briefs/`: the brief, plus the fact sheet the writer was given.

How it works:

1. **Every agent contributes facts.** Financials, valuation (multiples vs the company's own
   5-year history, and a reverse DCF: what growth today's price implies), peers (from
   `peers.json`, which you edit), market performance, and AI-labeled filing changes.
   Each fact gets an ID, like `[F12]`, and a source.
2. **The AI writes from those facts only**, citing an ID after every number. It is told not to
   use outside knowledge, calculate new numbers, or make recommendations.
3. **A verifier checks every number** against the facts cited in the same sentence. Sentences
   that fail are removed and listed at the end of the brief with the reason, so nothing
   disappears silently. A sources table maps every cited ID to its value and origin.
4. **Claims that something was removed or is new are checked too.** If a brief says a disclosure
   was removed (or is new) while citing a deleted (or added) paragraph, and the other filing has a
   similar paragraph, the sentence is flagged with a warning and the similar paragraph is quoted,
   so you can judge whether it was really a rewrite. Flagged, not deleted: the evidence is a
   similarity match, right about 2 in 3 to 3 in 4 times, while number checks are near-certain.
   Other statements without numbers are not checked.

## Ask a question across filings (RAG)

```bash
python -m scripts.ask MSFT "How has capex guidance changed over the last four quarters?"
python -m scripts.ask MSFT,AAPL "How do they each describe AI-related risk?"
python -m scripts.ask MSFT "What did they say about litigation?" --as-of 2025-01-01
```

This is the one part of the project that needs retrieval: everywhere else, the code already knows
exactly which text to hand the AI (a diff, a fact sheet), so there is nothing to search for. Here
the question could be answered by a paragraph in any filing, so it genuinely needs to be found.

- **Chunking** (`copilot/analysis/rag.py`): filing paragraphs are grouped into overlapping windows
  per section per filing.
- **Retrieval**: a BM25 sparse index (classic term-frequency search, no embedding API needed)
  ranks chunks against the question. It matches words rather than meaning, so the additions below
  bridge the most common gaps between how analysts ask and how filings are written.
- **Answering and verification** (`copilot/analysis/qa.py`): each retrieved chunk becomes a
  citable fact, same as a brief's computed facts, and the same verifier checks every number the
  AI states against the passage it cites.

### How retrieval finds passages

Retrieval is keyword search (BM25) with four additions, each measured on the test below:

- **Plurals are folded**, so "margins" finds "margin".
- **Analyst shorthand is translated** into filing words: "capex" also searches "capital
  expenditures" and "additions to property and equipment", "buy back" searches "repurchase",
  "FX" searches "foreign exchange". The list is `SYNONYMS` in `copilot/analysis/rag.py`; add to it
  when a question misses because the filing uses different words.
- **Repeated boilerplate is dropped.** 10-Qs repeat the same risk paragraphs every quarter; only
  the newest copy is kept, so the 8 slots hold 8 different passages.
- **Questions about change are spread across filings.** "How has X changed over time" gets at most
  2 passages per filing, and keeps the same paragraph from different years, since an unchanged
  paragraph is itself an answer. The time phrase decides the spread but isn't searched for.

### Time windows: which filings a question is about

Every answer starts with one line saying which filings were searched and why
(`copilot/analysis/periods.py`). The window comes from the question:

| The question says | Window searched |
|---|---|
| a period: "fiscal 2025", "Q3 FY24", "H1 2024", "since 2022", "before 2023", "the 2010s" | that period, using each company's own fiscal year (Apple: Sep, Microsoft: Jun, Walmart: Jan) |
| a date or month: "March 31, 2025", "December 2024", "the six months ended March 31, 2025" | the quarter(s) containing it, read as a calendar date (Dec 2024 is Microsoft's fiscal 2025 Q2) |
| a relative phrase: "last quarter", "past 6 months", "a year ago", "year to date", "TTM" | counted back from `--as-of` (default: now) |
| the future: "next year", "fiscal 2027" | the latest filings, where any outlook is, and the answer says so |
| nothing, about the current state ("what are their risks?") | the latest 10-K and the 10-Qs after it, so a since-deleted paragraph isn't shown as current |
| nothing, about change ("how has X changed?") | every loaded filing, spread across them, with a note to add a span |
| an event: "since the pandemic" | every loaded filing, with a note: events can't be dated, give the date |

The finest unit is one 10-Q, so weeks and months map to the quarter that contains them. If no
loaded filing fits, the answer opens with a bold warning and the model is told the passages are
from other periods. `python -m scripts.rag_eval --questions eval/rag_periods.json` measures this;
`--no-time-window` shows the old behavior for comparison.

### Testing retrieval

```bash
python -m scripts.rag_eval                                   # free, no AI
python -m scripts.rag_eval --questions eval/rag_holdout.json --show-misses
```

Each question in `eval/` names the passage a correct answer needs. The report gives hit@8 (share
of questions whose answer passage was retrieved), MRR (how high it ranked; 1.0 = always first) and,
for over-time questions, how many different filings the passages came from.

| | Original | Now |
|---|---|---|
| Tuning set (21 questions), questions in the filing's own words | 100% | 100% |
| Tuning set, questions in analyst words ("backlog", "layoffs") | 50% | 100% |
| Hold-out set (12 questions, never tuned on) | 42% | 92% |
| Over-time questions: different filings in the results | 4.3 | 6.7 |

The synonym list was written while looking at the tuning set, so its 100% flatters it; the
hold-out set is the honest number. The 92% was measured on an earlier database; on the database
as of October 2026 (Apple and Microsoft filings since 2018) the hold-out set is at 67% with the
same code (v31 and v34 give identical results). All four misses are words the list doesn't map:
"SBC", "short-term borrowing", "pay out to shareholders", and "services business" losing to risk
boilerplate. Hybrid (LSA) scored 58% and dense 50%, so keyword search stays the default. Keep it honest: don't edit the synonym list to fix a hold-out
miss. Write new hold-out questions instead.

### Loading more companies for testing

```bash
python -m scripts.rag_testbed                  # 22 companies, 11 industries, filings since 2022
python -m scripts.rag_testbed --tier full      # 47 companies
python -m scripts.rag_testbed --check-only     # report what's loaded, no downloads
```

Companies are in `eval/rag_companies.json`. Already-loaded companies are skipped, so it can be
re-run after an interruption; a failing company is reported with its reason and the rest continue.

### Generating more test questions

```bash
python -m scripts.gen_questions --per-company 25        # cheap model, asks before spending, cached
python -m scripts.rag_eval --questions eval/rag_generated.json --compare --embedder st
```

Samples passages from your filings and has the model write the question an analyst would type,
in shorthand, plus the exact phrase that answers it. Questions are dropped automatically if the
phrase isn't in the passage, is boilerplate, or the time phrase doesn't select the right filing.
Each is tagged "shorthand" or "echo" by how much of its wording comes from the passage, so the
results show how each search mode copes with different wording. Spot-check
`eval/rag_generated_review.csv`; use a different `--seed` for a second, independent set.

### Tuning the settings

```bash
python -m scripts.rag_tune            # a few minutes, no AI calls; --quick for a smaller grid
```

Tries BM25's k1 and b, the synonym weight, how change questions are spread over filings, and
the number of passages per answer. Settings are chosen on `eval/rag_questions.json` only, then
compared with the current ones question by question on never-tuned questions
(`rag_holdout.json`, `rag_newcos.json`). It recommends a change only if that holds up there and
the wins are unlikely to be luck (sign test). Ties go to the current settings. To apply a
recommendation, change the defaults in `rag.Retriever.__init__`.

### Keyword vs vector vs hybrid search

```bash
python -m scripts.rag_eval --compare --questions eval/rag_holdout.json               # LSA vectors
pip install sentence-transformers
python -m scripts.rag_eval --compare --questions eval/rag_holdout.json --embedder st # neural vectors
```

Retrieval has three modes (`--retrieval` in `scripts.ask`): `bm25` (keyword), `dense` (vector
similarity between question and passage embeddings) and `hybrid` (both, merged by reciprocal rank
fusion, which combines ranks rather than raw scores because the two are on unrelated scales).
Two embedding backends: `lsa`, learned from the filings themselves with no download, and `st`, a
local neural model (BAAI/bge-small-en-v1.5) whose embeddings are cached in `store/embeddings/`.

Hold-out results with LSA vectors:

| Mode | hit@8 | MRR |
|---|---|---|
| bm25 | 92% | 0.56 |
| dense (LSA) | 67% | 0.45 |
| hybrid (LSA) | 75% | 0.51 |

LSA made retrieval worse: a few thousand passages per company is too little text to learn word
meanings from, so it adds noise to a keyword search that already handles analyst vocabulary.
Keyword search stays the default until a vector mode beats it on the hold-out set.

## Research agent: the AI decides what to look up

```bash
python -m scripts.agent "Is AI spending hurting Microsoft's margins?"
python -m scripts.agent "How did Apple's margins look?" --as-of 2025-06-30
python -m scripts.agent --chat          # follow-up questions remember earlier answers
```

`ask` always does the same thing: one search, then an answer. The agent plans. It has four tools
and chooses which to call, in what order, until it can answer:

| Tool | Gives it |
|---|---|
| `search_filings` | Filing passages (what management said, risks, contracts), cited as [R..] |
| `get_company_facts` | The brief's facts by topic: profitability, cash and balance sheet, flags, valuation, peers, market |
| `get_metric_history` | Any metric over recent quarters, including reported figures like capex for every loaded company |
| `get_filing_changes` | AI-labeled filing changes, with rewrite evidence (the labels miss about half of material changes, and the agent is told so) |

Safeguards: a step limit (after which it must answer, with tools switched off); tool errors go back
to the AI as messages it can correct instead of crashing; repeated identical calls aren't re-run;
every tool result is a citable fact, and the answer goes through the same verifier as briefs.
That includes two checks without numbers: removal claims about possible rewrites, and comparisons
in words ("capex doubled"), which are calculations the writer isn't allowed to make. Both are
flagged for you to judge. With `--as-of`, every tool sees only data public on that date. The
answer ends with its sources and the steps taken.

**Evaluating it** (uses the AI, so it costs money; token use is printed):

```bash
python -m scripts.agent_eval
```

Nine questions in `eval/agent_questions.json`, each naming evidence a good answer must cite
(e.g. the OpenAI question must cite a passage with "exclusive to Azure" or "right of first
refusal"), the tools it should use, a point-in-time question checked for data from after its
date, and one question it can't answer (Tesla isn't loaded) to check it says so. Answers are saved
to `eval/agent_runs/` to read, and the run lists every sentence the verifier removed and why.

**First run (Sonnet, 9 questions):** 9/9 passed, 2.9 tool calls per question on average, adapting to
the question (1 call for valuation, 6 for the Apple vs Microsoft comparison). But the verifier
removed 14 sentences, and 10 of those were verifier bugs, not writer errors: range citations
(`[F25-F32]`), a unit written once for a list ("1.1, 1.0 and 0.2 percentage points"), a range dash
read as a minus sign ("44.9%-48.9%"), "mid-20s" read as 20, and "U.S." ending a sentence. All fixed.
Replaying the agent's exact tool calls for three of the answers: 8 of their 10 removed sentences
now pass (every number matching a cited fact), 1 is flagged ("doubled"), 1 is still removed (a
genuine uncited number), and none of the sentences kept before were affected. **Second run:** 3
removed (down from 14), of which 2 were still verifier bugs ("+3.6 pts" and "53-point" units, now
fixed) and 1 a genuine writer mistake (the peer median cited with the wrong fact ID). A pass means the
answer cited the right evidence; it doesn't grade completeness or reasoning, so read the answers.

## Checking the AI against an analyst

```bash
python -m scripts.labels export --n 60           # writes labels_to_score.csv
# score each change in Excel: my_materiality (0-3), my_direction (d / i / n); save as CSV
python -m scripts.labels score labels_to_score.csv
```

You score blind: the file never shows the AI's answer, so its score can't anchor yours. The
report gives exact and within-one agreement, weighted kappa, direction agreement, whether the
AI scores higher or lower than you on average, and the biggest disagreements.

### Comparing prompt versions

Every prompt version is kept in `classify.py` (`PROMPTS`), and labels from different versions are
stored side by side instead of overwriting each other. To compare versions fairly, run them on the
**same** changes:

```bash
python -m scripts.labels relabel --version classify-v3   # v3 labels for every change you scored
python -m scripts.labels relabel                         # same for the current version
python -m scripts.labels compare                         # side by side, on shared changes only
```

Comparing versions on different changes would mix up "better prompt" with "easier filings".

**Hold-out rule.** If a prompt was revised after looking at your scores, those scores flatter it.
Judge it on changes scored afterwards: export a fresh batch, score it blind, then

```bash
python -m scripts.labels compare --since 2026-10-05      # only human scores from that date on
```

**v3 to v4.** On 31 MSFT changes, v3's flags were always right (100% precision) but it caught only
39% of the changes the analyst rated 2+. Its misses were figures that reversed or sharply moved
being treated as routine MD&A, first-time disclosures scored 1, and substantive risk-factor
rewrites called "rewording". v4 adds explicit rules for these and a tie-break toward the higher
score. v4 was written after reading those 31 changes, so its result on them is not a fair test;
use the hold-out rule.

### Is a difference real or luck?

Two things can make one version look better without it being better:

- **Randomness in the AI.** The same prompt on the same change can give a different answer each
  run, and the current API has no setting (temperature or seed) to stop that. So measure it: label
  the same changes a second time with the SAME prompt, as an independent sample, and compare the two
  runs. Their difference is the noise floor; a gap between two prompt versions that isn't clearly
  bigger than it is noise. (Once made, answers are cached, so re-running a command is repeatable.)

  ```bash
  python -m scripts.labels relabel --sample 2
  python -m scripts.labels compare --versions classify-v5 "classify-v5#s2"
  ```

  In one case, v5 appeared to raise recall from 44% to 53% over v4 even though the only thing it
  changed affected 1 of the 56 scored changes; run-to-run noise is the likely explanation.

- **Too few scored changes.** With about 38 changes rated material, one change caught or missed
  moves recall by about 3 points. `compare` now says how many material changes each version
  caught that the other missed, and how often a split that uneven would happen if the versions
  were equally good (a sign test: 2 gained vs 0 lost happens 50% of the time by chance; it takes
  roughly 8 vs 1 to be convincing). It also gives a 90% range for each difference, from
  resampling the scored changes. A range that includes 0 means the difference could be luck.
  Scoring more changes (`labels export --n 60`, then `score`) is the only way to detect smaller
  real differences.

### Measured quality, and its limits (56 blind-scored AAPL/MSFT changes)

- **Precision is high:** of the changes the AI rates material (2+), you agree on about 90% or more,
  in every run of every prompt version.
- **Recall is low and unstable:** it catches roughly 45% to 65% of the changes you rate material,
  and two runs of the same prompt differed by 12 points (4 changes). Use AI-flagged changes as a
  starting list, not a complete one; important changes can be missing from a brief.
- **No prompt version is measurably better than another.** v4 vs v5 differed by less than v5
  differed from itself.
- **Part of the gap is definitional:** you rated 63% of changes material; the rubric says most
  changes are 0 or 1. Whose standard is right is a decision, not something a prompt can fix.
- Ideas not yet tested, in likely order of value: reasoning before the score (the answer format
  currently asks for the score first), example changes for each score, a yes/no "material?"
  question instead of 0 to 3, one change per request instead of batches of 8, a stronger model,
  and voting across several runs.

## Checking a company's data before trusting it

```bash
python -m scripts.check_company --all
```

Everything was first built on AAPL and MSFT. Other companies break other assumptions, so each one
should pass this health check (free, no AI) before its briefs or agent answers are trusted:
parsing (required sections present, nothing cut off, no page headers in the text), the diff
(filings broadly similar to a year earlier), financials (no missing quarters, no impossible
values), computed metrics, prices and splits, point-in-time dates, and the headline revenue and
net income to compare with the company's own annual report.

**What it found on its first run**, on the four peers (financials only) and Apple, none of which
had been checked before. All verified against the raw SEC data, all fixed:

| Company | Problem | Cause |
|---|---|---|
| AMZN | 274 trailing-twelve-month figures stored as fiscal years | Any 12-month period counted as a year; now only annual reports (or periods the company marks as a full year) do |
| ORCL | Q4 missing every year | The 10-K tags the year under two concepts and the 10-Qs under one; a concept was chosen before looking for the matching nine months |
| GOOGL | 4 missing Q4s | The same cause |
| AAPL | 12% of paragraphs started with a page header ("Apple Inc. \| 2025 Form 10-K \| 12") | Headers glued to the text below them; 92 fake changes in the diff came from page renumbering |

Rebuilding all six companies with the fixes changed **no existing value**: it only added the
missing quarters (Alphabet's Q4 2023 revenue comes out at $86.31bn and Oracle's fiscal 2025 Q4 at
$15.90bn, matching what they reported) and removed the mislabeled years. Re-parsing all 24
AAPL/MSFT filings keeps every paragraph in the same position, so stored labels and blind scores
still match after re-running `ingest`.

**Second run, on five new companies, found that the health check itself was too weak.** Ingest
showed the parser failing on three of them (Intel: a 120-character MD&A, no risk factors or
statements; JPM: a 300-character MD&A and no quarterly revenue; NVIDIA: 10-K financial statements
as a one-line cross-reference), yet the check passed almost everything. It compared each section
with the same company's other filings, so a parse that fails identically in every filing looked
normal. It now also checks absolute section sizes, treats parser warnings about required sections
as failures, requires quarterly revenue to reach the latest filing, and recognises financial
companies, where free cash flow, net debt, EBITDA, cash conversion and DSO don't apply. Headline
revenue and net income were right for all five (JPM 2024 net income $58.47bn, Walmart FY2025
revenue $680.99bn, NVIDIA FY2025 revenue $130.50bn, J&J 2024 revenue $88.82bn, Intel 2024 net
loss $18.76bn): the financial data generalises; the filing-text parser doesn't yet. To fix a
company's parsing, package its filings with `python -m scripts.export_samples TICKER`.

**Fixed from the exported filings:**

- **Non-standard layouts.** When a section's Item-based text is too small to be real, the parser
  now falls back to finding the section by its title, skipping table-of-contents entries and
  treating repeated titles as running page headers (JPM prints its MD&A title on all 41 pages). It
  also follows a table of contents to a section with no heading in the body (JPM's 10-Q), and
  looks under Item 15 for financial statements (NVIDIA). Recovered: Intel's 10-K MD&A (51k
  characters, from 0), risk factors (103k) and statements (141k); JPM's MD&A (321k in the 10-K,
  193k in the 10-Q); NVIDIA's 10-K statements (78k). It only runs below a section's minimum size,
  and re-parsing all 24 AAPL/MSFT filings gives identical results, so it can't change anything that
  already parsed. One false heading was caught along the way: Intel's glossary lists "MD&A
  Management's Discussion and Analysis" as an abbreviation.
- **Bank revenue.** Banks report net interest income and noninterest income, not one revenue line,
  so JPM had no quarterly revenue after 2014. Revenue is now their sum when no revenue figure
  exists, which matches JPM's reported annual revenue to the dollar in every year 2018-2025.
- **Bank metrics.** A company reporting no cost of goods, gross profit, capex or operating income
  is treated as financial: free cash flow, cash conversion, accruals, DSO, net debt, EBITDA and
  interest coverage are left out (JPM's operating cash flow swings by hundreds of billions with
  trading and deposits), along with the flags built on them. Margins, growth and ROE remain.

**First results on the five new companies** (never tuned on; questions written before seeing their
data): search found the answer for 16 of 16 questions; the agent passed 7 of 8, recovering from
tool errors, with no data leaking past an as-of date across Walmart's January year. The failure was
the test's: asked for JPM's gross margin, the agent correctly said banks have none and offered net
margin and ROE instead, which the scoring counted as "citing facts". Fixed from that run: the agent
sending lists as comma-separated text (three failed retries on Intel), quarter labels like "Q1'25"
and "Q3/Q4'25" being checked as numbers, a year picking up a unit ("mid 2025 to $683m"), and a tool
description still saying computed metrics existed only for AAPL and MSFT, which the agent repeated.
Re-running those two questions passed both, but exposed something worse that the score hid: for
JPM's gross margin the agent called no tools and still wrote "I pulled its profitability data
[F1]", an invented citation. The verifier removed those sentences, as designed. Now an answer citing
an ID no tool returned is sent back once to do the lookup, the instructions say to look things up
even when it thinks it knows, and the evaluation fails any answer left with an invented citation.
The next run called the tool and cited nothing invented, but "failed" because the test looked for
fixed phrases and the answer said "banks do not report a gross margin" ("do", not "does"). The test
now recognises a negation near a verb of availability (not / n't / no ... available, apply,
report, meaningful, exist ...), checked on all three real JPM answers and still rejecting answers
that give a figure. Checking meaning with patterns stays brittle; a second AI call as a judge would
be sturdier, at a small cost per question.

New companies to test next, each stressing something AAPL/MSFT don't: JPM (a bank, no gross
margin), WMT (January fiscal year), NVDA (January year, 2024 stock split), JNJ (large litigation
sections, the Kenvue separation), INTC (losses and impairments). Their search and agent questions
(`eval/rag_newcos.json`, `eval/agent_newcos.json`) were written before looking at their data.

## Coverage test: how many companies does it handle?

```bash
python -m scripts.coverage                      # 40 companies across 11 industries
python -m scripts.coverage --only Insurers      # or just some industries
```

Ingests each company in `eval/coverage_companies.json` (none used to build or tune the system),
runs the health check, and writes `eval/coverage_report.md`: the share of companies with no
health-check failure, results by industry, and failures grouped by cause, so the most common
causes get fixed first. Companies already loaded are skipped, so an interrupted run continues
where it stopped. Free; the download takes a while.

**First run: 35 of 40 companies (88%) passed** with no manual fixes, including all four banks,
brokers and payment companies, every healthcare, consumer, utility and media company, and the odd
fiscal years of Costco and Nike. The five failures had four causes, all fixed and checked on the
companies' real filings:

| Company | Cause | Fix |
|---|---|---|
| IBM, Progressive | MD&A and statements not in the 10-K at all: "incorporated by reference" from the annual report, attached as Exhibit 13 | When a section is too small and points to the annual report, fetch Exhibit 13 from the filing's document list and read the section from it |
| Chevron | Every page header ends in a "Financial Table of Contents" link, and its MD&A has a "Consolidated Statement of Income" subsection that split it in two | Strip navigation links before matching titles; a title repeated on many pages runs from first to last occurrence |
| GE | Headings run into the paragraph ("RISK FACTORS. The following...") and the MD&A title ends "(MD&A)" | Recognise upper-case run-in headings and the suffix |
| IBM | Q4 2021 revenue $3.3bn (actual ~$16.7bn): after the Kyndryl spin-off the 10-K's full year excluded it and the 10-Qs' nine months included it | A derived quarter of revenue, cost of goods or gross profit far from its neighbours is dropped: missing is reported, wrong isn't |

Re-parsing all 24 AAPL/MSFT filings still gives identical results, and rebuilding the financials of
the 14 companies with raw data on hand changed no value except IBM's two bad quarters and one 2010
Oracle quarter.

**Second run: 38 of 40 (95%).** Progressive, GE and Chevron now pass (Progressive's MD&A comes from
its Exhibit 13). Still failing: IBM, whose annual report apparently titles its MD&A in a way not yet
recognised, and Realty Income, two of whose 10-Qs have no MD&A (it seems to have been filed under
risk factors). The run also exposed a misclassification: Realty Income, a REIT, was treated as a
bank because it lacks the same industrial lines, which removed net debt, the key REIT number. A
company is now treated as a bank only if it also reports net interest income (JPM does, no other
company in the test set does).

The last two, from their real filings: IBM's annual report prints its running headers as
"Management Discussion International Business Machines Corporation and Subsidiary Companies" (page
number in front on even pages), so a line that starts with a section title and repeats on many
pages now counts as that section's header (IBM's MD&A: 116k characters, from the 116-character
pointer). Realty Income's 2025 10-Qs head their MD&A "Item 7" (the 10-K number; a 10-Q's is Item
2), so the MD&A ran on inside the financial statements; an Item heading with the wrong number but
a section's title is now matched by title. Both changes leave all 24 AAPL/MSFT filings and every
earlier sample filing identical, except IBM's 10-Q statements, now captured (65k, from 0).

## Where things are

| Folder | Contains |
|---|---|
| `copilot/data/` | Part 1: SEC access, filing parser, financials, prices; `transcripts.py` (earnings call transcripts) |
| `copilot/analysis/` | Part 2: `diff.py` (what changed), `classify.py` (AI labels, every prompt version), `financials.py` (metrics and flags), `llm.py` (AI connection). Q&A: `rag.py` (retrieval), `embed.py` (vectors for dense/hybrid search), `qa.py` (answer and verify). Agent: `agent.py` (the loop), `agent_tools.py` (its four tools) |
| `copilot/store/db.py` | Database tables |
| `scripts/` | The commands you run (`ingest_transcript.py` to load a call transcript, `agent.py` and `agent_eval.py` for the research agent, `check_company.py` for the data health check, `coverage.py` for the multi-company test) |
| `eval/` | Retrieval test questions: `rag_questions.json` (tuning) and `rag_holdout.json` (never tuned on) |
| `tests/` | Checks that run without internet or API costs |
