# FinSight: See Finance Clearly

FinSight is an AI finance **education** assistant for beginner investors. It
explains concepts in plain language using a curated knowledge base, shows live
market data, analyzes a sample portfolio, and helps plan savings goals. Every
answer cites its sources and is labelled as education, not advice.

> ⚠️ FinSight is an educational tool. It does not give personalized financial,
> investment or tax advice.

**Status:** 🚧 In progress. See [Project status](#project-status).

---

## Architecture

FinSight uses a **router + specialists** design. A router reads each request
and sends it to one or more specialist agents. Each specialist has its own
tools. Anything that would save data (add a holding, save a goal) first pauses
for the user to approve it.

```mermaid
flowchart LR
    U([User · Streamlit]) --> R[Router]
    R --> QA[Finance Q&A<br/>QAAgent · finance spec]
    R --> TX[Tax Education<br/>QAAgent · tax spec]
    R --> MK[Market specialist]
    R --> PF[Portfolio specialist]
    R --> GL[Goals specialist]
    QA & TX --> KB[(Knowledge base<br/>Pinecone / NumPy)]
    MK --> MD[Market data tool<br/>yfinance → Alpha Vantage → cache]
    PF --> OK{Human OK?}
    GL --> OK
    OK --> DB[(Portfolio & goals data)]
    QA & TX & MK & PF & GL --> S[Answer + citations + disclaimer]
```

### Layers

| Layer | Folder | Responsibility |
|-------|--------|----------------|
| UI | `src/web_app/` | Streamlit app: Assistant, Portfolio, Markets and Goals tabs |
| Workflow | `src/workflow/` | Router, running several agents for two-part questions, approval step |
| Agents | `src/agents/` | Specialists that answer using only their tools and retrieved passages (`qa_agent.py` so far) |
| Tools | `src/tools/` | Plain Python functions: market data, portfolio math, goal math |
| RAG | `src/rag/` | Load articles → chunk by section → embed → vector store → retrieve → check citations |
| Core | `src/core/` | Settings, the OpenAI client (`LLMClient`), disclaimers, user profiles |
| Utils | `src/utils/` | Input validation, logging |
| Data | `src/data/` | 67 curated articles, glossary, sample portfolio |

### Finance Q&A and Tax Education: one class, two specialists

Finance Q&A and Tax Education are **the same `QAAgent` class built twice**
(`src/agents/qa_agent.py`). A small `QASpec` is the only difference:

| | Finance Q&A (`finance_qa()`) | Tax Education (`tax_education()`) |
|---|---|---|
| Knowledge base | 7 non-tax categories | `taxes` only |
| Prompt | Plain-language finance rules | Same rules, plus: never tell users how to file or reduce their own tax; say that limits change yearly and vary by state |
| Disclaimer | Educational only, not financial advice | Adds "not tax advice, check with a qualified tax professional" |
| When nothing matches | Suggests finance topics | Suggests general tax topics and a tax professional |

A new specialist of this kind is just another spec, so fixes to retrieval,
citations or profiles are made once.

### Request flow (Q&A example)

```
question → validate → embed → vector search (top 6, score ≥ 0.30,
                                limited to the specialist's categories,
                                steered by the user's level)
         → no matches? say so (the model is never called)
         → LLM answers ONLY from the numbered passages, citing [n],
           with the user's profile added to its prompt
         → check citations → add the specialist's disclaimer
         → answer + the passages it actually cited
```

### Citations

- Every passage shown to the model is numbered and labelled with its article
  title and section, like `[2] How a 401(k) Works - Contribution limits`.
- After the model answers, each `[n]` is checked against the passages it was
  given. A number it never saw is removed from the text.
- Sources are only the passages the answer cites, shown as title, section and
  the origin URL kept in the article's metadata. Nothing is cited that the
  model did not see.

---

## User profiles (no login)

There are no accounts. A **sidebar picker** chooses who is using the app: "New
user" or a saved profile. A new user sees a short **onboarding form** (name,
level, goals, risk comfort) in place of the page, or can skip it. Profiles are
saved on the user's own computer in `.data/profiles.db` (SQLite, git-ignored),
and the chosen profile lives in Streamlit's session state.

A profile changes behavior in two places you can demo:

1. **The prompt.** Every Q&A answer gets a short "About the user" block:
   level, risk tolerance and goals, plus a style rule (beginners get simple
   words and examples; intermediate users skip the basics; conservative users
   get clear downside warnings). The **name is never sent to the model**, and
   goals are labelled as information, not instructions.
2. **Retrieval.** Beginners are steered to beginner articles. If an article of
   another level is much more relevant (score at least 0.15 higher than the
   best beginner passage, up to half of the 6 results), it is moved to the
   front and marked "(more advanced)", so a beginner who asks about tax-loss
   harvesting still reaches the right article. Intermediate users get all
   levels ranked by relevance, since only 12 of the 67 articles are
   intermediate.

Two levels (beginner, intermediate) are used on purpose: they match the
article metadata, and there is no content written for experts.

## Design decisions

- **One gateway to OpenAI.** All model calls go through `LLMClient` (retries,
  timeouts, structured replies, embeddings), so agents never touch the SDK
  directly.
- **Answers are grounded or declined.** Specialists answer only from retrieved
  passages or tool results. If nothing relevant is found, they say so instead
  of guessing.
- **The model never does math.** Every number comes from a Python tool.
- **Retrieval can be filtered.** Both stores filter by a list of categories and
  by level (beginner or intermediate). The retriever prefers the user's level,
  promotes much more relevant passages of the other level, and fills from all
  levels when fewer than two good passages exist at the preferred level.
- **A backup vector store.** Pinecone is the main store. If it can't start,
  FinSight switches to a local NumPy index automatically.
- **Parts are passed in from outside.** Agents receive their settings, LLM
  client and store as arguments, so tests run with fakes and never call paid
  APIs.
- **Settings vs secrets.** Settings that aren't secret live in `config.yaml`;
  API keys live only in `.env`.
- **Local app data.** Profiles (and later the market cache) live in `.data/`,
  set by `storage.data_dir` in `config.yaml`. It is never committed.
- **Chunks follow the article's structure.** Chunking per `##` section makes
  chunks small, so `top_k` is 6 rather than 4.
- _(More added as each phase lands.)_

## Rate limits and caching

_To do (Phase 3)._ Alpha Vantage's free tier allows 25 calls a day. The plan:
yfinance first, Alpha Vantage as backup, every quote cached on disk with a
30-minute TTL, a daily call counter, and a data-age label on every price.

---

## Knowledge base

67 curated Markdown articles from public sources (investor.gov, irs.gov, etc.).
Each article's metadata header holds its title, category, level (beginner or
intermediate) and the source URL. Articles are split into chunks one `##`
section at a time, so a chunk never spans two headings (397 chunks in total).

| Category | Articles |
|----------|---------:|
| Budgeting & saving | 9 |
| Debt & credit | 8 |
| Investing basics | 10 |
| Markets & economics | 10 |
| Planning & goals | 6 |
| Retirement | 8 |
| Risk & diversification | 7 |
| Taxes | 9 |

---

## Setup

**Requirements:** Python 3.12, an OpenAI API key, and optionally Pinecone and
Alpha Vantage keys.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env   # then fill in your keys
```

| Key | Needed for |
|-----|-----------|
| `OPENAI_API_KEY` | Required: chat and embeddings |
| `PINECONE_API_KEY` | Optional: without it, the local NumPy index is used |
| `ALPHA_VANTAGE_API_KEY` | Optional: backup market data provider |

### Build the knowledge index (one time)

```bash
python scripts/build_index.py     # re-run after changing articles or chunking
python scripts/build_index.py --query "What is an ETF?"   # test search
```

### Run the app

```bash
streamlit run src/web_app/app.py
```

## Testing

```bash
pytest -q
ruff check .
```

Tests use fake OpenAI and vector store clients, so they need no API keys. The
sidebar and onboarding form are tested with Streamlit's built-in app tester.

---

## Project status

| Area | Status |
|------|--------|
| Config, logging, validation, `LLMClient` | ✅ Done |
| Knowledge base (67 articles) | ✅ Done |
| RAG pipeline (chunker, Pinecone/NumPy, retriever) | ✅ Done |
| Section-level chunks and citations | ✅ Done |
| Finance Q&A and Tax Education specialists (`QAAgent`) | ✅ Done |
| User profiles: store, sidebar picker, onboarding form | ✅ Done |
| Profile used in prompts and in level-based retrieval | ✅ Done |
| Market data tool and Markets tab | ⬜ Next |
| Router and Assistant tab | ⬜ |
| Portfolio specialist and approval step | ⬜ |
| Goals specialist | ⬜ Stretch |

---

## Disclaimer

FinSight explains financial concepts and shows illustrative calculations. It
does not know your full situation and cannot recommend specific investments.
For decisions about your money, consider speaking with a licensed financial
professional.
