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
    R --> QA[Finance Q&A<br/>RAG specialist]
    R --> TX[Tax Education<br/>RAG specialist]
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
| Agents | `src/agents/` | Specialists that answer using only their tools and retrieved passages |
| Tools | `src/tools/` | Plain Python functions: market data, portfolio math, goal math |
| RAG | `src/rag/` | Load articles → chunk → embed → vector store → retrieve with citations |
| Core | `src/core/` | Settings, the OpenAI client (`LLMClient`), disclaimers |
| Utils | `src/utils/` | Input validation, logging |
| Data | `src/data/` | 67 curated articles, glossary, sample portfolio |

### Request flow (Q&A example)

```
question → validate → embed → vector search (top 4, score ≥ 0.30)
         → no matches? say so (the model is never called)
         → LLM answers ONLY from the numbered passages, citing [n]
         → add disclaimer → answer + sources
```

---

## Design decisions

- **One gateway to OpenAI.** All model calls go through `LLMClient` (retries,
  timeouts, structured replies, embeddings), so agents never touch the SDK
  directly.
- **Answers are grounded or declined.** Specialists answer only from retrieved
  passages or tool results. If nothing relevant is found, they say so instead
  of guessing.
- **The model never does math.** Every number comes from a Python tool.
- **A backup vector store.** Pinecone is the main store. If it can't start,
  FinSight switches to a local NumPy index automatically.
- **Parts are passed in from outside.** Agents receive their settings, LLM
  client and store as arguments, so tests run with fakes and never call paid
  APIs.
- **Settings vs secrets.** Settings that aren't secret live in `config.yaml`;
  API keys live only in `.env`.
- _(More added as each phase lands.)_

## Rate limits and caching

_To do (Phase 3)._ Alpha Vantage's free tier allows 25 calls a day. The plan:
yfinance first, Alpha Vantage as backup, every quote cached on disk with a
30-minute TTL, a daily call counter, and a data-age label on every price.

---

## Knowledge base

67 curated Markdown articles from public sources (investor.gov, irs.gov, etc.).
Each article's metadata header holds its title, category, level (beginner or
intermediate) and the source URL.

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
python scripts/build_index.py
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

Tests use fake OpenAI and vector store clients, so they need no API keys.

---

## Project status

| Area | Status |
|------|--------|
| Config, logging, validation, `LLMClient` | ✅ Done |
| Knowledge base (67 articles) | ✅ Done |
| RAG pipeline (chunker, Pinecone/NumPy, retriever) | ✅ Done |
| Finance Q&A agent | ✅ Done |
| Section-level citations, Tax Education specialist | ⬜ Next |
| User profiles and onboarding | ⬜ |
| Market data tool and Markets tab | ⬜ |
| Router and Assistant tab | ⬜ |
| Portfolio specialist and approval step | ⬜ |
| Goals specialist | ⬜ Stretch |

---

## Disclaimer

FinSight explains financial concepts and shows illustrative calculations. It
does not know your full situation and cannot recommend specific investments.
For decisions about your money, consider speaking with a licensed financial
professional.
