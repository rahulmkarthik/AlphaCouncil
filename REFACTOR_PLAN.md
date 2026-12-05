# AlphaCouncil v2 Architectural Audit & Refactor Plan

## 1. Current Architecture Map

AlphaCouncil is a multi-agent investment committee built on LangGraph, Gemini (`langchain-google-genai`), Tavily search, an embedded `VolSense` PyTorch volatility-forecasting package (`modules/VolSense`), and a 6-page Streamlit UI (`app/`).

```text
Streamlit UI (app/Home.py + 5 pages, ~1,393 LOC)
   │  (direct imports of agents, tools, singletons, st.secrets -> os.environ)
   ▼
LangGraph Linear DAG (alphacouncil/graph.py)
   ├── Technician (alphacouncil/agents/technician.py)
   │      └── get_vol_metrics -> VolSenseService -> modules/VolSense (PyTorch) + DailyCacheManager
   ├── Fundamentalist (alphacouncil/agents/fundamentalist.py)
   │      └── TavilySearchResults + N-loop LLM enrichment + SentimentCache
   └── Risk Manager (alphacouncil/agents/risk_manager.py)
          └── PortfolioService + compute_position_headroom + check_trade_risk + LiveMarketFeed (yfinance)
```

### Layer Inventory
- **Orchestration & Agents (`alphacouncil/graph.py`, `alphacouncil/agents/*.py`, `alphacouncil/schema.py`, `alphacouncil/state.py`):** Linear `START -> technician -> fundamentalist -> risk_manager -> END` graph. Pydantic v2 schemas (`TechnicalSignal`, `SectorIntel`, `NewsStory`, `RiskAssessment`) define structured outputs. `alphacouncil/state.py` is an orphaned, incompatible `AgentState` definition unused by `graph.py`.
- **Data, Persistence & Execution (`alphacouncil/data/*.py`, `alphacouncil/persistence.py`, `alphacouncil/execution/*.py`, `alphacouncil/tools/*.py`, `alphacouncil/universe.py`):**
  - `DailyCacheManager` writes `logs/vol_cache_YYYY-MM-DD.json`.
  - `LiveMarketFeed` downloads 500+ tickers via `yfinance` and caches to `data/market_cache.csv`.
  - `PortfolioService` reads/writes `data/paper_portfolio.json` and enforces `RiskLimits` via `compute_position_headroom`.
  - `VolSenseService` loads `modules/VolSense/models/volnetx` checkpoints and monkey-patches `builtins.display`.
- **UI (`app/Home.py`, `app/pages/1..5_*.py`):** Five operational pages (Technician, Fundamentalist, Risk Vault, Ticker Scope) plus a static mockup (`4_⚔️_War_Room.py`). Pages directly instantiate services, duplicate secret-loading boilerplate, and even call `importlib.reload` on agent modules (`2_📰_Fundamentalist.py`).

### Highest-Leverage Tech Debt
1. **Import-Time Side Effects & Hardcoded LLM Coupling:**
   - All three agent modules (`technician.py`, `fundamentalist.py`, `risk_manager.py`) instantiate `ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp")` at import time—failing without `GOOGLE_API_KEY`, locking to an experimental/deprecated model string, and preventing dependency injection.
   - `persistence.py` instantiates `_daily_cache = DailyCacheManager()` and creates `logs/` on import; `limits.py` and `execution_tools.py` instantiate `LiveMarketFeed.get_instance()` on import.
2. **Missing API & Cost Controls:**
   - `fundamentalist.py` invokes the LLM up to **10 sequential times** in `create_expanded_news_stories` (1 call per Tavily result) with no batching, token/cost budget, circuit breaker, or structured retry/backoff.
   - `SentimentCache` is an in-memory singleton (lost on restart; docstring says 30m while code sets 90m) and is bypassed by `fundamentalist_agent` itself (only checked in `3_🏦_Risk_Vault.py`).
   - No LangSmith/tracing hooks, structured logging, or request budgets (`print()` statements throughout).
3. **State Management & Concurrency Fragility:**
   - Divergent `AgentState` (`graph.py` vs. dead `state.py`) with untyped `Any` fields in `graph.py`.
   - `PortfolioService` uses un-locked JSON file read-modify-write (`data/paper_portfolio.json`), re-instantiated per tool call as a workaround for stale state.
   - `risk_manager.py` duplicates sizing/limit logic already in `execution_tools.py` and `portfolio.py`, and parses manual orders via regex on `messages[-1].content`.
   - `technician.py` binds `get_vol_metrics` to the LLM *and* separately invokes `get_vol_metrics` again after the LLM returns, swallowing errors with bare `except:`.
4. **Dependency Drift & Packaging Hygiene:**
   - Flat `pip freeze` dump in `requirements.txt` (122 pinned packages, including unused `openai`, `SQLAlchemy`, `peewee`, `GitPython`) alongside a minimal `setup.py` with no declared dependencies and no lockfile.
   - Embedded `modules/VolSense/pyproject.toml` declares `torchvision`/`torchaudio`/`statsmodels` not listed in root `requirements.txt`.
   - Tracked build/stray artifacts in git: `modules/VolSense/volsense_core/models/__pycache__/*.pyc` and empty file `alphacouncil/data/__`.
5. **Hardcoded CWD-Relative Paths:**
   - `persistence.py` (`os.getcwd()/logs`), `live_feed.py` (`"data/market_cache.csv"`), and `portfolio.py` (`os.getcwd()/data/paper_portfolio.json`) all depend on current working directory rather than a centralized `Settings` / project-root path resolver.
6. **Severe Test Gaps:**
   - `tests/test_execution.py`, `tests/test_graph.py`, and `tests/test_tools.py` are top-level imperative scripts (no `test_*` functions, no assertions) that immediately hit live network APIs (`yfinance`, Gemini, Tavily), mutate `data/paper_portfolio.json`, or load PyTorch checkpoints on import.

---

## 2. Architecture Trade-Off: Streamlit + Pydantic Service Layer vs. FastAPI + React

| Dimension | Option A: Keep Streamlit + Clean Pydantic Service Layer | Option B: Migrate to FastAPI + React |
| :--- | :--- | :--- |
| **Solo-Dev + Agent Velocity** | **High.** Single Python codebase, zero API-schema/TS-client duplication; agents can refactor backend + UI in one cohesive pass. | **Low initially.** Doubles surface area (OpenAPI, CORS, TS types, Vite build, state management, auth/SSE plumbing). |
| **Testability** | **High** once business logic moves out of `app/` into Pydantic services (`pytest` for services + Streamlit `AppTest` for UI smoke tests). | **High**, but requires two test stacks (`pytest` + Vitest/Playwright). |
| **Quant / Charting Ergonomics** | **Native** Plotly/Pandas/DataFrame rendering; ideal for rapid quant research and portfolio inspection. | Requires manual charting wrappers (Plotly.js/Recharts) and table libraries. |
| **Real-Time / Multi-User Scale** | Limited (rerun model, single-user local/internal tool). Acceptable for an investment committee workbench. | Superior for multi-tenant SaaS, WebSockets, and custom interactive layouts (e.g., streaming War Room). |
| **Migration Risk** | **Low.** Incremental, PR-by-PR extraction with zero UI downtime. | **High.** Big-bang rewrite risk before core agent/execution debt is even fixed. |

### Recommendation
**Keep Streamlit + extract a clean Pydantic service layer (Option A) for v2.**
For a solo-dev + agentic workflow, the bottleneck is not Streamlit's rendering engine—it is the lack of separation between UI, configuration, LLM providers, and domain services. Extracting typed Pydantic services (`Settings`, `LLMFactory`, `PortfolioRepository`, `CouncilService`) gives 90% of the architectural benefits immediately *and* makes a future FastAPI + React frontend a thin adapter if multi-user/streaming needs ever justify it.

---

## 3. Modernization Roadmap (6 Independent PR Milestones)

### Milestone 1: `uv` Packaging, Hygiene & Offline Test Harness *(Current PR)*
Establish a reproducible Python 3.11 environment, remove tracked junk/pyc files, and introduce an offline-by-default `pytest` + `ruff` harness without touching core agent or UI behavior.
- **Exact files touched:**
  - `REFACTOR_PLAN.md` *(new)*
  - `pyproject.toml` *(new)*
  - `.python-version` *(new)*
  - `uv.lock` *(new)*
  - `setup.py` *(removed — replaced by `pyproject.toml`)*
  - `requirements.txt` *(removed — replaced by `pyproject.toml` + `uv.lock`)*
  - `alphacouncil/data/__` *(removed — stray empty tracked file)*
  - `modules/VolSense/volsense_core/models/__pycache__/__init__.cpython-311.pyc` *(removed)*
  - `modules/VolSense/volsense_core/models/__pycache__/volnetx.cpython-311.pyc` *(removed)*
  - `tests/conftest.py` *(new — autouse network/LLM blocker + deterministic fixtures)*
  - `tests/test_smoke.py` *(new — offline schema, risk-rules, portfolio, and config smoke tests)*
  - `tests/test_execution.py`, `tests/test_graph.py`, `tests/test_tools.py` *(lint hygiene only: trailing newline / import sort)*
  - `docs/handoffs/refactor-m1-uv-harness.html` *(new)*

### Milestone 2: Centralized Configuration, Path Resolution & Lazy Service Container
Eliminate import-time side effects, hardcoded CWD paths, and global singletons via `pydantic-settings` and explicit dependency injection.
- **Exact files touched:**
  - `alphacouncil/config.py` *(new — `AppSettings` with `BaseSettings`, model names, paths, cost/rate limits)*
  - `alphacouncil/llm.py` *(new — lazy `get_llm()` factory supporting Gemini/OpenAI/mock injection)*
  - `alphacouncil/persistence.py` *(remove import-time `DailyCacheManager()`, accept `Path`)*
  - `alphacouncil/data/live_feed.py` *(inject cache path, remove import-time network risk)*
  - `alphacouncil/data/sentiment_cache.py` *(align TTL config, optional disk/JSON persistence)*
  - `alphacouncil/execution/portfolio.py` *(atomic file writes via temp-file + `os.replace`, injectable path)*
  - `alphacouncil/execution/limits.py` *(remove module-level `_market_feed` singleton)*
  - `alphacouncil/tools/execution_tools.py` *(remove module-level `market_feed` singleton)*
  - `tests/test_config_and_storage.py` *(new)*

### Milestone 3: Unified Graph State, Agent Decoupling & Cost Controls
Remove dead `state.py`, make agent nodes pure functions accepting injected LLMs/services, batch Fundamentalist news enrichment (1 LLM call instead of 10), and add token/call budgets + structured logging.
- **Exact files touched:**
  - `alphacouncil/state.py` *(removed or consolidated as single source of truth imported by `graph.py`)*
  - `alphacouncil/graph.py` *(typed `AgentState`, graph builder `build_graph(settings, ...)`)*
  - `alphacouncil/schema.py` *(add `TradeRequest`, `CouncilRunResult`, stricter validators)*
  - `alphacouncil/agents/technician.py` *(lazy LLM, eliminate duplicate `get_vol_metrics` call & bare `except`)*
  - `alphacouncil/agents/fundamentalist.py` *(lazy LLM, single batched structured-output enrichment call, wire `SentimentCache`)*
  - `alphacouncil/agents/risk_manager.py` *(lazy LLM, replace regex parsing with `TradeRequest`, deduplicate limit checks)*
  - `alphacouncil/tools/vol_tools.py` *(remove `builtins.display` monkey-patch, use `AppSettings` paths)*
  - `alphacouncil/tools/search_tools.py` *(standardize Tavily wrapper with timeout & error schema; migrate deprecated `langchain_community` `TavilySearchResults` to `langchain-tavily`)*
  - `tests/test_agents.py`, `tests/test_graph.py`, `tests/test_tools.py` *(rewritten as proper mocked `pytest` suites)*

### Milestone 4: Pydantic Application Service Layer & Execution Hardening
Introduce a clean facade (`CouncilService`) between the domain/graph and any UI, unify risk-limit enforcement across `PortfolioService` and `risk_manager`, and replace the legacy imperative `tests/test_execution.py`.
- **Exact files touched:**
  - `alphacouncil/services/__init__.py` *(new)*
  - `alphacouncil/services/council_service.py` *(new — high-level Pydantic request/response facade for ticker analysis, sector scan, and trade execution)*
  - `alphacouncil/execution/portfolio.py` *(typed `TradeExecutionResult` instead of emoji strings)*
  - `alphacouncil/execution/limits.py` *(typed `PositionHeadroom` Pydantic model instead of raw `dict`)*
  - `alphacouncil/execution/risk_rules.py` *(migrate `RiskLimits` to Pydantic `BaseModel` with validation)*
  - `tests/test_execution.py` *(rewritten with deterministic unit tests covering buy/sell, headroom, drawdown, NaN guards)*
  - `tests/test_council_service.py` *(new)*

### Milestone 5: Thin Streamlit UI Refactor, War Room Activation & `AppTest` Coverage
Strip business logic, duplicate `st.secrets` boilerplate, and `importlib.reload` hacks from `app/`; route all pages through `CouncilService`; wire `4_⚔️_War_Room.py` to real graph traces; add Streamlit `AppTest` UI smoke tests.
- **Exact files touched:**
  - `app/ui_bootstrap.py` *(new — shared secrets bridge, theme CSS, cached service container)*
  - `app/Home.py`
  - `app/pages/1_📐_Technician.py`
  - `app/pages/2_📰_Fundamentalist.py`
  - `app/pages/3_🏦_Risk_Vault.py`
  - `app/pages/4_⚔️_War_Room.py`
  - `app/pages/5_🔬_Ticker_Scope.py`
  - `tests/test_ui_smoke.py` *(new — Streamlit `AppTest` headless smoke tests)*

### Milestone 6: VolSense Module Upgrade (MVP Runtime Integration)
Replace the stale vendored `modules/VolSense` copy with the updated refactored sister VolSense release—trimming to the minimal MVP inference surface required by AlphaCouncil (`Forecast`, `SignalEngine`, `sector_mapping`, and production model checkpoints; dropping unused training/notebook/dashboard code or consuming VolSense as a pinned `uv` git/path dependency) and aligning `VolSenseService` with any updated API signatures.
- **Exact files touched:**
  - `modules/VolSense/**` *(replaced with updated MVP VolSense inference package + checkpoints, or removed if switched to a pinned git source in `pyproject.toml`)*
  - `pyproject.toml` *(update `[tool.uv.sources]` for `volsense` and prune unnecessary transitive ML deps such as `torchvision`/`torchaudio` if no longer required)*
  - `uv.lock` *(regenerated via `uv lock`)*
  - `alphacouncil/tools/vol_tools.py` *(adapt `VolSenseService` to updated `Forecast` / `SignalEngine` / `sector_mapping` APIs)*
  - `alphacouncil/data/live_feed.py`, `alphacouncil/execution/limits.py`, `alphacouncil/agents/fundamentalist.py` *(verify/update `get_sector_map` imports and contracts)*
  - `tests/test_volsense_contract.py` *(new — offline contract tests verifying VolSense inference interface, sector map schema, and `VolSenseService` payload serialization)*
