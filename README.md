<div align="center">

# WealthWise AI

### Explainable Risk Forecasting & Personalized Financial Resilience

**Understand the data. Inspect the model. Plan for the unexpected.**

React · FastAPI · scikit-learn · SHAP · SciPy · SQLite

[Features](#features) · [Quick start](#quick-start) · [Architecture](#architecture) · [ML methodology](#ml-methodology) · [Demo](#suggested-demo) · [Limitations](#scope-and-limitations)

</div>

![WealthWise AI dashboard](docs/screenshots/desktop.png)

WealthWise AI is a final-year Computer Science & Engineering (AI & ML) project that connects financial profiling, portfolio allocation, explainable machine learning, transaction analysis and financial stress testing in one local web application.

Its central workflow is:

**Historical data → evaluated risk forecast → model explanation → personal financial impact → recovery comparison.**

> Educational research prototype. Forecasts and scenarios are estimates, not guaranteed outcomes or investment recommendations. The app distinguishes real historical NAV research, user-imported statements and illustrative portfolio assumptions.

## Features

| Module | Capabilities |
|---|---|
| Financial profile | Income, living expenses, EMIs, savings, goals, horizon and risk tolerance; persistent local storage |
| Portfolio planning | Emergency reserve, affordable SIP calculation and constrained mean-variance allocation |
| Goal simulator | Seeded Monte Carlo SIP/lump-sum scenarios, inflation adjustment and conditional goal probabilities |
| Financial Resilience Lab | Income interruption, medical bills, equity drops, liquidity constraints, unpaid bills and recovery alternatives |
| ML Risk Radar | Historical mutual-fund NAV analysis; baseline, Random Forest and Gradient Boosting comparison; temporal evaluation |
| Explainability | Exact local/global TreeSHAP, model input values and heuristic distribution warnings |
| Spending intelligence | CSV classification, editable category overrides, unusual-payment review and possible recurring-payment patterns |
| Reports | JSON/CSV exports, printable research evidence and model-method notes |

### ML Risk Radar

Predicts **annualized volatility over the next 30 available NAV observations**, rather than exact prices or future returns. Shows validation/test metrics, uncertainty intervals and provenance. The historical baseline is retained when it wins development validation.

![Model evaluation](docs/screenshots/radar-models.png)

![SHAP explanations](docs/screenshots/radar-shap.png)

### Financial Resilience Lab

Simulates adverse life events with explicit monthly accounting. Compares the smallest affordable extra SIP, an extended deadline, and funds available at the original deadline. Earlier uncovered bills remain visible; later recovery does not erase them.

![Resilience Lab](docs/screenshots/resilience-preview.png)

### Spending intelligence

Classifies transaction descriptions using character TF-IDF and logistic regression. Isolation Forest and separate heuristics flag payments for review. Users confirm categories and coverage before applying complete-month income/expense/EMI averages to their profile.

![Spending intelligence with synthetic demo data](docs/screenshots/spending-overview.png)

Screenshots use demonstration profiles and/or synthetic transaction data; they are not evidence of an actual investor's returns.

## Quick start

### Requirements

- **Python 3.14**: the version used for local validation and the pinned dependency set.
- **Node.js 22+ and npm** to build the frontend.
- Internet for initial dependency installation and downloading NAV histories.

No paid API key is required. The repository intentionally excludes personal databases, dependency bundles, downloaded market data and serialized trained models.

### Windows / VS Code PowerShell

Open a terminal in the downloaded repository folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Push-Location frontend
npm.cmd ci
npm.cmd run build
Pop-Location
.\.venv\Scripts\python.exe run.py
```

Open **http://127.0.0.1:8000**. Keep the terminal open; stop with **Ctrl+C**.

Alternatively, double-click **SETUP.bat**, followed by **START.bat**. Setup installs Python dependencies and builds the UI when needed.

### macOS / Linux

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd frontend
npm ci
npm run build
cd ..
python run.py
```

The application has been validated locally on Windows. The cross-platform commands and CI workflow are provided for reproducibility; they are not a claim of completed Linux/macOS manual testing.

### Enable real-data research

In a second terminal, from the repository root:

```powershell
.\.venv\Scripts\python.exe train_models.py
```

Or use **Refresh & retrain** inside ML Risk Radar. This downloads the supported NAV histories and generates local models, reports and datasets in `data/radar/`. A network/provider failure is reported rather than replaced with fabricated data. The research pages need a successful training run; other planning and spending-demo modules can be used without NAV artifacts.

After a successful download, models can be rebuilt offline:

```powershell
.\.venv\Scripts\python.exe train_models.py --offline
```

Once dependencies, the frontend build and data artifacts are available locally, the corresponding views work without internet. Fresh market-data downloads require internet.

## Suggested demo

1. Edit **Financial profile** and save to recalculate allocation and affordability.
2. Open **Resilience Lab**, choose **Perfect storm**, and inspect cash depletion, the ledger and recovery alternatives.
3. After training, open **ML Risk Radar**: inspect source dates, compare estimators, review SHAP, then calculate personal impact and transfer the scenario to Resilience Lab.
4. Open **Spending intelligence → Try synthetic demo**. Review the unclear credit, inspect alerts, confirm coverage and apply a reviewed proposal if desired.
5. Export a report and show the model-methodology documentation.

## Architecture

```mermaid
flowchart TD
    A[React dashboard] --> B[FastAPI routes]
    B --> C[Financial profile and portfolio engine]
    B --> D[Resilience and recovery engine]
    B --> E[Transaction intelligence]
    B --> F[ML research artifacts and local jobs]
    C --> G[(Local SQLite)]
    E --> G
    D --> G
    H[Third-party NAV API or user CSV] --> I[Validation and trailing features]
    I --> J[Purged temporal model evaluation]
    J --> K[SHAP and uncertainty reports]
    K --> F
    F --> D
```

## Repository structure

```text
WealthWise-AI-GitHub/
├── README.md                     # Project overview and setup
├── app.py                        # FastAPI app and profile/scenario routes
├── run.py                        # Local application entry point
├── engine.py                     # Risk, allocation, projections and explanations
├── resilience.py                 # Monthly shock accounting and recovery search
├── ml_pipeline.py                # NAV processing, training, evaluation and SHAP
├── radar_api.py                  # Research APIs, jobs and impact bridge
├── spending.py                   # Transaction parsing, ML and review heuristics
├── spending_api.py               # Statement storage, corrections and profile updates
├── train_models.py               # Download/train CLI
├── generate_research_report.py   # Printable research evidence generator
├── requirements.txt
├── START.bat / SETUP.bat / TRAIN_MODELS.bat
├── frontend/
│   ├── src/                      # React screens, CSS and bundled font licenses
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
├── tests/                        # Unit, artifact and HTTP regression checks
├── examples/                     # Synthetic transaction demo and CSV template
├── data/radar/                   # Generated locally; ignored by Git
├── docs/
│   ├── ML_METHOD.md              # Research method and viva explanations
│   ├── VALIDATION.md             # Historical local validation record
│   ├── DATA_POLICY.md            # Provenance, privacy and generated-data rules
│   ├── research-evidence.html    # Dated printable demonstration evidence
│   └── screenshots/
└── .github/workflows/checks.yml  # Build and local-test workflow
```

Backend modules remain together so their imports and documented launch commands stay straightforward. Runtime files are created locally and excluded from version control.

## ML methodology

### Real-data volatility forecasting

- Sources: selected mutual-fund NAV histories from **MFapi.in**, a third-party service. AMFI is an official reference, not the direct endpoint used by this implementation.
- Inputs: trailing volatility, returns, drawdown, downside deviation, volatility ratio and moving-average deviation.
- Target: annualized standard deviation of log NAV returns over the next 30 observations.
- Estimators: historical-volatility baseline, Random Forest and Gradient Boosting.
- Selection: three expanding development folds with a 30-row purge gap; choose by validation MAE.
- Evaluation: frozen development-trained estimators, separate calibration and untouched test; report MAE, RMSE, R², empirical interval coverage and spaced test MAE.
- Explanations: exact local TreeSHAP and mean absolute attribution across a held-out sample. These are model associations, not causal economic explanations.

The dated demonstration report contains a Parag Parikh snapshot with selected Gradient Boosting test MAE of **2.34 annualized-volatility percentage points**. This is a historical run, not a fresh-install result, universal accuracy claim or trading return. Re-running training can change the period and results. See [detailed methodology](docs/ML_METHOD.md) and [historical validation](docs/VALIDATION.md).

### Transaction classification and review

The text classifier is trained on **manually authored synthetic phrases**: 336 training rows and 28 held-out phrases. Its holdout score must not be described as real-bank accuracy. Corrections are normalized-description overrides, not automatic retraining. Unsupervised alerts have no fraud labels or validated fraud accuracy. Averages are descriptive; a cash-flow forecasting model is not implemented.

### Profile and portfolio modules

Suitability/ranking training remains synthetic. Asset-return assumptions and sample instruments are illustrative. Optimization, Monte Carlo simulation and counterfactual search are mathematical planning tools, not proof of investment suitability.

## Tests

```powershell
.\.venv\Scripts\python.exe test_local.py
```

On a fresh checkout, six tests requiring generated NAV artifacts are **skipped explicitly**. Train data first to enable them. The full local suite contains 53 checks; the original working-folder run passed all 53 with its saved artifacts. Seven additional HTTP checks require a running app:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_api.py -v
```

HTTP checks temporarily save a test profile and restore the original. Use a separate local database when testing with personal records. Browser workflow verification is documented in `docs/VALIDATION.md`; its screenshots are included, but environment-specific browser scripts are not part of this distribution.

## Development

Backend with reload, after installing dependencies:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Frontend in a second terminal:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Vite proxies `/api` to the backend on port 8000. For the combined app, run `npm run build` and restart `python run.py` if the backend started before the first build existed. Interactive API documentation is at **http://127.0.0.1:8000/docs**.

## Scope and limitations

- Local, single-user academic prototype; no authentication or public multi-user deployment hardening.
- SQLite statements and profile data are **not encrypted**. Do not commit personal CSVs, databases or exports.
- Small selected scheme universe, third-party data reliance and potential selection/survivorship bias.
- Overlapping labels and temporal dependence prevent an unconditional nominal-interval coverage guarantee.
- Volatility-to-shock mapping is explicitly hypothetical; it does not predict a crash or infer actual holdings.
- No individual-stock return-forecast module, automated trading, bank linking, PDF statement ingestion, real-estate module or LLM/embedding-based RAG is currently implemented.
- The existing chat uses local retrieval and deterministic explanations.

## Data, third-party assets and licensing

Downloaded NAV snapshots, trained serialized estimators, user statements and runtime databases are intentionally excluded from this upload folder. Generate them locally and review provider terms before redistributing data. Never load serialized models from untrusted sources.

Bundled DM Sans and Manrope font licenses remain in `frontend/src/fonts/`. Third-party libraries retain their respective licenses. No license for this project's own source code has been selected; choose and add a suitable license before representing it as licensed open source.

## Future work

Permissioned bank-labelled evaluation, holdings-aware liquidity constraints, broader market coverage, rolling retraining studies, individual-stock OHLCV forecasting, authenticated storage and independently evaluated document-grounded explanations.

---

**Academic contribution:** an inspectable connection from historical data and evaluated models to personal financial scenarios, human-reviewed inputs and affordable recovery comparisons.
