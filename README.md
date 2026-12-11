# 🛡️ PhishGuard Pro

> **Multi-modal phishing detection system** combining a Manifest V3 Chrome extension, a FastAPI ML inference & threat-intelligence backend, domain infrastructure analysis, an AI SOC Analyst agent, and a user-feedback retraining loop.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2-orange.svg)](https://xgboost.readthedocs.io)
[![Manifest V3](https://img.shields.io/badge/Chrome-Manifest%20V3-yellow.svg)](https://developer.chrome.com/docs/extensions/mv3/)

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Repository Structure](#repository-structure)
3. [Prerequisites](#prerequisites)
4. [Quick Start (Docker)](#quick-start-docker)
5. [Manual Setup](#manual-setup)
6. [Loading the Chrome Extension](#loading-the-chrome-extension)
7. [ML Training & Dataset Pipeline](#ml-training--dataset-pipeline)
8. [API Reference](#api-reference)
9. [Detection Pipeline Deep Dive](#detection-pipeline-deep-dive)
10. [Verification & Smoke Checks](#verification--smoke-checks)
11. [Security Considerations](#security-considerations)
12. [Contributing](#contributing)

---

## Architecture Overview

PhishGuard Pro pairs a **Chrome Extension (Manifest V3)** with a **FastAPI backend** that orchestrates URL ML models, page/DOM ML models, threat-intelligence blocklists, async domain infrastructure checks, and an LLM-backed SOC Analyst report generator. If the backend is unreachable, the extension degrades gracefully to client-side URL and DOM heuristics.

```text
Browser Tab Navigation
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  Chrome Extension (Manifest V3 — extension/manifest.json)                 │
│                                                                           │
│  1. content/page-analyzer.js + content/content.js                         │
│     • Extracts 26 DOM features + page_text (title + visible body text)    │
│     • Triggers instant Shadow DOM overlay if critical local exfil found   │
│                                                                           │
│  2. background/service-worker.js (debounced 600ms, 5-min session cache)   │
│     • Sends { url, dom_features } ──► POST /predict/scan                  │
│     • Offline fallback: background/url-analyzer.js (0.40) + DOM (0.60)    │
└───────────────────────────────────────┬───────────────────────────────────┘
                                        │
                                        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  FastAPI Backend (backend/app/main.py)                                    │
│                                                                           │
│  • Tier 1 (URL ML)         ──► 28 URL features + char/word n-gram model   │
│                                → XGBoost (+ optional DistilBERT blend)    │
│  • Tier 2 (Page/DOM ML)    ──► 26 DOM features + TF-IDF page_text model   │
│                                → page XGBoost (+ optional page DistilBERT)│
│  • Post-Filter             ──► Tranco top-10K allowlist (skips user-      │
│                                content hosts & abused subdomains/hosts)   │
│  • Tier 3 (Threat Intel)   ──► /predict/intel: OpenPhish + URLHaus        │
│  • Tier 3.5 (Domain Intel) ──► Async WHOIS, DNS (aiodns), Team Cymru ASN  │
│  • Tier 4 (AI SOC Agent)   ──► Groq Llama 3.3 70B (or mock fallback)      │
│                                fuses all signals (excludes page_text)     │
└───────────────────────────────────────┬───────────────────────────────────┘
                                        │
                                        ▼
        Extension Badge + Popup Dashboard + Shadow DOM Warning Overlay
        + User Feedback Loop (POST /feedback/report → user_reports.csv)
```

### Detection Layers & Endpoints

| Layer | Component | Input | Implementation | Purpose |
|-------|-----------|-------|----------------|---------|
| **Client Local** | `page-analyzer.js`, `url-analyzer.js`, `service-worker.js` | URL + live DOM | JS heuristics (20+ URL checks, floating/hidden forms, Discord/Telegram/Formspree webhooks) | Instant local critical-threat warning & offline fallback |
| **Tier 1** | `predictor.py` (`/predict/url`) | URL string | 28 normalised URL features + stacked char/word n-gram LR (`url_text_model.joblib`) → XGBoost (`xgboost.json`) + optional DistilBERT blend (`phishbert/` + `blend.json`) | Fast URL-level classification with FPR-calibrated thresholds |
| **Tier 2** | `predictor.py` (`/predict/full`) | URL + 26 DOM features + `page_text` | `page_text_model.joblib` (TF-IDF + LR) + `page_xgb.json` + optional `pagebert/` mixed via `page_blend.json` | Combines URL and rendered page signals (falls back to Tier 1 if Tier 2 weights are absent) |
| **Allowlist** | `predictor.py` (`top_site`) | URL host | Tranco top-10K domains (`tranco_top1m.csv.zip`) + `platforms.json` | Overrides model false positives on trusted sites while excluding user-content/abused hosts |
| **Tier 3** | `threat_intel.py` (`/predict/intel`) | URL string | OpenPhish in-memory feed + URLHaus async API | Known-bad blocklist lookup |
| **Tier 3.5** | `domain_intel.py` (`/predict/domain-intel`) | URL domain/IP | Async `aiodns`, `asyncwhois`, Team Cymru ASN DNS | Detects NRDs, suspicious registrars/ASNs, missing MX/NS/SPF/DMARC, fast-flux |
| **Tier 4** | `soc_agent.py` (`/predict/soc-report`, `/predict/scan`) | Fused JSON signals | Groq `llama-3.3-70b-versatile` (or deterministic mock mode) | Produces `risk_score` (0–100), technical `reasons`, and `user_warning` |

---

## Repository Structure

```text
phishguard-pro/
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI routes, middleware, rate limiting, schemas
│   │   ├── core/
│   │   │   └── config.py                # Pydantic Settings (.env configuration)
│   │   └── services/
│   │       ├── predictor.py             # Tier 1 + Tier 2 inference & Tranco allowlist
│   │       ├── threat_intel.py          # Async OpenPhish feed + URLHaus API client
│   │       ├── domain_intel.py          # Async WHOIS, DNS, and Team Cymru ASN engine
│   │       └── soc_agent.py             # Groq LLM SOC Analyst (with mock fallback)
│   ├── verify_domain_intel.py           # Live DomainIntelService check
│   ├── verify_predictor.py              # Tranco allowlist & abused-platform unit checks
│   └── verify_soc_agent.py              # SOCAgentService smoke test
│
├── extension/                           # Chrome Extension (Manifest V3)
│   ├── manifest.json                    # MV3 config (loads background/ & content/)
│   ├── background/
│   │   ├── service-worker.js            # Active SW: tab debounce, /predict/scan, offline fallback
│   │   ├── url-analyzer.js              # Client-side heuristic URL analyzer (20 checks)
│   │   ├── cache.js                     # chrome.storage.session TTL cache (5m, max 200 entries)
│   │   └── feature-engine.js            # Standalone 62-feature URL engine (F01–F62, unused by manifest)
│   ├── content/
│   │   ├── warning-overlay.js           # Closed Shadow DOM blocking overlay & suspicious banner
│   │   ├── page-analyzer.js             # Local DOM exfiltration & credential harvesting heuristics
│   │   └── content.js                   # Extracts 26 DOM features + page_text; handles messages
│   ├── popup/
│   │   ├── popup.html                   # Extension popup UI
│   │   ├── popup.js                     # Gauge animation, signals list, Re-scan / Details / Report
│   │   └── popup.css                    # Dark dashboard theme
│   ├── details/
│   │   ├── details.html                 # Full JSON payload inspector page
│   │   └── details.js                   # Reads lastDetailedResult from chrome.storage.local
│   ├── icons/                           # icon-16.png, icon-48.png, icon-128.png
│   ├── background.js                    # Legacy standalone SW (unused by manifest.json)
│   ├── content.js                       # Legacy standalone content script (unused by manifest.json)
│   ├── package.json                     # jsdom dev dependency for test_analyzer.js
│   └── test_analyzer.js                 # Node/JSDOM tests for content/page-analyzer.js
│
├── ml_pipeline/
│   ├── features.py                      # Canonical 28 URL features, 26 DOM features, normalisation, site_group
│   ├── dataset_pipeline.py              # 7-stage PhishTank + OpenPhish + Tranco dataset pipeline
│   ├── generate_synthetic.py            # Offline synthetic phishing/benign dataset generator
│   ├── fetch_commoncrawl_benign.py      # Common Crawl legitimate deep-link sampler
│   ├── fetch_phreshphish.py             # PhreshPhish metadata/benchmark downloader (Hugging Face)
│   ├── fetch_phreshphish_html.py        # Streams PhreshPhish HTML → 26 DOM features + page_text
│   ├── combine_datasets.py              # Merges CSV sources + user_reports.csv → megaset.csv
│   ├── extract_bulk_features.py         # Multiprocessing URL feature extraction → megaset_features.csv
│   ├── train.py                         # Optuna-tuned XGBoost + stacked n-gram LR + OOF FPR thresholds
│   ├── finetune_bert.py                 # Fine-tunes distilbert-base-uncased on normalised URLs
│   ├── blend.py                         # Logistic regression blend of XGBoost + PhishBERT
│   ├── train_page.py                    # Tier 2 page model (DOM + TF-IDF + optional page DistilBERT)
│   ├── test_features.py                 # Unit tests for features, grouping, thresholds, DOM parity
│   ├── requirements-train.txt           # Additional training/plotting/WHOIS dependencies
│   ├── data/                            # Datasets & checkpoints (gitignored)
│   └── models/                          # Model artifacts (weights gitignored; charts & lightgbm.txt tracked)
│
├── Dockerfile                           # Multi-stage CPU PyTorch + FastAPI runtime image
├── docker-compose.yml                   # Local container stack
├── requirements.txt                     # Backend runtime dependencies
├── run_massive_training.ps1             # End-to-end Windows training pipeline runner
├── run_training_gpu.ps1                 # GPU setup + BERT fine-tuning helper script
├── test_bert.py                         # Manual smoke check for PhishingPredictor
├── check_logits.py                      # Manual logit inspection for phishbert/
├── .env.example                         # Example environment variables
└── README.md
```

---

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.11+ | Required for backend and ML pipeline |
| Google Chrome | 116+ | Required by `minimum_chrome_version: "116"` in `extension/manifest.json` |
| Docker & Compose | 24+ | Optional, for containerized backend deployment |
| Node.js | Optional | Only needed to run `extension/test_analyzer.js`; the extension itself uses vanilla JS |
| CUDA GPU | Optional | Speeds up `train.py --device cuda`, `finetune_bert.py`, and `train_page.py --bert` |

---

## Quick Start (Docker)

Trained model weights (`*.json`, `*.joblib`, `phishbert/`, `pagebert/`) are gitignored, so you must train models first (or copy pre-trained artifacts into `ml_pipeline/models/`) before running the container.

```bash
# 1. Clone the repository
git clone https://github.com/sudu787/phishguard-pro.git
cd phishguard-pro

# 2. Ensure ml_pipeline/models/ contains your trained model artifacts (e.g. xgboost.json)
#    Note: docker-compose.yml sets URL_MODEL_PATH=/app/ml_pipeline/models/url_xgboost.json
#    while train.py saves xgboost.json — update URL_MODEL_PATH in docker-compose.yml if needed.

# 3. Build and start the API
docker compose up --build

# 4. Verify the backend is healthy
curl http://localhost:8000/health
```

> **Note on Docker offline mode:** `Dockerfile` sets `HF_HUB_OFFLINE=1`, so if `blend.json` + `phishbert/` or `page_blend.json` + `pagebert/` are present in `ml_pipeline/models/`, their tokenizer and model files must be saved locally inside those directories (which `finetune_bert.py` and `train_page.py` do automatically).

---

## Manual Setup

### 1. Install Backend Dependencies

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# (Optional on Linux) Install CPU-only PyTorch first to avoid pulling CUDA wheels (~2.5 GB)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

# Install backend dependencies
pip install -r requirements.txt

# (Optional) Install Groq SDK for live LLM SOC reports (otherwise SOCAgentService runs in mock mode)
pip install groq
```

### 2. Configure Environment Variables

`backend/app/core/config.py` reads `.env` from the working directory where Uvicorn is launched (and defaults relative paths like `../ml_pipeline/models/xgboost.json` assuming you run from `backend/`). Copy `.env.example` into `backend/.env` and adjust paths/origins:

```dotenv
DEBUG=true
ALLOWED_HOSTS=["localhost","127.0.0.1","0.0.0.0"]
CORS_ORIGINS=["chrome-extension://YOUR_EXTENSION_ID_HERE","http://localhost:3000","http://127.0.0.1:3000"]

# Relative to backend/ when running from backend/
URL_MODEL_PATH=../ml_pipeline/models/xgboost.json
TRANCO_PATH=../ml_pipeline/data/raw/tranco_top1m.csv.zip
TRANCO_ALLOWLIST_TOP=10000

# Fallback thresholds (used only if <model>_thresholds.json is missing)
PHISHING_THRESHOLD=0.65
SUSPICIOUS_THRESHOLD=0.40

# Threat intelligence
OPENPHISH_FEED_URL=https://openphish.com/feed.txt
URLHAUS_API_URL=https://urlhaus-api.abuse.ch/v1/url/
INTEL_CACHE_TTL=3600

# AI SOC Analyst (optional — mock mode used when unset)
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Start the Backend Server

Because `backend/app/main.py` imports `app.*` while `predictor.py` imports `ml_pipeline.features`, run Uvicorn from `backend/` with the repository root on `PYTHONPATH`:

```bash
# Linux / macOS
cd backend
PYTHONPATH=.. uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

```powershell
# Windows PowerShell
cd backend
$env:PYTHONPATH = ".."
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

---

## Loading the Chrome Extension

1. Open Google Chrome (`116+`) and navigate to `chrome://extensions`.
2. Enable **Developer mode** (top-right toggle).
3. Click **Load unpacked** and select the `extension/` directory.
4. Copy the generated **Extension ID** shown under **PhishGuard V2**.
5. Add `"chrome-extension://<YOUR_EXTENSION_ID>"` to `CORS_ORIGINS` in your `.env` (or `docker-compose.yml`) and restart the backend.

### Extension Behavior

- **Automatic Scanning:** On page load (`status === 'complete'`), `background/service-worker.js` debounces for `600ms`, checks its 5-minute session cache (`CacheManager`), requests 26 DOM features + `page_text` from `content/content.js`, and posts to `http://127.0.0.1:8000/predict/scan`.
- **Offline Fallback:** If the backend is unreachable or errors, `service-worker.js` computes a local risk score via `URLAnalyzer` (`0.40`) and `computeDOMRiskScore` (`0.60`).
- **Warnings & Badges:**
  - Toolbar badge updates with `…` (scanning), `✓` (safe), `!` (suspicious, `>= 0.40`), or `✕` (phishing, `>= 0.65`).
  - `content/warning-overlay.js` injects a **closed Shadow DOM** full-page blocking modal on `phishing` verdicts (and immediately when `PageAnalyzer` detects critical local exfiltration like Discord/Telegram webhooks or Formspree/Getform/Formsubmit actions) or a 10-second auto-dismissing top banner on `suspicious` verdicts.
- **Popup Actions (`popup/popup.html`):**
  - **Re-scan:** Re-runs the analysis pipeline on the active tab.
  - **Details:** Saves `lastDetailedResult` to `chrome.storage.local` and opens `details/details.html` with the raw JSON payload.
  - **Report:** Sends `{ url, correct_label }` (`0` if flagged non-safe, `1` if flagged safe) to `POST http://localhost:8000/feedback/report`, appending to `ml_pipeline/data/user_reports.csv`.

---

## ML Training & Dataset Pipeline

Install the training dependencies first:

```bash
pip install -r ml_pipeline/requirements-train.txt
```

> Additional packages used by optional scripts: `pyarrow` & `huggingface_hub` (`fetch_phreshphish.py`, `fetch_phreshphish_html.py`), `beautifulsoup4` & `lxml` (`fetch_phreshphish_html.py`), `accelerate` (`run_training_gpu.ps1`), and `tqdm` (`extract_bulk_features.py`).

### Option A: Quick Start with Synthetic or Automated Feeds

```bash
# 1a. Offline synthetic dataset (fast dev/test)
python -m ml_pipeline.generate_synthetic --output ml_pipeline/data/synthetic.csv --count 10000

# 1b. OR live dataset collection (PhishTank + OpenPhish + Tranco top 1M)
python -m ml_pipeline.dataset_pipeline --output ml_pipeline/data

# 2. Train Tier 1 XGBoost + stacked n-gram text model
python -m ml_pipeline.train --data ml_pipeline/data/train.csv --test ml_pipeline/data/test.csv --output ml_pipeline/models --trials 10
```

### Option B: Full Multi-Source + Tier 2 Page Pipeline

1. **Optional dataset fetchers** (place Kaggle/PhiUSIIL CSVs `malicious_phish.csv`, `url_dataset.csv`, `PhiUSIIL_Phishing_URL_Dataset.csv` in `ml_pipeline/data/` if using `combine_datasets.py`):
   ```bash
   # Legitimate deep links from Common Crawl
   python ml_pipeline/fetch_commoncrawl_benign.py

   # PhreshPhish URL splits + benchmark (metadata only, ~100 MB)
   python ml_pipeline/fetch_phreshphish.py
   ```

2. **Combine, extract features, train URL models & blend** (or run `.\run_massive_training.ps1` on Windows):
   ```bash
   python ml_pipeline/combine_datasets.py
   python ml_pipeline/extract_bulk_features.py

   # Tier 1: XGBoost + stacked char/word n-gram LR
   python -m ml_pipeline.train --data ml_pipeline/data/megaset_features.csv --output ml_pipeline/models --device cuda

   # Optional: Fine-tune DistilBERT on normalised URLs & fit XGBoost+BERT blend
   python -m ml_pipeline.finetune_bert --data ml_pipeline/data/megaset_features.csv
   python -m ml_pipeline.blend
   ```

3. **Optional Tier 2 (URL + Page/DOM) training**:
   ```bash
   # Stream PhreshPhish HTML and extract 26 DOM features + page_text (no raw HTML saved)
   python ml_pipeline/fetch_phreshphish_html.py

   # Train Tier 2 page TF-IDF + page XGBoost (+ optional --bert for page DistilBERT)
   python -m ml_pipeline.train_page
   # Or with page-text DistilBERT:
   python -m ml_pipeline.train_page --bert
   ```

### Training Design Highlights

- **Zero Domain/Publisher Leakage (`features.py` & `train.py`):** URLs are normalised (scheme-free, `www.`-stripped, trailing-slash-stripped) so models cannot memorize dataset formatting. Train/test splits and 5-fold CV use `StratifiedGroupKFold` grouped by `site_group()` — splitting user-content platforms (`github.io`, `docs.google.com`, `gitbook.io`, etc.) per publisher rather than across entire platforms.
- **Label-Noise Pruning (`--prune-noise`):** Enabled by default in `train.py`; drops training rows whose labels are strongly contradicted (`>= 0.99` on benign or `<= 0.01` on phishing) by out-of-fold predictions while leaving the held-out test set untouched.
- **FPR-Calibrated Thresholds (`pick_thresholds`):** Computes `phishing` (`0.1%` target FPR by default) and `suspicious` (`1.0%` target FPR by default) thresholds on out-of-fold benign scores, written to `xgboost_thresholds.json` (and `blend.json` / `page_blend.json` when blended).
- **Conditional Blending:** `blend.py` writes `blend.json` and `train_page.py` writes `page_blend.json` **only if** the blend improves validation-fold PR-AUC over the simpler model.
- **Artifacts Generated:** `xgboost.json`, `xgboost_columns.json`, `xgboost_thresholds.json`, `url_text_model.joblib`, `xgboost_scores.joblib`, `platforms.json`, `training_report.json`, `feature_rankings.json`, plus confusion matrix, feature importance, SHAP summary, ROC, and PR curve PNGs in `ml_pipeline/models/`. *(Helper functions for Random Forest and LightGBM remain in `ml_pipeline/train.py`, while XGBoost is currently enabled in `run_pipeline()`; legacy `lightgbm.txt` and RF/LGBM charts remain tracked in `ml_pipeline/models/`.)*
- **Windows Full-Run Script:** You can run `combine_datasets.py` → `extract_bulk_features.py` → `train.py --device cuda` → `finetune_bert.py` → `blend.py` in sequence with:
  ```powershell
  .\run_massive_training.ps1 -Python .\venv_gpu\Scripts\python.exe
  ```

---

## API Reference

All endpoints accept and return JSON. Maximum request body size is **32 KB** (`MAX_REQUEST_BYTES = 32_768`). Every response includes an `X-Process-Time-Ms` header. Interactive `/docs` and `/redoc` are enabled only when `DEBUG=true`.

| Method | Endpoint | Rate Limit | Description |
|--------|----------|------------|-------------|
| `GET` | `/health` | `120/min` | Liveness/readiness check (`status`, `models_loaded`, `intel_ready`, `version`) |
| `POST` | `/predict/url` | `60/min` | Tier 1 URL-only scoring (`URLRequest` → `PredictionResponse`) |
| `POST` | `/predict/full` | `60/min` | Tier 1 + Tier 2 URL + DOM/page scoring (`FullRequest` → `PredictionResponse`) |
| `POST` | `/predict/intel` | `60/min` | Tier 3 OpenPhish + URLHaus blocklist check (`URLRequest` → `ThreatIntelResponse`) |
| `POST` | `/predict/domain-intel` | `60/min` | Tier 3.5 async WHOIS, DNS & ASN check (`URLRequest` → `DomainIntelResponse`) |
| `POST` | `/predict/soc-report` | `30/min` | Tier 4 AI SOC Analyst synthesis from module outputs (`SOCRequest` → `SOCReportResponse`) |
| `POST` | `/predict/scan` | `30/min` | Master endpoint used by the extension: runs Tier 1+2 + Domain Intel + SOC Agent (`FullRequest` → `SOCReportResponse`) |
| `POST` | `/feedback/report` | `20/min` | Appends `{ url, correct_label }` (`0` or `1`) to `ml_pipeline/data/user_reports.csv` |

### Key Request/Response Schemas

**`POST /predict/url`**
```json
// Request
{ "url": "http://paypa1-secure.login.xyz/verify" }

// Response (PredictionResponse)
{
  "score": 0.921,
  "verdict": "phishing",
  "top_features": [
    { "feature": "brand_typo", "description": "Domain imitates a brand name (look-alike spelling)", "value": 1 }
  ],
  "model_version": "url-xgb-v3",
  "latency_ms": 8.4
}
```

**`POST /predict/full` and `POST /predict/scan`**
```json
// Request (FullRequest)
{
  "url": "https://example-login.xyz/auth",
  "dom_features": {
    "num_forms": 1,
    "has_external_form_action": 1,
    "num_password_inputs": 1,
    "has_obfuscated_scripts": 0,
    "page_text": "Sign In | Enter your password to continue"
  }
}
```
- `/predict/full` returns `PredictionResponse` (`model_version: "page-xgb-v1"`).
- `/predict/scan` returns `SOCReportResponse`:
  ```json
  {
    "risk_score": 95,
    "reasons": [
      "URL ML model flagged this as phishing (typosquatting or malicious patterns).",
      "Domain is very new (2 days old)."
    ],
    "user_warning": "Warning: This site is attempting to impersonate a known brand to steal your credentials."
  }
  ```

**`POST /predict/intel`**
```json
// Response (ThreatIntelResponse)
{
  "in_blocklist": true,
  "sources": ["OpenPhish", "URLHaus"]
}
```

**`POST /predict/domain-intel`**
- Request: `URLRequest` (`{ "url": "https://example.com" }`)
- Response (`DomainIntelResponse`): returns `domain`, `risk_score` (`0.0–1.0`), `signals`, `whois`, `dns`, and `asn` metadata from `DomainIntelService`.

**`POST /predict/soc-report`**
- Request (`SOCRequest`): `{ "url", "url_analysis", "domain_intel", "html_analysis", "vision_analysis" }`
- Response (`SOCReportResponse`): `{ "risk_score": <0-100>, "reasons": [...], "user_warning": "..." }`

**`POST /feedback/report`**
```json
// Request (ReportRequest)
{ "url": "https://example.com", "correct_label": 0 }

// Response
{ "status": "success" }
```

---

## Detection Pipeline Deep Dive

### Tier 1 URL Features (28 features + stacked `text_score`, `ml_pipeline/features.py`)

| Category | Features |
|----------|----------|
| **Address & Obfuscation** | `having_ip`, `have_at_sign`, `redirection` (`//` in body), `is_punycode`, `has_port`, `tiny_url` |
| **Structure & Length** | `url_length`, `host_length`, `url_depth`, `sub_domains`, `num_dots`, `num_hyphens`, `host_digits`, `num_params`, `longest_token`, `prefix_suffix` |
| **Character & Entropy Stats** | `shannon_entropy`, `vowel_consonant_ratio`, `path_to_url_ratio`, `digit_ratio`, `special_char_ratio` |
| **Brand & Phishing Semantics** | `https_in_domain`, `keyword_match_score`, `tld_suspicious`, `brand_outside_domain`, `free_host`, `brand_typo`, `script_ext` |
| **Stacked Text Model (optional)** | `text_score` (char 3–5-grams + host-tagged word 1–2-grams logistic regression) |

### Tier 2 DOM & Page Features (26 numeric features + `page_text`, `content/content.js` & `features.py`)

| Category | Features |
|----------|----------|
| **Forms & Inputs** | `num_forms`, `has_external_form_action`, `has_empty_form_action`, `has_javascript_form_action`, `num_password_inputs`, `num_hidden_inputs`, `num_suspicious_inputs` |
| **Links** | `num_links`, `num_external_links`, `num_null_links`, `pct_external_links`, `num_deceptive_links` |
| **Scripts & Frames** | `num_scripts`, `num_external_scripts`, `has_obfuscated_scripts`, `num_iframes`, `num_invisible_iframes` |
| **Page Signals & Text** | `favicon_from_external_domain`, `has_meta_refresh`, `disables_right_click`, `has_empty_title`, `has_copyright`, `has_login_keywords`, `has_status_bar_customization`, `page_size_bytes`, `dom_depth`, `page_text` (first 2,000 chars of `title \| innerText`) |

### Tier 3.5 Domain Infrastructure Signals (`backend/app/services/domain_intel.py`)

| Signal Category | Detection Rule | Risk Weight |
|-----------------|----------------|-------------|
| **Newly Registered Domain (NRD)** | WHOIS `age_days <= 7` (`+0.45`) or `<= 30` (`+0.30`) | `0.30–0.45` |
| **Fast-Flux Hosting** | `>= 5` A/AAAA IPs with `min_ttl <= 120s` | `0.40` |
| **Suspicious ASN** | Team Cymru DNS IP→ASN matched against known bulletproof/high-abuse ASNs | `0.20` |
| **Registrar / Privacy / Expiry** | High-abuse registrar (`+0.15`), privacy-protected NRD (`+0.10`), expires in `<= 30d` (`+0.10`) | `0.10–0.35` |
| **DNS & Email Hygiene** | Missing MX (`+0.15`), disposable NS (`+0.10`), missing NS (`+0.10`), no SPF/DMARC (`+0.05`) | `0.05–0.40` |

Multi-layer `TTLCache` caches full analysis (1h), DNS (1h), WHOIS (24h), and ASN lookups (6h).

---

## Verification & Smoke Checks

Run the repository's built-in checks from the repo root or respective module directories:

```bash
# ML feature extraction, grouping, threshold calibration, and HTML/DOM parity checks
python -m ml_pipeline.test_features

# Backend checks (run from backend/)
cd backend
python verify_predictor.py       # Tranco top-sites allowlist & abused-host/platform checks
python verify_domain_intel.py    # Async DomainIntelService live lookup check (requires network)
python verify_soc_agent.py       # SOCAgentService smoke test (uses mock mode if GROQ_API_KEY is unset)

# Extension local PageAnalyzer heuristic tests (from extension/; requires Node.js)
cd ../extension
npm install
node test_analyzer.js
```

---

## Security Considerations

| Concern | Mitigation |
|---------|------------|
| **Minimal Extension Permissions** | `manifest.json` requests only `activeTab`, `tabs`, `storage`, `alarms`, and HTTP/HTTPS host permissions; CSP restricts extension pages to `script-src 'self'; object-src 'none'; base-uri 'none'`. |
| **DOM & Overlay Isolation** | `content/content.js` reads DOM attributes only without executing page scripts; `warning-overlay.js` renders inside a `closed` Shadow DOM with `textContent`/HTML escaping. |
| **LLM Privacy Boundary** | `/predict/scan` strips `page_text` (`exclude={"page_text"}`) before passing `html_analysis` to `SOCAgentService`. |
| **API Hardening** | `TrustedHostMiddleware`, restricted `CORS_ORIGINS`, SlowAPI rate limits (`20–120/min`), `32 KB` request size cap, and disabled Swagger/ReDoc when `DEBUG=false`. |
| **Container Hardening** | Multi-stage `Dockerfile` runs as non-root `phishguard` (`uid 1001`) with `HF_HUB_OFFLINE=1` and no build toolchain in the runtime image. |
| **Model Serialization** | XGBoost models use `.json`; `joblib` artifacts (`url_text_model.joblib`, `page_text_model.joblib`) should only be loaded from your own local training runs. |

---

## Contributing

1. Fork the repository and create a feature branch.
2. For ML pipeline or feature changes, run `python -m ml_pipeline.test_features` and include before/after held-out PR-AUC / FPR metrics from `training_report.json`.
3. Run the relevant verification scripts in `backend/` and `extension/` before submitting a pull request.
