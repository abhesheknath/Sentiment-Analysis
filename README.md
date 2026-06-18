# Sentiment Analysis — Foreign Firms' China Strategy

Research project analysing CEO sentiment and strategic stance toward China among 28 major multinationals (2015–2025), using LLM-assisted text coding and panel-data regression.

---

## Project Overview

This codebase supports a three-task research pipeline:

| Task | Description | Output |
|------|-------------|--------|
| **Task 1** | CEO Sentiment Classification (GPT-4o-mini) | Dual-dimension coding: sentiment score (−2 to +2) + strategic stance |
| **Task 2** | China Policy Mapping | Structured table of 15+ major Chinese/US/EU policies and their firm-level impact |
| **Task 3** | Regression Analysis | Ordered logit, binary logit, and FE-LPM models of China strategy determinants |

**Firms covered:** Tesla, BMW, Toyota, Microsoft, NVIDIA, SAP, Pfizer, AstraZeneca, Novartis, and 19 others across Automotive, Technology, Healthcare, and Financial Services sectors.

---

## Repository Structure

```
Sentiment-Analysis/
├── notebooks/
│   ├── RA_SBS_Main.ipynb                    # Tasks 1 & 2: CEO sentiment + policy mapping
│   ├── RA_SBS_Week1_Sentiment_Coding.ipynb  # Week 1: Dual-dimension LLM coding pipeline
│   └── RA_SBS_Week2_Panel_Construction.ipynb # Week 2: Panel dataset construction runner
│
├── scripts/
│   ├── regression/
│   │   └── china_strategy_regression.py     # Task 3: Ordered logit, binary logit, FE-LPM
│   └── panel_construction/
│       ├── AstraZeneca/
│       │   └── run_gpt_scoring.py           # GPT-4o-mini scoring for AstraZeneca documents
│       ├── NVIDIA/
│       │   └── NVIDIA_panel_pipeline.py     # Full panel pipeline for NVIDIA (Steps 1–9)
│       ├── Toyota/
│       │   └── toyota_panel_construction.py # Full panel pipeline for Toyota
│       └── SAP/
│           └── SAP_panel_construction.py    # Panel pipeline using local Ollama LLM
│
└── requirements.txt
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your OpenAI API key

All scripts that call the OpenAI API read the key from the environment:

```bash
export OPENAI_API_KEY="sk-..."
```

The `SAP_panel_construction.py` script uses [Ollama](https://ollama.com) (local, free) by default. To use OpenAI instead, set `USE_OPENAI = True` inside the script.

---

## Usage

### Task 1 & 2 — CEO Sentiment + Policy Mapping (Notebook)

Open `notebooks/RA_SBS_Main.ipynb` in Jupyter. The notebook is self-contained and runs both tasks sequentially.

**Task 1** queries GPT-4o-mini for CEO statements about China from 28 firms and classifies each statement by stance (optimistic / cautious / hedging / de-risking / uncertainty).

**Task 2** maps 15+ major China/US/EU policies (e.g. Made in China 2025, US Semiconductor Export Controls, PIPL, Anti-Foreign Sanctions Law) to the affected firms and industries.

### Week 1 — Dual-Dimension LLM Coding Pipeline

Open `notebooks/RA_SBS_Week1_Sentiment_Coding.ipynb`. This notebook:
- Reads executive snippets from an Excel input file (`Executive_Snippets.xlsx`)
- Codes each snippet on two independent dimensions via GPT-4o-mini:
  - **Sentiment Score**: −2.0 (strongly negative) to +2.0 (strongly positive)
  - **Strategic Stance**: Expanding / Maintaining / Hedging / De-risking / Withdrawing
- Detects and flags sentiment–stance divergence
- Saves results to a formatted 4-sheet Excel workbook

Update `INPUT_FILE` and `OUTPUT_FILE` paths at the top of the notebook before running.

### Week 2 — Panel Dataset Construction

Open `notebooks/RA_SBS_Week2_Panel_Construction.ipynb`. This notebook orchestrates the per-firm panel construction scripts for AstraZeneca, NVIDIA, SAP, and Toyota.

### Task 3 — Regression Analysis

```bash
cd scripts/regression
python china_strategy_regression.py
```

Expects `panel_dataset_all_firms.csv` in the same directory (not included — see **Data** note below).

Outputs 9 figures (`fig1_*.png` … `fig9_*.png`) and a `regression_table.xlsx`.

**Models estimated:**
- Model 1a/1b: Ordered Logistic Regression (Spec A: N=99; Spec B: N=67)
- Model 2: Binary Logit (robustness check)
- Model 3: FE-LPM with firm fixed effects and clustered standard errors

**Key regressors:**
| Variable | Description |
|----------|-------------|
| `tension_index` | AI-adjusted Geopolitical Risk (AI GPR) |
| `china_rev_share` | China Revenue Dependence — CRD (1-yr lag) |
| `political_risk` | Political Risk index (1-yr lag) |
| `log_total_assets` | Firm size control |

### Per-firm Panel Construction Scripts

Each script under `scripts/panel_construction/` automates a 9-step pipeline:

1. Document inventory
2. GPT-4o-mini scoring (Y classification: Maintain / Double-Down)
3. CRD extraction (China Revenue Dependence)
4. PRisk computation
5. Log total assets
6. Panel assembly
7. Validation report
8. Codebook generation
9. Human–AI agreement sample

Run from within the firm's folder:
```bash
cd scripts/panel_construction/NVIDIA
python NVIDIA_panel_pipeline.py
```

---

## Data

Raw data (earnings call transcripts, annual reports, SEC filings, executive snippets) is **not included** in this repository due to copyright and size constraints. The scripts expect source documents in subdirectories named after each firm (e.g. `NVIDIA/earnings call/`, `NVIDIA/sec filing/`).

---

## Key Dependencies

| Package | Purpose |
|---------|---------|
| `openai` | GPT-4o-mini API calls |
| `pandas`, `numpy` | Data manipulation |
| `statsmodels` | Ordered logit, logit, OLS regression |
| `scikit-learn` | Standardisation (z-scores) |
| `matplotlib`, `seaborn` | Figures |
| `openpyxl` | Excel output |
| `pypdf`, `pdfminer.six` | PDF text extraction |
| `pdfplumber` | PDF table extraction |

---

## Notes

- All source links in Task 1 and Task 2 outputs are **hardcoded verified IR URLs** — GPT-generated URLs are discarded as unreliable.
- Executive names and roles are post-processed against a `VERIFIED_EXECUTIVES` dictionary to correct hallucinations.
- IT sector firms (Microsoft, NVIDIA, SAP) are always Y=1 (Maintain) — sector dummies are excluded from logit models to avoid complete separation; sector variation is absorbed by firm FEs in the LPM.
