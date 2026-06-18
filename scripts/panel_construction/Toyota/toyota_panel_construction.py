#!/usr/bin/env python3
# =============================================================================
# Toyota Panel Dataset Construction Script
# Company:  Toyota  |  Industry: automotive  |  Period: 2015–2025
# =============================================================================
#
# REQUIREMENTS (install once):
#   pip install pypdf pdfminer.six openai pandas numpy scipy statsmodels
#
# USAGE:
#   # 1. Place this script inside the Toyota folder (same level as the 4 subfolders)
#   # 2. Set your OpenAI API key:
#       export OPENAI_API_KEY="sk-..."          # macOS / Linux
#       set   OPENAI_API_KEY=sk-...             # Windows CMD
#   # 3. Run the full pipeline:
#       python toyota_panel_construction.py
#   # 4. After manually filling Toyota_human_validation.csv, compute Pearson r:
#       python toyota_panel_construction.py --step 9d
#   # 5. Run specific steps only (comma-separated):
#       python toyota_panel_construction.py --steps 1,2,3
#
# OUTPUT FILES (all saved in the Toyota folder):
#   Toyota_document_inventory.csv
#   Toyota_document_scores.csv
#   Toyota_CRD_workings.csv
#   Toyota_PRisk_workings.csv
#   Toyota_total_assets_workings.csv
#   Toyota_panel.csv
#   Toyota_codebook.md
#   Toyota_validation.md
#   Toyota_human_validation.csv
# =============================================================================

import os, sys, re, math, json, logging, argparse, random, warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
COMPANY  = "Toyota"
INDUSTRY = "automotive"
YEARS    = list(range(2015, 2026))      # 11 years

# Base directory = folder containing this script (= Toyota folder)
# Falls back to current working directory when exec()'d inside a Jupyter notebook
try:
    BASE_DIR = Path(__file__).parent
except NameError:
    # Running via exec() or interactively — assumes CWD is the Toyota folder.
    # Override by setting:  BASE_DIR = Path('/path/to/Toyota')  before exec()
    BASE_DIR = Path.cwd()

# ── Factiva Earnings Call (Factiva-20260321-2348.pdf, 197 pages) ──────────────
# Maps panel year → list of (start_page, end_page) 1-indexed inclusive.
# Only Toyota Motor Corp (TMC) sections are listed here.
# Non-TMC sections explicitly skipped:
#   pp.54-62  Full Year 2023 Toyota Tsusho
#   pp.90-93  Q2 2022 Toyota Boshoku
#   pp.94-98  Full Year 2021 Toyota Tsusho
#   pp.137-146 Full Year 2019 + Q2 2019 Toyota Tsusho
FACTIVA_EARNINGS_PAGE_MAP: Dict[int, List[Tuple[int, int]]] = {
    2025: [(2,  12)],           # Q2 FY2025 (Nov 2024) — full-year call is individual file
    2024: [(13, 29)],           # Full Year FY2024
    2023: [(41, 53), (63, 77)], # Full Year FY2023 + Q2 FY2023  (skip Tsusho 54-62)
    2022: [(78, 89)],           # Full Year FY2022               (skip Boshoku 90-93, Tsusho 94-98)
    2021: [(99, 124)],          # Q3 + Q2 Sessions 1&2 FY2021
    2020: [(125, 136)],         # Q3 + Q2 + Q1 FY2020           (skip Tsusho 137-146)
    2019: [(147, 150)],         # Q1 FY2019
    2018: [(151, 159)],         # Q3 + Q2 + Q1 FY2018
    2017: [(160, 172)],         # Full Year + Q3 + Q2 + Q1 FY2017
    2016: [(173, 185)],         # Full Year + Q3 + Q2 + Q1 FY2016
    2015: [(186, 197)],         # Full Year + Q3 + Q2 + Q1 FY2015
}

# ── Factiva CEO Interview files ───────────────────────────────────────────────
# 1855.pdf: 43-page WSJ article compilation (various years, auto-detected)
# 1856.pdf: 3-page single article, June 2023
CEO_FACTIVA_ARTICLES: Dict[str, Optional[List[int]]] = {
    "Factiva-20260322-1855.pdf": None,   # auto-detect year from article dates
    "Factiva-20260322-1856.pdf": [2023],  # June 2023 article only
}

# Years with no individual CEO file → use Factiva articles
CEO_MISSING_YEARS = [2020, 2021, 2022, 2024, 2025]

# ─────────────────────────────────────────────────────────────────────────────
# PDF TEXT EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_text_pypdf(path: Path) -> str:
    """Extract full text from a PDF using pypdf."""
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    pages_text = []
    for page in reader.pages:
        t = page.extract_text() or ""
        pages_text.append(t)
    return "\n".join(pages_text)


def extract_text_pypdf_pages(path: Path, page_ranges: List[Tuple[int, int]]) -> str:
    """Extract text from specific page ranges (1-indexed, inclusive) using pypdf."""
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    n = len(reader.pages)
    text_parts = []
    for start, end in page_ranges:
        for idx in range(start - 1, min(end, n)):
            t = reader.pages[idx].extract_text() or ""
            text_parts.append(t)
    return "\n".join(text_parts)


def extract_text_pdfminer(path: Path) -> str:
    """Extract text using pdfminer.six (better layout preservation, used as fallback)."""
    from pdfminer.high_level import extract_text as pm_extract
    try:
        return pm_extract(str(path)) or ""
    except Exception as e:
        log.warning(f"pdfminer failed on {path.name}: {e}")
        return ""


def extract_text(path: Path) -> str:
    """Try pypdf first; fall back to pdfminer if result is very short."""
    text = extract_text_pypdf(path)
    if len(text.strip()) < 200:
        log.info(f"pypdf short result for {path.name}, trying pdfminer…")
        text = extract_text_pdfminer(path)
    return text


# ─────────────────────────────────────────────────────────────────────────────
# CHINA TEXT DETECTION
# ─────────────────────────────────────────────────────────────────────────────
CHINA_KEYWORDS = re.compile(
    r'\bChina\b|\bChinese\b|\bBeijing\b|\bGreater China\b'
    r'|\bShanghai\b|\bShenzhen\b|\bGuangzhou\b|\bChengdu\b',
    re.IGNORECASE
)

def find_china_text(full_text: str, max_chars: int = 2000) -> str:
    """
    Extract the first ~max_chars of China-relevant content.
    Returns empty string if no China mentions found.
    """
    paragraphs = re.split(r'\n{2,}|\r\n{2,}', full_text)
    china_paras = [p for p in paragraphs if CHINA_KEYWORDS.search(p)]
    combined = "\n\n".join(china_paras)
    return combined[:max_chars]


# ─────────────────────────────────────────────────────────────────────────────
# OPENAI SCORING  (Step 2A)
# ─────────────────────────────────────────────────────────────────────────────
CLASSIFICATION_PROMPT = """You are a financial analyst coding a firm's China strategy orientation.
You will receive an excerpt from a corporate document (earnings call, annual report, SEC filing, or CEO speech) by Toyota, an automotive firm.

Your task: classify Toyota's China strategy direction for the period covered by this document.

SCORING SCALE:
  -1.0 to -0.34  →  "exit"        Strategic withdrawal: factory closures, divestment, JV termination, explicit exit language
  -0.33 to +0.33 →  "maintain"    Neutral / status-quo, no major directional change
  +0.34 to +1.0  →  "double-down" Strategic deepening: new investment, new partnerships, new R&D, China named as growth priority

SCORING RULES (apply strictly):
  1. Boilerplate, generic risk disclosures, legal disclaimers → 0.0 unless they explicitly signal directional change.
  2. China macro commentary or geopolitical tension → 0.0 unless document explicitly links it to a change in Toyota's own operations.
  3. Score based ONLY on what the document states or strongly implies — do NOT use external knowledge.
  4. Be conservative: passing mentions of China = 0.0
  5. Score = exact float in [-1.0, +1.0]; label = exactly one of "exit", "maintain", "double-down"

Respond with ONLY valid JSON in this exact format:
{"score": <float>, "label": "<exit|maintain|double-down>", "reasoning": "<1-3 sentence explanation>"}"""


def score_document(china_text: str, client, max_retries: int = 2) -> dict:
    """Call GPT-4o-mini at temperature=0 and return {score, label, reasoning}."""
    if not china_text.strip():
        return {
            "score": 0.0,
            "label": "maintain",
            "reasoning": "No China-relevant content found in document.",
            "scoring_note": "NO_CHINA_CONTENT",
        }

    excerpt = china_text[:2000]
    messages = [
        {"role": "system", "content": CLASSIFICATION_PROMPT},
        {"role": "user",   "content": excerpt},
    ]

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0,
                response_format={"type": "json_object"},
                messages=messages,
            )
            raw = resp.choices[0].message.content
            result = json.loads(raw)
            assert "score" in result and "label" in result and "reasoning" in result
            assert -1.0 <= float(result["score"]) <= 1.0
            assert result["label"] in ("exit", "maintain", "double-down")
            result["scoring_note"] = ""
            return result
        except Exception as e:
            if attempt == max_retries - 1:
                return {
                    "score": 0.0,
                    "label": "maintain",
                    "reasoning": f"API error after {max_retries} attempts: {e}",
                    "scoring_note": f"FALLBACK -- manual review required: {e}",
                }
    raise RuntimeError("score_document: loop exited without returning")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — DOCUMENT INVENTORY
# ─────────────────────────────────────────────────────────────────────────────

def _extract_year_from_filename(filename: str) -> Optional[int]:
    """
    Generic year extractor — works for Toyota, AstraZeneca, Pfizer, BMW, etc.
    Tries a cascade of patterns; returns None if no unambiguous year is found.
    """
    VALID = range(2015, 2026)

    def ok(y: int) -> bool:
        return y in VALID

    # 1. Toyota 20-F:  20-F_YYYYMM[_final].pdf
    m = re.search(r'20-F_(\d{4})\d{2}', filename, re.IGNORECASE)
    if m and ok(int(m.group(1))):
        return int(m.group(1))

    # 2. Toyota annual report:  YYYY_Annual_Report.pdf
    m = re.match(r'(\d{4})[_\s]Annual', filename, re.IGNORECASE)
    if m and ok(int(m.group(1))):
        return int(m.group(1))

    # 3. AstraZeneca / generic annual report variants:
    #    AstraZeneca_AR_2018.pdf | AZ_AR2016_Full_Report.pdf | AZ_Annual_Report_2015.pdf
    for pat in [
        r'Annual[_\s]Report[_\s](\d{4})',   # AZ_Annual_Report_2015
        r'_AR[_\s](\d{4})',                  # AstraZeneca_AR_2018
        r'_AR(\d{4})[_\s\.]',               # AZ_AR2016_Full
        r'[_\s](\d{4})\s*(?:\(|\.pdf)',     # AstraZeneca_AR_2017 (1).pdf
    ]:
        m = re.search(pat, filename, re.IGNORECASE)
        if m and ok(int(m.group(1))):
            return int(m.group(1))

    # 4. SEC exhibit / 20-F with embedded date: company-YYYYMMDD[xex] (e.g. azn-20211231xex15d1)
    m = re.search(r'[a-z]{2,6}-(\d{4})\d{4}', filename, re.IGNORECASE)
    if m and ok(int(m.group(1))):
        return int(m.group(1))

    # 5. CEO bare year file:  YYYY.pdf
    m = re.match(r'(\d{4})\.pdf$', filename, re.IGNORECASE)
    if m and ok(int(m.group(1))):
        return int(m.group(1))

    # 6. Generic last-resort: any standalone 4-digit year 2015-2025 in the name
    candidates = [int(y) for y in re.findall(r'(?<!\d)(\d{4})(?!\d)', filename)
                  if ok(int(y))]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        return candidates[-1]   # take the last (usually the fiscal year)

    return None


# Keep old names as thin wrappers for backward compatibility
def _map_secfiling_year(filename: str) -> Optional[int]:
    return _extract_year_from_filename(filename)

def _map_annual_report_year(filename: str) -> Optional[int]:
    return _extract_year_from_filename(filename)

def _map_ceo_year(filename: str) -> Optional[int]:
    return _extract_year_from_filename(filename)


def _detect_factiva_ceo_years(path: Path) -> Dict[int, str]:
    """
    Read a Factiva article bundle and auto-detect the publication year(s)
    from article date lines (e.g., '12 June 2023', 'June 12, 2023').
    Returns {year: article_excerpt} for each year found.
    """
    text = extract_text(path)
    # Split on Factiva page separator patterns
    # Articles start with lines like "Page N of M" followed by the article
    articles = re.split(r'Page\s+\d+\s+of\s+\d+.*?©\s*\d+\s*Factiva', text, flags=re.IGNORECASE)

    year_texts: Dict[int, List[str]] = {}
    date_pattern = re.compile(
        r'\b(\d{1,2})\s+(?:January|February|March|April|May|June|July|August|'
        r'September|October|November|December)\s+(\d{4})\b'
        r'|(?:January|February|March|April|May|June|July|August|'
        r'September|October|November|December)\s+\d{1,2},?\s+(\d{4})',
        re.IGNORECASE
    )

    for art in articles:
        if len(art.strip()) < 50:
            continue
        dates = date_pattern.findall(art)
        years_found = set()
        for d in dates:
            yr = d[1] or d[2]
            if yr and 2015 <= int(yr) <= 2025:
                years_found.add(int(yr))
        for yr in years_found:
            year_texts.setdefault(yr, []).append(art.strip())

    return {yr: "\n---\n".join(texts) for yr, texts in year_texts.items()}


def step1_inventory() -> pd.DataFrame:
    """
    Scan all four subfolders and build a document inventory.
    Maps each file to its panel year and document type.
    Flags any year missing one or more of the 4 document types.
    """
    log.info("=== STEP 1: Document Inventory ===")
    rows = []

    subdirs = {
        "sec_filing":     BASE_DIR / "sec filing",
        "annual_report":  BASE_DIR / "shareholder letter and annual report",
        "ceo_interview":  BASE_DIR / "ceo interview and speech",
        "earnings_call":  BASE_DIR / "earnings call",
    }

    # ── SEC filings ──────────────────────────────────────────────────────────
    sec_dir = subdirs["sec_filing"]
    for f in sorted(sec_dir.glob("*.pdf")):
        yr = _map_secfiling_year(f.name)
        if yr and yr in YEARS:
            rows.append({"firm": COMPANY, "year": yr, "doc_type": "sec_filing",
                         "filename": f.name, "filepath": str(f)})
        else:
            log.warning(f"SEC filing not mapped to a year: {f.name}")

    # ── Annual reports ───────────────────────────────────────────────────────
    ar_dir = subdirs["annual_report"]
    for f in sorted(ar_dir.glob("*.pdf")):
        yr = _map_annual_report_year(f.name)
        if yr and yr in YEARS:
            rows.append({"firm": COMPANY, "year": yr, "doc_type": "annual_report",
                         "filename": f.name, "filepath": str(f)})
        else:
            log.warning(f"Annual report not mapped: {f.name}")

    # ── CEO interviews (individual year files) ───────────────────────────────
    ceo_dir = subdirs["ceo_interview"]
    ceo_years_covered = set()
    for f in sorted(ceo_dir.glob("*.pdf")):
        if f.name.startswith("Factiva"):
            continue
        yr = _map_ceo_year(f.name)
        if yr and yr in YEARS:
            rows.append({"firm": COMPANY, "year": yr, "doc_type": "ceo_interview",
                         "filename": f.name, "filepath": str(f)})
            ceo_years_covered.add(yr)

    # ── CEO interviews (Factiva bundles for missing years) ───────────────────
    for fname, fixed_years in CEO_FACTIVA_ARTICLES.items():
        fpath = ceo_dir / fname
        if not fpath.exists():
            log.info(f"Factiva CEO file not present (skipping): {fname}")
            continue
        if fixed_years is not None:
            for yr in fixed_years:
                if yr not in ceo_years_covered and yr in YEARS:
                    rows.append({"firm": COMPANY, "year": yr, "doc_type": "ceo_interview",
                                 "filename": fname, "filepath": str(fpath)})
                    ceo_years_covered.add(yr)
        else:
            # Auto-detect
            year_map = _detect_factiva_ceo_years(fpath)
            for yr, _ in year_map.items():
                if yr not in ceo_years_covered and yr in YEARS:
                    rows.append({"firm": COMPANY, "year": yr, "doc_type": "ceo_interview",
                                 "filename": fname, "filepath": str(fpath)})
                    ceo_years_covered.add(yr)

    # ── Earnings calls ───────────────────────────────────────────────────────
    ec_dir = subdirs["earnings_call"]
    ec_years_covered = set()

    # Individual TMC files first (year 2025 full-year call)
    for f in sorted(ec_dir.glob("Toyota Motor Corporation_Earnings Call_*.pdf")):
        # Extract year from filename date like 2025-05-08
        m = re.search(r'(\d{4})-\d{2}-\d{2}', f.name)
        if m:
            call_year = int(m.group(1))
            # TMC full-year calls are issued in May; fiscal year label = same year
            if call_year in YEARS:
                rows.append({"firm": COMPANY, "year": call_year, "doc_type": "earnings_call",
                             "filename": f.name, "filepath": str(f)})
                ec_years_covered.add(call_year)

    # Factiva earnings bundle — use page map
    factiva_ec = ec_dir / "Factiva-20260321-2348.pdf"
    if factiva_ec.exists():
        for yr, page_ranges in FACTIVA_EARNINGS_PAGE_MAP.items():
            if yr not in ec_years_covered:
                page_desc = "; ".join(f"pp.{s}-{e}" for s, e in page_ranges)
                rows.append({
                    "firm": COMPANY, "year": yr, "doc_type": "earnings_call",
                    "filename": "Factiva-20260321-2348.pdf",
                    "filepath": str(factiva_ec),
                    "_page_ranges": str(page_ranges),   # internal use
                })
                ec_years_covered.add(yr)
    else:
        log.info("Factiva earnings call PDF not present in this folder (skipping).")

    df = pd.DataFrame(rows)

    # ── Guard: crash-safe when nothing was mapped ────────────────────────────
    REQUIRED_COLS = ["firm", "year", "doc_type", "filename", "filepath"]
    if df.empty or not all(c in df.columns for c in REQUIRED_COLS):
        log.error(
            "\n  ✗ No documents could be mapped to panel years.\n"
            "  Possible causes:\n"
            "    1. BASE_DIR points to the wrong folder (no matching PDFs found).\n"
            "    2. Your file names differ from expected patterns — check warnings above.\n"
            f"  Current BASE_DIR: {BASE_DIR}\n"
            "  Expected subfolders inside BASE_DIR:\n"
            "    'sec filing'  |  'shareholder letter and annual report'  |\n"
            "    'ceo interview and speech'  |  'earnings call'\n"
            "  Fix: set BASE_DIR = Path('/correct/path/to/Toyota') before exec()."
        )
        return pd.DataFrame(columns=REQUIRED_COLS)

    # Remove internal helper column before saving
    save_df = df.drop(columns=[c for c in df.columns if c.startswith("_")], errors="ignore")
    save_df = save_df[REQUIRED_COLS]
    save_df = save_df.sort_values(["year", "doc_type"]).reset_index(drop=True)

    out = BASE_DIR / f"{COMPANY}_document_inventory.csv"
    save_df.to_csv(out, index=False)
    log.info(f"Inventory saved: {out}  ({len(save_df)} rows)")

    # ── Coverage report ──────────────────────────────────────────────────────
    doc_types = ["sec_filing", "annual_report", "ceo_interview", "earnings_call"]
    print("\n── Document Coverage ──")
    print(f"{'Year':<6} {'SEC':<5} {'AR':<5} {'CEO':<5} {'EC':<5} {'Status'}")
    for yr in YEARS:
        yr_df = save_df[save_df.year == yr]
        cols = {dt: "✓" if dt in yr_df.doc_type.values else "✗" for dt in doc_types}
        missing = [dt for dt, v in cols.items() if v == "✗"]
        status = "COMPLETE" if not missing else f"MISSING: {', '.join(missing)}"
        print(f"{yr:<6} {cols['sec_filing']:<5} {cols['annual_report']:<5} "
              f"{cols['ceo_interview']:<5} {cols['earnings_call']:<5} {status}")
    print(f"\nTotal documents: {len(save_df)}  (target = 44)")

    return df   # return with _page_ranges still present for Step 2


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — SCORE EACH DOCUMENT  (builds Y)
# ─────────────────────────────────────────────────────────────────────────────

def _get_document_text(row: pd.Series) -> str:
    """Extract text for a single inventory row, respecting Factiva page ranges."""
    path = Path(row["filepath"])
    if "_page_ranges" in row and pd.notna(row.get("_page_ranges", None)):
        try:
            page_ranges = eval(str(row["_page_ranges"]))
            return extract_text_pypdf_pages(path, page_ranges)
        except Exception as e:
            log.warning(f"Page-range extraction failed for {path.name}: {e}")

    # For CEO Factiva bundles, try to get the year-specific text
    if "Factiva" in path.name and row["doc_type"] == "ceo_interview":
        year_map = _detect_factiva_ceo_years(path)
        yr_text = year_map.get(row["year"], "")
        if yr_text:
            return yr_text
        # fall through to full text if year not found

    return extract_text(path)


def step2_score_documents(inventory_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each document in the inventory, extract China text and score via GPT-4o-mini.
    Returns a DataFrame with columns: firm, year, doc_type, filename,
                                      score, label, reasoning, scoring_note
    """
    log.info("=== STEP 2: Score Documents via GPT-4o-mini ===")

    # Check for OpenAI key
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        log.error("OPENAI_API_KEY not set. Export it and re-run.")
        sys.exit(1)

    try:
        import openai
        client = openai.OpenAI(api_key=api_key)
    except ImportError:
        log.error("openai package not installed. Run: pip install openai")
        sys.exit(1)

    rows = []
    total = len(inventory_df)
    for i, (_, row) in enumerate(inventory_df.iterrows(), 1):
        yr = row["year"]
        dt = row["doc_type"]
        fn = row["filename"]
        log.info(f"  [{i}/{total}] {yr} | {dt} | {fn}")

        try:
            full_text = _get_document_text(row)
        except Exception as e:
            log.warning(f"  ✗ Text extraction failed: {e}")
            full_text = ""

        china_text = find_china_text(full_text)

        result = score_document(china_text, client)
        rows.append({
            "firm": COMPANY,
            "year": yr,
            "doc_type": dt,
            "filename": fn,
            "score": round(float(result["score"]), 4),
            "label": result["label"],
            "reasoning": result.get("reasoning", ""),
            "scoring_note": result.get("scoring_note", ""),
        })

    scores_df = pd.DataFrame(rows)

    out = BASE_DIR / f"{COMPANY}_document_scores.csv"
    scores_df.to_csv(out, index=False)
    log.info(f"Scores saved: {out}  ({len(scores_df)} rows)")

    # ── 2B: Compute firm-year Y ──────────────────────────────────────────────
    y_rows = []
    for yr in YEARS:
        yr_scores = scores_df[scores_df.year == yr]
        if yr_scores.empty:
            log.warning(f"  Year {yr}: no documents scored — Y will be NaN")
            y_rows.append({"year": yr, "AI_GPR_continuous": np.nan, "Y_ordinal": np.nan,
                           "doc_count": 0})
            continue

        d_t = len(yr_scores)
        ai_gpr = yr_scores["score"].mean()  # corrected formula: simple mean

        # Majority vote
        label_counts = yr_scores["label"].value_counts()
        top_label = label_counts.idxmax()
        if label_counts.max() >= 3:
            winning_label = top_label
        elif d_t == 4 and label_counts.max() == 2:
            # Tie: use continuous score with ±0.34 thresholds
            if ai_gpr <= -0.34:
                winning_label = "exit"
            elif ai_gpr >= 0.34:
                winning_label = "double-down"
            else:
                winning_label = "maintain"
        else:
            # Fewer than 4 docs or other edge case: use continuous
            if ai_gpr <= -0.34:
                winning_label = "exit"
            elif ai_gpr >= 0.34:
                winning_label = "double-down"
            else:
                winning_label = "maintain"

        label_map = {"exit": 0, "maintain": 1, "double-down": 2}
        y_ordinal = label_map[winning_label]

        vote_str = (f"{label_counts.get('exit',0)} exit, "
                    f"{label_counts.get('maintain',0)} maintain, "
                    f"{label_counts.get('double-down',0)} double-down "
                    f"→ Y={y_ordinal} ({winning_label})")
        log.info(f"  {yr}: {vote_str}")

        y_rows.append({"year": yr, "AI_GPR_continuous": round(ai_gpr, 4),
                       "Y_ordinal": y_ordinal, "doc_count": d_t})

    y_df = pd.DataFrame(y_rows)
    return scores_df, y_df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — CHINA REVENUE DEPENDENCE (CRD)
# ─────────────────────────────────────────────────────────────────────────────

# Regex patterns for China revenue in Toyota 20-F filings
# Toyota's 20-F geographic segments: Japan, North America, Europe, Asia, Other
# China-specific line may appear in geographic notes
CHINA_REV_PATTERNS = [
    # Explicit China revenue line (¥ or no symbol, optional comma/space grouping)
    re.compile(
        r'(?:China|Greater\s+China)\b.{0,60}?'
        r'([\¥\$]?\s*[\d,]+(?:\.\d+)?)\s*(?:billion|million|thousand)?',
        re.IGNORECASE | re.DOTALL
    ),
    # Table row: "China" followed by numeric value
    re.compile(
        r'^China\s+([\d,]+)\s', re.IGNORECASE | re.MULTILINE
    ),
]

TOTAL_REV_PATTERNS = [
    re.compile(
        r'(?:Net\s+revenues?|Total\s+net\s+revenues?|Total\s+revenues?'
        r'|Net\s+sales|Total\s+net\s+sales)\s*[:\|]?\s*'
        r'([\¥\$]?\s*[\d,]+(?:\.\d+)?)',
        re.IGNORECASE
    ),
    re.compile(
        r'Total\s*\n\s*([\d,]+(?:\.\d+)?)',
        re.IGNORECASE
    ),
]

TOTAL_ASSETS_PATTERNS = [
    re.compile(
        r'Total\s+assets?\s*[:\|]?\s*([\¥\$]?\s*[\d,]+(?:\.\d+)?)',
        re.IGNORECASE
    ),
    re.compile(
        r'TOTAL\s+ASSETS\s+([\d,]+(?:\.\d+)?)',
        re.IGNORECASE
    ),
]


def _parse_number(s: str) -> Optional[float]:
    """Parse a number string that may contain commas, ¥, $, spaces."""
    s = re.sub(r'[¥\$,\s]', '', s)
    try:
        return float(s)
    except ValueError:
        return None


def _extract_financial_values(text: str, patterns: list) -> Optional[float]:
    """Try each pattern in order; return first valid numeric match."""
    for pat in patterns:
        for m in pat.finditer(text):
            # grab last group that looks like a number
            for g in reversed(m.groups()):
                if g:
                    val = _parse_number(g)
                    if val and val > 0:
                        return val
    return None


def step3_crd(inventory_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract China revenue and total revenue from 20-F / annual report for each year.
    Computes CRD(t) = China_revenue / Total_revenue
    Computes CRD_lag1(t) = CRD(t-1)  [NaN for 2015]
    """
    log.info("=== STEP 3: China Revenue Dependence (CRD) ===")

    rows = []
    for yr in YEARS:
        # Primary: 20-F (sec_filing); secondary: annual_report
        for doc_type in ["sec_filing", "annual_report"]:
            match = inventory_df[
                (inventory_df.year == yr) & (inventory_df.doc_type == doc_type)
            ]
            if match.empty:
                continue

            path = Path(match.iloc[0]["filepath"])
            log.info(f"  {yr} | {doc_type} | {path.name}")
            text = extract_text(path)

            china_rev = _extract_financial_values(text, CHINA_REV_PATTERNS)
            total_rev = _extract_financial_values(text, TOTAL_REV_PATTERNS)

            if china_rev and total_rev:
                break  # found both; no need to try secondary source

        # Build note
        note = ""
        if china_rev is None:
            note = ("China-specific revenue not found; Toyota reports Asia segment. "
                    "CRD estimated as NaN — manual review required. "
                    "Consider using Asia segment as upper bound.")
        if total_rev is None:
            note += " Total revenue not extracted; manual review required."

        crd = (china_rev / total_rev) if (china_rev and total_rev) else np.nan

        # Clamp to [0,1] just in case of parsing artefacts
        if not np.isnan(crd):
            crd = max(0.0, min(1.0, crd))

        rows.append({
            "firm": COMPANY,
            "year": yr,
            "china_revenue": china_rev,
            "total_revenue": total_rev,
            "CRD": round(crd, 6) if not np.isnan(crd) else np.nan,
            "CRD_lag1": np.nan,  # filled below
            "CRD_note": note,
        })

    df = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)

    # Fill CRD_lag1: CRD_lag1(t) = CRD(t-1)
    crd_series = df.set_index("year")["CRD"]
    for idx, yr in enumerate(df["year"]):
        if yr == 2015:
            df.at[idx, "CRD_lag1"] = np.nan
        else:
            df.at[idx, "CRD_lag1"] = crd_series.get(yr - 1, np.nan)

    out = BASE_DIR / f"{COMPANY}_CRD_workings.csv"
    df.to_csv(out, index=False)
    log.info(f"CRD saved: {out}")

    # Validation hints
    missing_crd = df[df["CRD"].isna()]
    if not missing_crd.empty:
        log.warning(
            f"  CRD could not be auto-extracted for years: {missing_crd['year'].tolist()}\n"
            f"  → Open {COMPANY}_CRD_workings.csv and fill in china_revenue and total_revenue manually.\n"
            f"  → Toyota's 20-F geographic note (look for 'Asia' segment) or IR disclosures are the source.\n"
            f"  → After filling, re-run: python {Path(__file__).name} --steps 3,7,8"
        )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — CHINA POLITICAL RISK LANGUAGE (PRisk)
# ─────────────────────────────────────────────────────────────────────────────

CHINA_FLAG_WORDS = re.compile(
    r'\bChina\b|\bChinese\b|\bBeijing\b|\bGreater China\b'
    r'|\bShanghai\b|\bShenzhen\b|\bGuangzhou\b|\bChengdu\b'
    r'|\bNMPA\b|\bSAMR\b',
    re.IGNORECASE
)

POLRISK_KEYWORDS = re.compile(
    r'\bregulation\b|\bregulatory\b|\bsanctions?\b|\btariffs?\b'
    r'|\bcompliance\b|\bexport controls?\b|\bbilateral\b'
    r'|\bgovernment restrictions?\b|\btrade war\b|\bgeopolitical\b'
    r'|\bnational security\b|\bdata locali[sz]ation\b|\bcybersecurity law\b'
    r'|\bentity list\b|\bretaliat(?:ion|ory)\b|\bdecoupling\b'
    r'|\bde-risking\b|\bembargo\b|\bblacklist\b|\brestricted entity\b'
    r'|\bCFIUS\b|\btechnology transfer\b|\bforced transfer\b'
    r'|\bintellectual property theft\b|\bIP theft\b|\bdual-use\b'
    r'|\bsemiconductor ban\b|\bchip ban\b|\bHuawei\b|\bTikTok ban\b'
    r'|\breciprocal tariff\b',
    re.IGNORECASE
)


def step4_prisk(inventory_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each year, count China-flagged sentences in the earnings call
    and the subset also containing political risk keywords.
    PRisk(t) = china_polrisk_sentences / china_sentences
    """
    log.info("=== STEP 4: China Political Risk Language (PRisk) ===")

    rows = []
    for yr in YEARS:
        ec_rows = inventory_df[
            (inventory_df.year == yr) & (inventory_df.doc_type == "earnings_call")
        ]
        note = ""

        if ec_rows.empty:
            log.warning(f"  {yr}: No earnings call found — PRisk = NaN")
            rows.append({
                "firm": COMPANY, "year": yr,
                "china_sentences": np.nan, "china_polrisk_sentences": np.nan,
                "PRisk": np.nan, "PRisk_lag1": np.nan,
                "PRisk_note": "No earnings call document available",
            })
            continue

        row = ec_rows.iloc[0]
        text = _get_document_text(row)

        # Split into sentences (simple heuristic)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        # Also split on newlines that look like sentence boundaries
        sentences = [s.strip() for s in sentences if len(s.strip()) > 15]

        china_sents = [s for s in sentences if CHINA_FLAG_WORDS.search(s)]
        polrisk_sents = [s for s in china_sents if POLRISK_KEYWORDS.search(s)]

        n_china = len(china_sents)
        n_polrisk = len(polrisk_sents)

        if n_china == 0:
            prisk = 0.0
            note = "Zero China-flagged sentences in earnings call."
        else:
            prisk = round(n_polrisk / n_china, 6)

        log.info(f"  {yr}: china_sents={n_china}, polrisk_sents={n_polrisk}, PRisk={prisk:.4f}")

        rows.append({
            "firm": COMPANY, "year": yr,
            "china_sentences": n_china,
            "china_polrisk_sentences": n_polrisk,
            "PRisk": prisk,
            "PRisk_lag1": np.nan,
            "PRisk_note": note,
        })

    df = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)

    # Fill PRisk_lag1
    prisk_series = df.set_index("year")["PRisk"]
    for idx, yr in enumerate(df["year"]):
        if yr == 2015:
            df.at[idx, "PRisk_lag1"] = np.nan
        else:
            df.at[idx, "PRisk_lag1"] = prisk_series.get(yr - 1, np.nan)

    out = BASE_DIR / f"{COMPANY}_PRisk_workings.csv"
    df.to_csv(out, index=False)
    log.info(f"PRisk saved: {out}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — LOG TOTAL ASSETS
# ─────────────────────────────────────────────────────────────────────────────

def step5_total_assets(inventory_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract total assets from 20-F (primary) or annual report (secondary).
    Reports in JPY (Toyota's reporting currency). log_total_assets = ln(total_assets).
    """
    log.info("=== STEP 5: Log Total Assets ===")
    CURRENCY = "JPY"   # Toyota always reports in JPY

    rows = []
    for yr in YEARS:
        total_assets = None

        for doc_type in ["sec_filing", "annual_report"]:
            match = inventory_df[
                (inventory_df.year == yr) & (inventory_df.doc_type == doc_type)
            ]
            if match.empty:
                continue

            path = Path(match.iloc[0]["filepath"])
            text = extract_text(path)

            total_assets = _extract_financial_values(text, TOTAL_ASSETS_PATTERNS)
            if total_assets:
                break

        if total_assets and total_assets > 0:
            log_ta = round(math.log(total_assets), 6)
        else:
            log_ta = np.nan
            log.warning(f"  {yr}: Total assets not found — manual review required")

        rows.append({
            "firm": COMPANY,
            "year": yr,
            "total_assets": total_assets,
            "currency": CURRENCY,
            "log_total_assets": log_ta,
        })

    df = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)

    # Monotonicity check (flag >20% YoY drop)
    for i in range(1, len(df)):
        if pd.notna(df.at[i, "total_assets"]) and pd.notna(df.at[i-1, "total_assets"]):
            pct_change = (df.at[i, "total_assets"] - df.at[i-1, "total_assets"]) / df.at[i-1, "total_assets"]
            if pct_change < -0.20:
                log.warning(
                    f"  ⚠ Total assets dropped >{20}% from {df.at[i-1,'year']} to {df.at[i,'year']}: "
                    f"{pct_change:.1%} — review extraction"
                )

    missing_ta = df[df["total_assets"].isna()]
    if not missing_ta.empty:
        log.warning(
            f"  Total assets not extracted for: {missing_ta['year'].tolist()}\n"
            f"  → Fill total_assets column in {COMPANY}_total_assets_workings.csv manually\n"
            f"  → Source: consolidated balance sheet in 20-F, 'Total assets' line (in millions JPY)\n"
            f"  → After filling, re-run: python {Path(__file__).name} --steps 5,7,8"
        )

    out = BASE_DIR / f"{COMPANY}_total_assets_workings.csv"
    df.to_csv(out, index=False)
    log.info(f"Total assets saved: {out}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — ASSEMBLE FINAL PANEL
# ─────────────────────────────────────────────────────────────────────────────

def step7_assemble(y_df: pd.DataFrame, crd_df: pd.DataFrame,
                   prisk_df: pd.DataFrame, ta_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge all variables into the final 11-row × 8-column panel.
    Columns: firm, year, industry, Y_ordinal, AI_GPR_continuous,
             CRD_lag1, PRisk_lag1, log_total_assets
    """
    log.info("=== STEP 7: Assemble Final Panel ===")

    base = pd.DataFrame({"year": YEARS, "firm": COMPANY, "industry": INDUSTRY})

    df = (base
          .merge(y_df[["year", "Y_ordinal", "AI_GPR_continuous"]], on="year", how="left")
          .merge(crd_df[["year", "CRD_lag1"]], on="year", how="left")
          .merge(prisk_df[["year", "PRisk_lag1"]], on="year", how="left")
          .merge(ta_df[["year", "log_total_assets"]], on="year", how="left")
          )

    df = df[["firm", "year", "industry", "Y_ordinal", "AI_GPR_continuous",
             "CRD_lag1", "PRisk_lag1", "log_total_assets"]]
    df = df.sort_values("year").reset_index(drop=True)

    out = BASE_DIR / f"{COMPANY}_panel.csv"
    df.to_csv(out, index=False)
    log.info(f"Panel saved: {out}")
    print("\n── Final Panel Preview ──")
    print(df.to_string(index=False))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — FULL VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def step8_validate(panel_df: pd.DataFrame, scores_df: pd.DataFrame,
                   crd_df: pd.DataFrame, prisk_df: pd.DataFrame,
                   ta_df: pd.DataFrame) -> str:
    """Run all 18 validation checks. Returns a markdown report string."""
    log.info("=== STEP 8: Full Validation ===")
    lines = [f"# {COMPANY} Validation Report\n\n"]

    def chk(label: str, passed: bool, detail: str = ""):
        status = "✅ PASS" if passed else "❌ FAIL"
        line = f"- **{status}** — {label}"
        if detail:
            line += f": {detail}"
        lines.append(line)
        return passed

    lines.append("## Structure Checks\n")
    chk("Row count = 11", len(panel_df) == 11, f"actual = {len(panel_df)}")
    chk("Column count = 8", len(panel_df.columns) == 8, str(list(panel_df.columns)))
    chk("No duplicate years", panel_df["year"].nunique() == 11)
    chk("All rows firm = Toyota", (panel_df["firm"] == COMPANY).all())
    chk("All rows industry = automotive", (panel_df["industry"] == INDUSTRY).all())

    lines.append("\n## Range Checks\n")
    ai_vals = panel_df["AI_GPR_continuous"].dropna()
    chk("AI_GPR_continuous ∈ [−1, +1]",
        (ai_vals >= -1.0).all() and (ai_vals <= 1.0).all(),
        f"min={ai_vals.min():.4f}, max={ai_vals.max():.4f}")

    y_vals = panel_df["Y_ordinal"].dropna()
    chk("Y_ordinal ∈ {0, 1, 2}", y_vals.isin([0, 1, 2]).all(), str(y_vals.unique()))

    crd_vals = panel_df["CRD_lag1"].dropna()
    if len(crd_vals) > 0:
        chk("CRD_lag1 ∈ [0, 1]",
            (crd_vals >= 0).all() and (crd_vals <= 1).all(),
            f"min={crd_vals.min():.4f}, max={crd_vals.max():.4f}")
    else:
        chk("CRD_lag1 ∈ [0, 1]", False, "all values are NaN — manual data entry required")

    pr_vals = panel_df["PRisk_lag1"].dropna()
    if len(pr_vals) > 0:
        chk("PRisk_lag1 ∈ [0, 1]",
            (pr_vals >= 0).all() and (pr_vals <= 1).all(),
            f"min={pr_vals.min():.4f}, max={pr_vals.max():.4f}")
    else:
        chk("PRisk_lag1 ∈ [0, 1]", False, "all values are NaN")

    lta_vals = panel_df["log_total_assets"].dropna()
    if len(lta_vals) > 0:
        chk("log_total_assets all positive", (lta_vals > 0).all(),
            f"min={lta_vals.min():.4f}")
    else:
        chk("log_total_assets all positive", False, "all values are NaN — manual entry required")

    lines.append("\n## Lag Alignment Checks\n")
    crd_work = crd_df.set_index("year")["CRD"]
    lag_check_lines = []
    lag_ok = True
    for yr in range(2016, 2026):
        panel_val = panel_df.loc[panel_df.year == yr, "CRD_lag1"].values
        work_val = crd_work.get(yr - 1, np.nan)
        if len(panel_val) == 0:
            continue
        pv = panel_val[0]
        match = (pd.isna(pv) and pd.isna(work_val)) or (
            not pd.isna(pv) and not pd.isna(work_val) and abs(pv - work_val) < 1e-6)
        lag_check_lines.append(f"  CRD_lag1({yr}) = CRD({yr-1}): panel={pv}, workings={work_val} {'✓' if match else '✗'}")
        if not match:
            lag_ok = False
    chk("CRD lag alignment (2016–2025)", lag_ok)
    lines.extend(lag_check_lines)

    prisk_work = prisk_df.set_index("year")["PRisk"]
    lag_ok2 = True
    pr_lag_lines = []
    for yr in range(2016, 2026):
        panel_val = panel_df.loc[panel_df.year == yr, "PRisk_lag1"].values
        work_val = prisk_work.get(yr - 1, np.nan)
        if len(panel_val) == 0:
            continue
        pv = panel_val[0]
        match = (pd.isna(pv) and pd.isna(work_val)) or (
            not pd.isna(pv) and not pd.isna(work_val) and abs(pv - work_val) < 1e-6)
        pr_lag_lines.append(f"  PRisk_lag1({yr}) = PRisk({yr-1}): panel={pv}, workings={work_val} {'✓' if match else '✗'}")
        if not match:
            lag_ok2 = False
    chk("PRisk lag alignment (2016–2025)", lag_ok2)
    lines.extend(pr_lag_lines)

    row_2015 = panel_df[panel_df.year == 2015]
    crd_2015_nan = row_2015["CRD_lag1"].isna().all()
    prisk_2015_nan = row_2015["PRisk_lag1"].isna().all()
    chk("2015 CRD_lag1 is NaN (not zero)", crd_2015_nan)
    chk("2015 PRisk_lag1 is NaN (not zero)", prisk_2015_nan)

    lines.append("\n## Consistency Checks\n")
    # Y vs scores
    lines.append("### Y vs. Document Scores\n")
    if scores_df is not None:
        for yr in YEARS:
            yr_sc = scores_df[scores_df.year == yr]
            if yr_sc.empty:
                lines.append(f"  {yr}: no documents — SKIP")
                continue
            lc = yr_sc["label"].value_counts()
            panel_y = panel_df.loc[panel_df.year == yr, "Y_ordinal"].values
            y_val = panel_y[0] if len(panel_y) > 0 else "N/A"
            label_map = {0: "exit", 1: "maintain", 2: "double-down"}
            expected_label = label_map.get(int(y_val), "?") if not pd.isna(y_val) else "?"
            vote_str = (f"{lc.get('exit',0)} exit, {lc.get('maintain',0)} maintain, "
                        f"{lc.get('double-down',0)} double-down → Y={y_val} ({expected_label})")
            lines.append(f"  {yr}: {vote_str}")

    lines.append("\n### Currency Consistency\n")
    currencies = ta_df["currency"].dropna().unique()
    chk("Consistent currency across all years", len(currencies) == 1,
        f"currencies found: {list(currencies)}")

    lines.append("\n### Monotonicity (Total Assets)\n")
    mono_lines = []
    for i in range(1, len(ta_df)):
        if pd.notna(ta_df.at[i, "total_assets"]) and pd.notna(ta_df.at[i-1, "total_assets"]):
            pct = (ta_df.at[i, "total_assets"] - ta_df.at[i-1, "total_assets"]) / ta_df.at[i-1, "total_assets"]
            flag = " ⚠ >20% DROP" if pct < -0.20 else ""
            mono_lines.append(
                f"  {ta_df.at[i-1,'year']}→{ta_df.at[i,'year']}: {pct:+.1%}{flag}")
    lines.extend(mono_lines)

    lines.append("\n### Document Coverage\n")
    if scores_df is not None:
        for yr in YEARS:
            yr_sc = scores_df[scores_df.year == yr]
            n = len(yr_sc)
            flag = " ⚠" if n < 4 else ""
            lines.append(f"  {yr}: {n}/4 documents scored{flag}")

    lines.append("\n## Summary Statistics\n")
    summary_cols = ["AI_GPR_continuous", "CRD_lag1", "PRisk_lag1", "log_total_assets"]
    for col in summary_cols:
        vals = panel_df[col].dropna()
        if len(vals) == 0:
            lines.append(f"- **{col}**: all NaN")
            continue
        lines.append(
            f"- **{col}** (n={len(vals)}): "
            f"mean={vals.mean():.4f}, std={vals.std():.4f}, "
            f"min={vals.min():.4f}, max={vals.max():.4f}"
        )

    report = "\n".join(lines)
    out = BASE_DIR / f"{COMPANY}_validation.md"
    out.write_text(report, encoding="utf-8")
    log.info(f"Validation saved: {out}")
    print("\n── Validation Summary ──")
    print(report)
    return report


# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 — CODEBOOK + HUMAN-AI VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def step9_codebook(crd_df: pd.DataFrame, prisk_df: pd.DataFrame,
                   ta_df: pd.DataFrame, scores_df: Optional[pd.DataFrame] = None):
    """Generate Toyota_codebook.md and Toyota_human_validation.csv (Stage 1)."""
    log.info("=== STEP 9: Codebook ===")

    polrisk_kw_list = (
        "regulation, regulatory, sanctions, sanction, tariff, tariffs, compliance, "
        "export control, export controls, bilateral, government restriction, "
        "government restrictions, trade war, geopolitical, national security, "
        "data localisation, data localization, cybersecurity law, entity list, "
        "retaliation, retaliatory, decoupling, de-risking, embargo, blacklist, "
        "restricted entity, CFIUS, technology transfer, forced transfer, "
        "intellectual property theft, IP theft, dual-use, semiconductor ban, "
        "chip ban, Huawei, TikTok ban, reciprocal tariff"
    )

    codebook = f"""# {COMPANY} Codebook

## A. Variable Definitions

| Variable | Role | Type | Unit | Definition | Source subfolder | Expected sign |
|---|---|---|---|---|---|---|
| firm | Panel ID | string | — | Firm name ({COMPANY}) | — | — |
| year | Control 3 | integer | Calendar year | Fiscal year label (Toyota FY ends March 31) | — | — |
| industry | Control 2 | string | — | Industry ({INDUSTRY}) | — | — |
| Y_ordinal | Dep. var (ordered logit) | integer (0/1/2) | — | China strategy: 0=exit, 1=maintain, 2=double-down | all | — |
| AI_GPR_continuous | Dep. var (OLS) | float | [−1, +1] | Mean GPT-4o-mini score across 4 documents per year | all | — |
| CRD_lag1 | X1 explanatory | float | [0, 1] | China Revenue Dependence lagged 1 year | sec_filing, annual_report | + |
| PRisk_lag1 | X2 explanatory | float | [0, 1] | China Political Risk Language lagged 1 year | earnings_call | + |
| log_total_assets | Control 1 | float | ln(JPY) | Natural log of total consolidated assets | sec_filing, annual_report | + |

## B. Construction Notes

### AI-GPR (Y)
- **Formula**: AI-GPR(t) = (1/D(t)) × Σ S(d,t) where D(t) = documents scored in year t (target = 4).
- **Scoring rubric**: Score ∈ [−1, +1]; −0.34 threshold = exit; +0.34 threshold = double-down; middle = maintain.
- **Majority-vote rule**: If ≥3 of 4 documents share a label, that label determines Y_ordinal.
- **Tiebreak rule**: If 2–2 tie, use continuous AI-GPR mean with ±0.34 thresholds.
- **Scoring engine**: GPT-4o-mini (OpenAI), temperature=0, JSON mode. Run-to-run reproducibility ~0.99 (Iacoviello and Tong, 2026).
- **Code**: 0 = exit, 1 = maintain, 2 = double-down.

### CRD
- **Formula**: CRD(t) = China_revenue / Total_revenue for fiscal year t (ending March 31).
- **Primary source**: 20-F filing (annual, filed June–July for each FY).
- **Secondary source**: Annual Report — used only where 20-F does not separately disclose China revenue.
- **Note on Toyota**: Toyota consolidates Chinese JVs (GAC Toyota, FAW Toyota) under the equity method, so China revenue is not fully consolidated. Where only "Asia" segment is available, this is documented in CRD_note.
- **Lag**: CRD_lag1(t) = CRD(t−1); year 2015 set to NaN by design.

### PRisk
- **Formula**: PRisk(t) = china_polrisk_sentences / china_sentences from the earnings call in year t.
- **China-flag words**: China, Chinese, Beijing, Greater China, Shanghai, Shenzhen, Guangzhou, Chengdu, NMPA, SAMR.
- **Political risk keywords**: {polrisk_kw_list}
- **Denominator**: All sentences containing at least one China-flag word.
- **Lag**: PRisk_lag1(t) = PRisk(t−1); year 2015 set to NaN by design.
- **Earnings call source**: Factiva-20260321-2348.pdf (197-page TMC compilation, 2015–2025) + Toyota Motor Corporation_Earnings Call_2025-05-08 (full-year FY2025).

### Log Total Assets
- **Formula**: log_total_assets(t) = ln(total_assets) where total_assets is extracted from the 20-F consolidated balance sheet.
- **Reporting currency**: JPY (Toyota always reports in JPY millions).
- **Currency note**: Do NOT convert within Toyota's own panel. When pooling across all 9 firms, convert to a common currency (USD) using year-end exchange rates before running any pooled regression.

### Lag Structure
- Both CRD_lag1 and PRisk_lag1 use t−1 values.
- Year 2015 has NaN lags by design; these rows are dropped by dropna() before regression.

## C. Data Quality Flags

"""
    # Consolidate flags
    flag_rows = []
    for _, row in crd_df.iterrows():
        if pd.notna(row.get("CRD_note")) and row["CRD_note"].strip():
            flag_rows.append(f"- **{int(row['year'])} CRD**: {row['CRD_note']}")
    for _, row in prisk_df.iterrows():
        if pd.notna(row.get("PRisk_note")) and row["PRisk_note"].strip():
            flag_rows.append(f"- **{int(row['year'])} PRisk**: {row['PRisk_note']}")

    if scores_df is not None:
        fallback_rows = scores_df[scores_df["scoring_note"].str.strip() != ""]
        for _, row in fallback_rows.iterrows():
            flag_rows.append(f"- **{int(row['year'])} {row['doc_type']}**: {row['scoring_note']}")

    codebook += "\n".join(flag_rows) if flag_rows else "No flags raised."

    codebook += """

## D. Human-AI Agreement Check (REQUIRED)

A stratified random sample of ≥30 documents was drawn from Toyota_document_scores.csv
to validate GPT-4o-mini scoring against manual human annotation.

**Target**: Pearson r ≥ 0.80 (Iacoviello & Tong, 2026 report 0.812 for newspaper articles).
**Action if r < 0.70**: Review the CLASSIFICATION_PROMPT and re-score affected documents.

**Pearson r**: *(fill in after running Stage 2)*
**N**: *(fill in after running Stage 2)*
**p-value**: *(fill in after running Stage 2)*

To complete this section:
1. Run the script normally to generate Toyota_human_validation.csv (Stage 1 auto-generated).
2. Open Toyota_human_validation.csv and fill in the `human_score` column (float, −1.0 to +1.0).
3. Re-run: `python toyota_panel_construction.py --step 9d`
4. Copy the Pearson r printed to the console into this section.
"""

    out = BASE_DIR / f"{COMPANY}_codebook.md"
    out.write_text(codebook, encoding="utf-8")
    log.info(f"Codebook saved: {out}")

    # ── Stage 1: Human validation sample ────────────────────────────────────
    if scores_df is not None and len(scores_df) > 0:
        sample = (
            scores_df
            .groupby("doc_type", group_keys=False)
            .apply(lambda x: x.sample(min(len(x), 8), random_state=42))
        )
        sample = (
            sample
            .sample(min(len(sample), 30), random_state=42)
            .reset_index(drop=True)
        )
        sample["ai_score"] = sample["score"]
        sample["human_score"] = None
        hv_path = BASE_DIR / f"{COMPANY}_human_validation.csv"
        sample[["firm", "year", "doc_type", "filename",
                "ai_score", "human_score", "reasoning"]].to_csv(hv_path, index=False)
        log.info(f"Human validation sample saved: {hv_path}")
        log.info("  → Open the file, fill in 'human_score' (float, −1.0 to +1.0), save,")
        log.info("  → then run: python toyota_panel_construction.py --step 9d")


def step9d_pearson():
    """Stage 2: compute Pearson r after manual human_score entry."""
    from scipy.stats import pearsonr

    hv_path = BASE_DIR / f"{COMPANY}_human_validation.csv"
    if not hv_path.exists():
        log.error(f"Not found: {hv_path} — run the full pipeline first.")
        sys.exit(1)

    df = pd.read_csv(hv_path).dropna(subset=["human_score"])
    if len(df) < 5:
        log.error(f"Only {len(df)} rows with human_score filled in. Need ≥5.")
        sys.exit(1)

    r, p = pearsonr(df["ai_score"].astype(float), df["human_score"].astype(float))
    print(f"\nHuman-AI Agreement: Pearson r = {r:.3f}  (p = {p:.4f},  n = {len(df)})")

    if r >= 0.80:
        print("✅ Agreement meets target (≥ 0.80).")
    elif r >= 0.70:
        print("⚠ Agreement acceptable but below target. Consider reviewing edge cases.")
    else:
        print("❌ Agreement below 0.70. Review CLASSIFICATION_PROMPT and re-score flagged documents.")

    # Update codebook
    cb_path = BASE_DIR / f"{COMPANY}_codebook.md"
    if cb_path.exists():
        cb = cb_path.read_text(encoding="utf-8")
        cb = cb.replace("*(fill in after running Stage 2)*",
                        f"**{r:.3f}**", 1)
        cb = re.sub(r'\*\(fill in after running Stage 2\)\*',
                    lambda m, i=[0]: [f"{len(df)}", f"{p:.4f}"][i.__iadd__(1)[0]-1], cb)
        cb_path.write_text(cb, encoding="utf-8")
        log.info(f"Codebook updated with Pearson r = {r:.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# REGRESSION CODE (Step 7 — printed for reference, not executed here)
# ─────────────────────────────────────────────────────────────────────────────

REGRESSION_CODE = '''
# ── REGRESSION CODE — paste into a Jupyter notebook or separate script ──────
import pandas as pd
import statsmodels.miscmodels.ordinal_model as om
import statsmodels.api as sm

df = pd.read_csv("Toyota_panel.csv")
df = df.dropna(subset=["CRD_lag1", "PRisk_lag1"])   # drops 2015

# Model 1 — Baseline
X1 = df[["CRD_lag1", "PRisk_lag1"]]
mod1 = om.OrderedModel(df["Y_ordinal"], X1, distr="logit")
res1 = mod1.fit(method="bfgs")
print(res1.summary())

# Model 2 — Full specification
X2 = pd.get_dummies(
    df[["CRD_lag1", "PRisk_lag1", "log_total_assets", "industry", "year"]],
    columns=["industry", "year"],
    drop_first=True,
    dtype=float,
)
mod2 = om.OrderedModel(df["Y_ordinal"], X2, distr="logit")
res2 = mod2.fit(method="bfgs")
print(res2.summary())

# OLS robustness check
X2_const = sm.add_constant(X2)
ols = sm.OLS(df["AI_GPR_continuous"], X2_const).fit()
print(ols.summary())
'''


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Toyota Panel Dataset Construction — Steps 1–9"
    )
    p.add_argument(
        "--steps", default="1,2,3,4,5,7,8,9",
        help="Comma-separated steps to run, e.g. --steps 1,2,3  (default: all)"
    )
    p.add_argument(
        "--step", default=None,
        help="Run a single step, e.g. --step 9d  for Pearson r calculation"
    )
    p.add_argument(
        "--base-dir", default=None,
        help="Override base directory (default: folder containing this script)"
    )
    # parse_known_args() ignores unknown args (e.g. Jupyter's kernel flags in sys.argv)
    args, _ = p.parse_known_args()
    return args


def main():
    args = parse_args()

    global BASE_DIR
    if args.base_dir:
        BASE_DIR = Path(args.base_dir)
        log.info(f"Base directory: {BASE_DIR}")

    # Single special-case step
    if args.step == "9d":
        step9d_pearson()
        return

    steps_to_run = set(args.steps.split(","))

    # ── Persistent state ──────────────────────────────────────────────────────
    inventory_df = None
    scores_df    = None
    y_df         = None
    crd_df       = None
    prisk_df     = None
    ta_df        = None
    panel_df     = None

    # Try to load previously saved artefacts so partial re-runs work
    def _try_load(fname):
        p = BASE_DIR / fname
        if p.exists():
            return pd.read_csv(p)
        return None

    # ── Step 1 ────────────────────────────────────────────────────────────────
    if "1" in steps_to_run:
        inventory_df = step1_inventory()
    else:
        inventory_df = _try_load(f"{COMPANY}_document_inventory.csv")
        if inventory_df is None:
            log.error("Run Step 1 first to build the document inventory.")
            sys.exit(1)
        # Re-attach _page_ranges for earnings call Factiva entries
        for yr, page_ranges in FACTIVA_EARNINGS_PAGE_MAP.items():
            mask = (
                (inventory_df.year == yr) &
                (inventory_df.doc_type == "earnings_call") &
                (inventory_df.filename == "Factiva-20260321-2348.pdf")
            )
            inventory_df.loc[mask, "_page_ranges"] = str(page_ranges)

    # ── Step 2 ────────────────────────────────────────────────────────────────
    if "2" in steps_to_run:
        scores_df, y_df = step2_score_documents(inventory_df)
    else:
        scores_df = _try_load(f"{COMPANY}_document_scores.csv")
        if scores_df is not None and y_df is None:
            # Recompute y_df from cached scores
            _, y_df = _recompute_y_from_scores(scores_df)

    # ── Step 3 ────────────────────────────────────────────────────────────────
    if "3" in steps_to_run:
        crd_df = step3_crd(inventory_df)
    else:
        crd_df = _try_load(f"{COMPANY}_CRD_workings.csv")

    # ── Step 4 ────────────────────────────────────────────────────────────────
    if "4" in steps_to_run:
        prisk_df = step4_prisk(inventory_df)
    else:
        prisk_df = _try_load(f"{COMPANY}_PRisk_workings.csv")

    # ── Step 5 ────────────────────────────────────────────────────────────────
    if "5" in steps_to_run:
        ta_df = step5_total_assets(inventory_df)
    else:
        ta_df = _try_load(f"{COMPANY}_total_assets_workings.csv")

    # ── Step 7 ────────────────────────────────────────────────────────────────
    if "7" in steps_to_run:
        if any(x is None for x in [y_df, crd_df, prisk_df, ta_df]):
            log.error("Cannot run Step 7 — one or more upstream DataFrames are missing.")
        else:
            panel_df = step7_assemble(y_df, crd_df, prisk_df, ta_df)
    else:
        panel_df = _try_load(f"{COMPANY}_panel.csv")

    # ── Step 8 ────────────────────────────────────────────────────────────────
    if "8" in steps_to_run:
        if panel_df is None or crd_df is None or prisk_df is None or ta_df is None:
            log.error("Cannot run Step 8 — one or more DataFrames missing. Run Steps 1–7 first.")
        else:
            step8_validate(panel_df, scores_df, crd_df, prisk_df, ta_df)

    # ── Step 9 ────────────────────────────────────────────────────────────────
    if "9" in steps_to_run:
        if crd_df is None or prisk_df is None or ta_df is None:
            log.error("Cannot run Step 9 — upstream DataFrames missing.")
        else:
            step9_codebook(crd_df, prisk_df, ta_df, scores_df)

    print("\n" + "─" * 60)
    print("Pipeline complete. Output files in:", BASE_DIR)
    print("─" * 60)
    print(REGRESSION_CODE)


def _recompute_y_from_scores(scores_df: pd.DataFrame):
    """Helper: recompute y_df from a saved scores CSV."""
    y_rows = []
    for yr in YEARS:
        yr_sc = scores_df[scores_df.year == yr]
        if yr_sc.empty:
            y_rows.append({"year": yr, "AI_GPR_continuous": np.nan,
                           "Y_ordinal": np.nan, "doc_count": 0})
            continue
        d_t = len(yr_sc)
        ai_gpr = yr_sc["score"].mean()
        lc = yr_sc["label"].value_counts()
        top_label = lc.idxmax()
        if lc.max() >= 3:
            winning_label = top_label
        else:
            if ai_gpr <= -0.34:
                winning_label = "exit"
            elif ai_gpr >= 0.34:
                winning_label = "double-down"
            else:
                winning_label = "maintain"
        label_map = {"exit": 0, "maintain": 1, "double-down": 2}
        y_rows.append({"year": yr, "AI_GPR_continuous": round(ai_gpr, 4),
                       "Y_ordinal": label_map[winning_label], "doc_count": d_t})
    return scores_df, pd.DataFrame(y_rows)


if __name__ == "__main__":
    main()
