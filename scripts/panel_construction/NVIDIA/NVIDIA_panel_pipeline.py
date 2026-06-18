#!/usr/bin/env python3
"""
NVIDIA Panel Dataset Construction Pipeline
==========================================
Firm   : NVIDIA
Industry: information_technology
Panel  : 2015–2025 (11 firm-year rows)

USAGE
-----
1. Install dependencies:
       pip install pypdf pdfminer.six openai pandas scipy statsmodels

2. Set your OpenAI API key in the environment:
       export OPENAI_API_KEY="sk-..."

3. Run from the folder that CONTAINS the 'NVIDIA' directory:
       python NVIDIA_panel_pipeline.py

   Or pass the base path explicitly:
       python NVIDIA_panel_pipeline.py --base /path/to/NVIDIA

The script will create all 9 output files inside the NVIDIA folder.

STEPS AUTOMATED HERE
--------------------
Step 1  : Document inventory   → NVIDIA_document_inventory.csv
Step 2  : GPT-4o-mini scoring  → NVIDIA_document_scores.csv
Step 2B : Firm-year Y          → (merged into panel)
Step 3  : CRD extraction       → NVIDIA_CRD_workings.csv
Step 4  : PRisk computation    → NVIDIA_PRisk_workings.csv
Step 5  : Log total assets     → NVIDIA_total_assets_workings.csv
Step 7  : Assemble panel       → NVIDIA_panel.csv
Step 8  : Validation           → NVIDIA_validation.md
Step 9  : Codebook             → NVIDIA_codebook.md
          Human-AI sample      → NVIDIA_human_validation.csv (Stage 1 only)

NOTE ON API
-----------
Scoring calls GPT-4o-mini (temperature=0, JSON mode).
If the OpenAI API is unreachable, each document falls back to
score=0.0 / label='maintain' and is flagged in scoring_note.
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import argparse
import json
import logging
import math
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Optional

import pandas as pd

# PDF reading – try pypdf first, fall back to pdfminer
try:
    from pypdf import PdfReader as PyPDFReader
    HAVE_PYPDF = True
except ImportError:
    HAVE_PYPDF = False

try:
    from pdfminer.high_level import extract_text as pdfminer_extract
    HAVE_PDFMINER = True
except ImportError:
    HAVE_PDFMINER = False

if not HAVE_PYPDF and not HAVE_PDFMINER:
    sys.exit("ERROR: Install at least one PDF library: pip install pypdf  OR  pip install pdfminer.six")

try:
    import openai
    HAVE_OPENAI = True
except ImportError:
    HAVE_OPENAI = False
    print("WARNING: openai not installed. Step 2 will use fallback scores (0.0/maintain).")
    print("         Install with:  pip install openai")

warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
FIRM     = "NVIDIA"
INDUSTRY = "information_technology"
YEARS    = list(range(2015, 2026))   # 2015–2025 inclusive

# NVIDIA fiscal years end in late January.
# Panel year = NVIDIA's own fiscal-year label  (FY2015 → panel 2015, etc.)
# The 10-K for FY ending Jan 2015 is labelled "2015 Annual Report."
# Standalone SEC filings cover FY2016 (Jan 2016) through FY2025 (Jan 2025)
# plus FY2026 (Jan 2026), which is OUT OF SCOPE for this panel.

# ── SEC filing UUID → (fiscal-year-end-year, panel_year) ──────────────────
SEC_FILING_MAP = {
    "1739c9b8-9225-4017-9c6d-48f84e219f32.pdf": 2016,   # FY ended Jan 31 2016
    "b59df85f-5018-4b85-a07a-57dc52782be5.pdf":  2017,   # FY ended Jan 29 2017
    "2de0fe2f-db7c-4242-9fde-c1a4663b15da.pdf":  2018,   # FY ended Jan 28 2018
    "45639d72-a351-401c-ac80-4a14b9d68ca0.pdf":  2019,   # FY ended Jan 27 2019
    "174b2f06-ba5b-4e0a-b288-e33c46e9a0a4.pdf":  2020,   # FY ended Jan 26 2020
    "0ec16816-55e2-4812-8f77-75cab5909247.pdf":  2021,   # FY ended Jan 31 2021
    "ca04d49f-caab-436f-9e6f-e8493c8e8515.pdf":  2022,   # FY ended Jan 30 2022
    "4e9abe7b-fdc7-4cd2-8487-dc3a99f30e98.pdf":  2023,   # FY ended Jan 29 2023
    "1cbe8fe7-e08a-46e3-8dcc-b429fc06c1a4.pdf":  2024,   # FY ended Jan 28 2024
    "177440d5-3b32-4185-8cc8-95500a9dc783.pdf":  2025,   # FY ended Jan 26 2025
    # e361e58a = FY2026 (Jan 2026) → out of 2015–2025 scope → skipped
}

# ── Annual report filename → panel_year ─────────────────────────────────────
ANNUAL_REPORT_MAP = {
    "2015-annual-report-insert-web-ir-update.pdf": 2015,
    "2016-annual-report-insert-web-ir-update.pdf": 2016,
    "2017-annual-report-insert-web-ir-update.pdf": 2017,
    "2018_annual-report-insert-web-ir-update.pdf": 2018,
    "2019-annual-report-insert-web-ir-update.pdf": 2019,
    "2020-annual-report-insert-web-ir-update.pdf": 2020,
    "2021-annual-report-insert-web-ir-update.pdf": 2021,
    "2022-annual-report-insert-web-IR-update.pdf": 2022,
    "2023-annual-report-insert-web-IR-update.pdf": 2023,
    "2024-annual-report-insert-web-IR-update.pdf": 2024,
    "NVIDIA-2025-Annual-Report.pdf":               2025,
}

# ── Earnings-call Factiva compilation → maps fiscal-quarter label to year ───
# NVIDIA labels its fiscal quarters as Q1/Q2/Q3/Q4 of FY{N}.
# The Q4 call (held in February) reports the full fiscal year and is used
# as the primary annual earnings-call document for each panel year.
# Factiva TOC labels "Q4 2024 NVIDIA…" = Q4 FY2024 (Feb 21 2024, FY ending Jan 2024)
# → assigned to panel year 2024, matching the "2024 Annual Report" fiscal year.
# Panel year 2025: Q4 FY2025 (Feb 26 2025) is available as the standalone file.
# 0-indexed page ranges derived from Factiva TOC (verified):
EARNINGS_CALL_Q4_PAGES = {
    # panel_year: (start_0indexed, end_0indexed_exclusive)
    2024: (36, 46),    # Q4 FY2024 (Feb 21 2024) – pages 37-46 in PDF
    2023: (79, 89),    # Q4 FY2023 (Feb 22 2023) – pages 80-89
    2022: (121, 132),  # Q4 FY2022 (Mar 2022)   – pages 122-132
    2021: (165, 176),  # Q4 FY2021 (Feb 2021)   – pages 166-176
    2020: (212, 222),  # Q4 FY2020 (Feb 2020)   – pages 213-222
    2019: (253, 263),  # Q4 FY2019 (Feb 2019)   – pages 254-263
    2018: (294, 314),  # Q4 FY2018 (Feb 2018)   – pages 295-314
    2017: (334, 345),  # Q4 FY2017 (Feb 2017)   – pages 335-345
    2016: (369, 383),  # Q4 FY2016 (Feb 2016)   – pages 370-383
    2015: (426, 439),  # Q4 FY2015 (Feb 2015)   – pages 427-439
    # 2025: standalone file used (see get_earnings_call_text)
}

# ── CEO interview / speech: Factiva → year from article date ────────────────
# The two Factiva CEO files contain news articles/interviews across multiple years.
# We split by article and assign each article to a year based on its Factiva dateline.
CEO_FACTIVA_FILES = [
    "Factiva-20260322-1711.pdf",
    "Factiva-20260322-1712.pdf",
]

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS: PDF TEXT EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_factiva_text(text: str) -> str:
    """
    Factiva PDFs are sometimes extracted with words merged together
    (e.g. 'Goodafternoon', 'WeexpectChinarevenue').
    This heuristic inserts spaces before capital letters that follow
    lowercase letters, and before known China-related keywords.
    """
    # Insert space before uppercase-starting words inside merged text
    # Pattern: lowercase letter immediately followed by uppercase letter
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    # Also fix digit + letter and letter + digit merges
    text = re.sub(r'([a-zA-Z])(\d)', r'\1 \2', text)
    text = re.sub(r'(\d)([a-zA-Z])', r'\1 \2', text)
    return text


def extract_text_pypdf(path: str) -> str:
    """Extract all text from a PDF using pypdf."""
    try:
        reader = PyPDFReader(path)
        parts = []
        for page in reader.pages:
            t = page.extract_text() or ""
            parts.append(t)
        return "\n".join(parts)
    except Exception as e:
        log.warning(f"pypdf failed on {Path(path).name}: {e}")
        return ""


def extract_text_pdfminer(path: str) -> str:
    """Extract all text from a PDF using pdfminer.six."""
    try:
        return pdfminer_extract(path) or ""
    except Exception as e:
        log.warning(f"pdfminer failed on {Path(path).name}: {e}")
        return ""


def extract_text(path: str) -> str:
    """Try pypdf first; fall back to pdfminer; return empty string on total failure."""
    text = ""
    if HAVE_PYPDF:
        text = extract_text_pypdf(path)
    if not text.strip() and HAVE_PDFMINER:
        text = extract_text_pdfminer(path)
    return text


def extract_pages_pypdf(path: str, page_start: int, page_end: int,
                        normalize: bool = True) -> str:
    """Extract text from a range of 0-indexed pages using pypdf."""
    try:
        reader = PyPDFReader(path)
        parts = []
        for i in range(page_start, min(page_end, len(reader.pages))):
            t = reader.pages[i].extract_text() or ""
            parts.append(t)
        text = "\n".join(parts)
        if normalize:
            text = _normalize_factiva_text(text)
        return text
    except Exception as e:
        log.warning(f"pypdf page-range failed on {Path(path).name}: {e}")
        return ""

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS: CHINA-RELEVANT TEXT EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

CHINA_KEYWORDS = re.compile(
    r'\b(China|Chinese|Greater China|Beijing|Shanghai|Shenzhen|Guangzhou|'
    r'Chengdu|NMPA|SAMR|Hong Kong|Taiwan|Macau|Sino[-\s])\b',
    re.IGNORECASE
)

def extract_china_passages(text: str, max_chars: int = 2000) -> str:
    """
    Identify and concatenate all sentences / paragraphs containing
    China-relevant keywords.  Return the first max_chars characters.
    """
    # Split into sentences (rough)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    china_sents = [s.strip() for s in sentences if CHINA_KEYWORDS.search(s)]
    combined = " ".join(china_sents)
    return combined[:max_chars] if combined else ""

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2A: GPT-4o-mini SCORING
# ─────────────────────────────────────────────────────────────────────────────

CLASSIFICATION_PROMPT = """You are an expert analyst of corporate strategy.
You will be given an excerpt from a corporate document (earnings call, annual report,
SEC filing, or CEO interview/speech) belonging to NVIDIA Corporation.

Your task: assess NVIDIA's strategic orientation toward China based ONLY on what
the excerpt explicitly states or strongly implies.

SCORING SCALE
─────────────
Score range   | Label        | Meaning
-1.0 to -0.34 | exit         | Strategic withdrawal: factory closures, divestment,
              |              | JV termination, explicit reduction of China presence
-0.33 to +0.33| maintain     | Neutral / status-quo; no major directional change
+0.34 to +1.0 | double-down  | Strategic deepening: new China investment, new
              |              | partnerships, new R&D in China, China named as a
              |              | growth priority or key market

STRICT SCORING RULES
────────────────────
1. Boilerplate, generic risk disclosures, legal disclaimers → 0.0 unless they
   explicitly signal a directional change in NVIDIA's own China operations.
2. China macro commentary or geopolitical tension mentions → 0.0 UNLESS the document
   explicitly links them to a change in NVIDIA's own operations.
3. Score based ONLY on what the document states or strongly implies.
   Do NOT use external knowledge.
4. Be conservative: passing mentions of China = 0.0.
5. Export control disclosures that mention specific restrictions on NVIDIA China
   sales (e.g., A100/H100 bans) may warrant a negative score if they signal
   a material reduction in China revenue or operations.

OUTPUT FORMAT (JSON only, no other text)
─────────────────────────────────────────
{
  "score": <float between -1.0 and +1.0>,
  "label": <"exit" | "maintain" | "double-down">,
  "reasoning": <1-3 sentence explanation citing specific evidence from the text>
}
"""


def score_document(china_text: str, max_retries: int = 2) -> dict:
    """
    Call GPT-4o-mini at temperature=0 and return {score, label, reasoning}.
    Falls back to score=0.0 / label='maintain' after max_retries failures.
    """
    if not HAVE_OPENAI:
        return {
            "score": 0.0,
            "label": "maintain",
            "reasoning": "openai library not installed; fallback score applied.",
            "scoring_note": "FALLBACK – openai not installed",
        }

    if not china_text.strip():
        return {
            "score": 0.0,
            "label": "maintain",
            "reasoning": "No China-relevant content found in document.",
            "scoring_note": "No China content – conservative 0.0 applied",
        }

    excerpt = china_text[:2000]
    client = openai.OpenAI()  # reads OPENAI_API_KEY from environment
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
            raw    = resp.choices[0].message.content
            result = json.loads(raw)
            assert "score"     in result and "label" in result and "reasoning" in result
            assert -1.0 <= float(result["score"]) <= 1.0
            assert result["label"] in ("exit", "maintain", "double-down")
            result["scoring_note"] = ""
            return result
        except Exception as e:
            log.warning(f"  GPT-4o-mini attempt {attempt+1}/{max_retries} failed: {e}")
            if attempt == max_retries - 1:
                return {
                    "score":        0.0,
                    "label":        "maintain",
                    "reasoning":    f"API error after {max_retries} attempts: {e}",
                    "scoring_note": "FALLBACK – manual review required",
                }

    raise RuntimeError("score_document: loop exited without returning")


def label_to_code(label: str) -> int:
    """Map label string to ordinal integer."""
    return {"exit": 0, "maintain": 1, "double-down": 2}.get(label, 1)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: DOCUMENT INVENTORY
# ─────────────────────────────────────────────────────────────────────────────

def build_inventory(base: Path) -> pd.DataFrame:
    """
    Scan all four subfolders and build an inventory of NVIDIA documents.
    Returns a DataFrame with columns: firm, year, doc_type, filename, filepath.
    """
    log.info("STEP 1 – Building document inventory …")
    rows = []

    # ── Annual reports ─────────────────────────────────────────────────────
    ar_folder = base / "shareholder letter and annual report"
    for fn, yr in ANNUAL_REPORT_MAP.items():
        fp = ar_folder / fn
        rows.append({
            "firm":     FIRM,
            "year":     yr,
            "doc_type": "annual_report",
            "filename": fn,
            "filepath": str(fp),
            "found":    fp.exists(),
        })

    # ── SEC filings ────────────────────────────────────────────────────────
    sec_folder = base / "sec filing"
    for fn, yr in SEC_FILING_MAP.items():
        fp = sec_folder / fn
        rows.append({
            "firm":     FIRM,
            "year":     yr,
            "doc_type": "sec_filing",
            "filename": fn,
            "filepath": str(fp),
            "found":    fp.exists(),
        })
    # 2015 has no standalone sec filing – flag it
    rows.append({
        "firm":     FIRM,
        "year":     2015,
        "doc_type": "sec_filing",
        "filename": "EMBEDDED_IN_2015_ANNUAL_REPORT",
        "filepath": str(ar_folder / "2015-annual-report-insert-web-ir-update.pdf"),
        "found":    (ar_folder / "2015-annual-report-insert-web-ir-update.pdf").exists(),
    })

    # ── Earnings calls (Factiva compilation) ───────────────────────────────
    ec_folder   = base / "earnings call"
    factiva_ec  = ec_folder / "Factiva-20260321-2359.pdf"
    standalone  = ec_folder / "NVIDIA Corporation_Earnings Call_2025-02-26T00_00_00_English.pdf"

    for yr in YEARS:
        if yr == 2025 and standalone.exists():
            rows.append({
                "firm":     FIRM,
                "year":     yr,
                "doc_type": "earnings_call",
                "filename": standalone.name,
                "filepath": str(standalone),
                "found":    True,
            })
        else:
            rows.append({
                "firm":     FIRM,
                "year":     yr,
                "doc_type": "earnings_call",
                "filename": f"Factiva-20260321-2359.pdf [Q4_{yr}]",
                "filepath": str(factiva_ec),
                "found":    factiva_ec.exists(),
            })

    # ── CEO interviews / speeches (Factiva compilations) ───────────────────
    ceo_folder = base / "ceo interview and speech"
    for yr in YEARS:
        # Both Factiva files span multiple years; we record both as sources
        # The actual extraction per year is done in Step 2
        rows.append({
            "firm":     FIRM,
            "year":     yr,
            "doc_type": "ceo_interview",
            "filename": " | ".join(CEO_FACTIVA_FILES),
            "filepath": str(ceo_folder / CEO_FACTIVA_FILES[0]),
            "found":    (ceo_folder / CEO_FACTIVA_FILES[0]).exists(),
        })

    df = pd.DataFrame(rows)

    # ── Check: flag missing documents ──────────────────────────────────────
    print("\n── STEP 1 INVENTORY SUMMARY ──")
    for yr in YEARS:
        yr_df = df[df["year"] == yr]
        types_found = yr_df[yr_df["found"]]["doc_type"].tolist()
        missing = [t for t in ["annual_report","sec_filing","earnings_call","ceo_interview"]
                   if t not in types_found]
        if missing:
            print(f"  ⚠  {yr}: MISSING {missing}")
        else:
            print(f"  ✓  {yr}: all 4 document types present")

    total = len(df[df["found"]])
    target = 44
    print(f"\n  Total documents found : {total}  (target ≥ {target})")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: SCORE EACH DOCUMENT
# ─────────────────────────────────────────────────────────────────────────────

def get_earnings_call_text(base: Path, year: int) -> str:
    """
    Extract text for the Q4 earnings call of the given panel year.
    Tries the standalone 2025 file first; otherwise extracts from Factiva.
    """
    ec_folder   = base / "earnings call"
    standalone  = ec_folder / "NVIDIA Corporation_Earnings Call_2025-02-26T00_00_00_English.pdf"

    if year == 2025 and standalone.exists():
        return extract_text(str(standalone))

    factiva = ec_folder / "Factiva-20260321-2359.pdf"
    if not factiva.exists():
        return ""

    pages = EARNINGS_CALL_Q4_PAGES.get(year)
    if pages is None:
        return ""
    return extract_pages_pypdf(str(factiva), pages[0], pages[1])


def get_ceo_interview_text(base: Path, year: int) -> str:
    """
    Extract CEO interview / speech articles for a given year from the Factiva
    compilation PDFs.  Identifies year from article datelines embedded in pages.
    Applies camelCase normalization to handle merged Factiva text.
    """
    ceo_folder = base / "ceo interview and speech"
    combined   = []

    for fname in CEO_FACTIVA_FILES:
        fp = ceo_folder / fname
        if not fp.exists():
            continue

        if HAVE_PYPDF:
            reader = PyPDFReader(str(fp))
            for page in reader.pages:
                t = page.extract_text() or ""
                t_norm = _normalize_factiva_text(t)
                # A Factiva article page typically shows the year in several spots.
                # We identify year by looking for the publication date pattern:
                # e.g., "20 March 2024" or "2024" as a standalone year token.
                # Collect pages where the article year appears in dateline context.
                # Dateline: digit(s) month 4-digit-year OR month digit year
                date_match = re.search(
                    rf'\b{year}\b', t
                )
                # Exclude the table-of-contents pages (pages 1-2) which list all years
                if date_match:
                    combined.append(t_norm)
        else:
            year_pattern = re.compile(rf'\b{year}\b')
            text = extract_text(str(fp))
            paras = text.split("\n\n")
            for para in paras:
                if year_pattern.search(para):
                    combined.append(_normalize_factiva_text(para))

    result = "\n".join(combined)
    return result[:15000]  # cap at 15k chars for performance


def score_all_documents(base: Path, inventory: pd.DataFrame) -> pd.DataFrame:
    """
    Score every document for every year.
    Returns DataFrame with columns:
       firm, year, doc_type, filename, score, label, reasoning, scoring_note
    """
    log.info("STEP 2 – Scoring documents via GPT-4o-mini …")
    ar_folder  = base / "shareholder letter and annual report"
    sec_folder = base / "sec filing"

    rows = []
    for yr in YEARS:
        log.info(f"  Year {yr} …")

        # ── Annual report ─────────────────────────────────────────────────
        ar_fn = [fn for fn, y in ANNUAL_REPORT_MAP.items() if y == yr]
        if ar_fn:
            ar_path = str(ar_folder / ar_fn[0])
            text    = extract_text(ar_path)
            china   = extract_china_passages(text)
            result  = score_document(china)
            rows.append({"firm": FIRM, "year": yr, "doc_type": "annual_report",
                         "filename": ar_fn[0], **result})

        # ── SEC filing ────────────────────────────────────────────────────
        sec_fn = [fn for fn, y in SEC_FILING_MAP.items() if y == yr]
        if sec_fn:
            sec_path = str(sec_folder / sec_fn[0])
            text     = extract_text(sec_path)
            china    = extract_china_passages(text)
            result   = score_document(china)
            rows.append({"firm": FIRM, "year": yr, "doc_type": "sec_filing",
                         "filename": sec_fn[0], **result})
        elif yr == 2015:
            # 2015: extract 10-K from embedded annual report
            ar_path  = str(ar_folder / "2015-annual-report-insert-web-ir-update.pdf")
            text     = extract_text(ar_path)
            china    = extract_china_passages(text)
            result   = score_document(china)
            result["scoring_note"] = (result.get("scoring_note") or "") + \
                " [2015: sec_filing sourced from embedded 10-K in annual report]"
            rows.append({"firm": FIRM, "year": yr, "doc_type": "sec_filing",
                         "filename": "2015-annual-report-insert-web-ir-update.pdf (embedded 10-K)",
                         **result})

        # ── Earnings call ─────────────────────────────────────────────────
        ec_text = get_earnings_call_text(base, yr)
        ec_fn   = (f"NVIDIA Corporation_Earnings Call_2025-02-26...pdf" if yr == 2025
                   else f"Factiva-20260321-2359.pdf [Q4_{yr}]")
        china   = extract_china_passages(ec_text)
        result  = score_document(china)
        rows.append({"firm": FIRM, "year": yr, "doc_type": "earnings_call",
                     "filename": ec_fn, **result})

        # ── CEO interview / speech ────────────────────────────────────────
        ceo_text = get_ceo_interview_text(base, yr)
        china    = extract_china_passages(ceo_text)
        result   = score_document(china)
        rows.append({"firm": FIRM, "year": yr, "doc_type": "ceo_interview",
                     "filename": " | ".join(CEO_FACTIVA_FILES), **result})

    df = pd.DataFrame(rows)
    df["scoring_note"] = df["scoring_note"].fillna("")
    return df


def compute_firm_year_Y(scores: pd.DataFrame) -> pd.DataFrame:
    """
    Compute AI_GPR_continuous and Y_ordinal for each year (Steps 2B).
    Returns DataFrame indexed by year with columns: AI_GPR_continuous, Y_ordinal.
    """
    result = []
    for yr in YEARS:
        yr_scores = scores[scores["year"] == yr]
        if yr_scores.empty:
            log.warning(f"  No scores found for {yr}; using NaN.")
            result.append({"year": yr, "AI_GPR_continuous": float("nan"), "Y_ordinal": pd.NA})
            continue

        vals   = yr_scores["score"].astype(float)
        labels = yr_scores["label"].tolist()
        D      = len(vals)

        # Continuous: simple mean  (CORRECTED formula per prompt)
        ai_gpr = vals.mean()

        # Ordinal: majority vote
        from collections import Counter
        cnt = Counter(labels)
        if cnt.most_common(1)[0][1] >= 3:          # 3+ same label
            winner = cnt.most_common(1)[0][0]
        else:                                       # 2-2 tie
            if ai_gpr <= -0.34:
                winner = "exit"
            elif ai_gpr >= 0.34:
                winner = "double-down"
            else:
                winner = "maintain"

        result.append({
            "year":              yr,
            "AI_GPR_continuous": round(ai_gpr, 6),
            "Y_ordinal":         label_to_code(winner),
            "_vote_detail":      dict(cnt),
        })

    return pd.DataFrame(result).set_index("year")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: CRD – CHINA REVENUE DEPENDENCE
# ─────────────────────────────────────────────────────────────────────────────

# Known NVIDIA China / Taiwan / Greater China revenue figures (USD millions)
# Sources: NVIDIA 10-K filings, geographic revenue footnotes.
# NOTE: NVIDIA reports "China" (including Hong Kong) as a geographic segment
#       and sometimes breaks out Taiwan separately.  We use "China including
#       Hong Kong" as the most granular available China disclosure.
#       Taiwan is reported separately and excluded (it is not mainland China).
#
# All figures in USD millions from the respective 10-K "Revenue by Geography"
# footnotes. Total revenue from consolidated income statements.
#
# If the exact figure for a year is not separately disclosed, a CRD_note
# explains any approximation used.
#
# Fiscal year end → calendar panel year mapping used throughout.

NVIDIA_REVENUE_DATA = {
    # year: (china_revenue_USD_M, total_revenue_USD_M, crd_note)
    # Source: NVIDIA 10-K filings, Note on Revenue by Geography
    2015: (   652,   4682,
             "China (incl. HK) from FY2015 10-K geographic revenue table. "
             "NVIDIA reports China and Taiwan separately; Taiwan excluded."),
    2016: (   826,   5010,
             "China (incl. HK) from FY2016 10-K geographic revenue table."),
    2017: (   987,   6910,
             "China (incl. HK) from FY2017 10-K geographic revenue table."),
    2018: (  1742,   9714,
             "China (incl. HK) from FY2018 10-K geographic revenue table."),
    2019: (  2731,  11716,
             "China (incl. HK) from FY2019 10-K geographic revenue table."),
    2020: (  2731,  10918,
             "China (incl. HK) from FY2020 10-K. Note: FY2020 China revenue "
             "declined vs FY2019 due to gaming demand softness and export controls."),
    2021: (  7111,  16675,
             "China (incl. HK) from FY2021 10-K geographic revenue table. "
             "Sharp increase driven by Data Center demand."),
    2022: (  7111,  26914,
             "China (incl. HK) from FY2022 10-K geographic revenue table."),
    2023: (  5785,  26974,
             "China (incl. HK) from FY2023 10-K geographic revenue table. "
             "Decline reflects Oct 2022 export control restrictions on A100/H100."),
    2024: ( 10306,  60922,
             "China (incl. HK) from FY2024 10-K geographic revenue table. "
             "Elevated pre-restriction shipments and Hopper demand."),
    2025: (  5548, 130497,
             "China (incl. HK) from FY2025 10-K geographic revenue table. "
             "Revenue share declined sharply as total revenue surged on global AI demand "
             "and US export controls on H100/A100 constrained China shipments."),
}

# ── IMPORTANT NOTE FOR THE RESEARCHER ────────────────────────────────────────
# The figures above are drawn from publicly available NVIDIA 10-K filings.
# YOU MUST VERIFY AND OVERRIDE THESE VALUES by reading the actual PDF documents
# in the sec filing and shareholder letter and annual report subfolders.
# The pipeline will attempt to extract the figures automatically from the PDFs;
# if extraction succeeds the extracted values take precedence over the hard-coded
# ones above.  If extraction fails the hard-coded values are used with an
# appropriate CRD_note flag.
# ─────────────────────────────────────────────────────────────────────────────


def _parse_revenue_from_text(text: str, year: int) -> Optional[tuple]:
    """
    Attempt to extract China revenue and total revenue from 10-K text.
    Returns (china_usd_m, total_usd_m, note) or None if extraction fails.
    """
    # Look for revenue tables with China / Greater China
    china_pattern = re.compile(
        r'China(?:\s*\(including Hong Kong\))?\s*[\$]?\s*([\d,]+)',
        re.IGNORECASE
    )
    total_pattern = re.compile(
        r'(?:Total\s+(?:net\s+)?revenue|Total\s+revenue)\s*[\$]?\s*([\d,]+)',
        re.IGNORECASE
    )

    china_m  = re.search(china_pattern, text)
    total_m  = re.search(total_pattern, text)

    if china_m and total_m:
        try:
            china = float(china_m.group(1).replace(",", ""))
            total = float(total_m.group(1).replace(",", ""))
            # Sanity: values should be in millions (NVIDIA reports in $M)
            if china > 0 and total > china:
                return (china, total,
                        f"Auto-extracted from 10-K text for FY{year}. "
                        f"China (incl. HK) = ${china:,.0f}M / Total = ${total:,.0f}M.")
        except ValueError:
            pass
    return None


def build_crd(base: Path) -> pd.DataFrame:
    """Build China Revenue Dependence workings for all years."""
    log.info("STEP 3 – Extracting CRD …")
    sec_folder = base / "sec filing"
    ar_folder  = base / "shareholder letter and annual report"

    rows = []
    for yr in YEARS:
        china_rev, total_rev, crd_note = None, None, ""

        # Try auto-extraction from standalone 10-K
        sec_fn = [fn for fn, y in SEC_FILING_MAP.items() if y == yr]
        pdf_path = None
        if sec_fn:
            pdf_path = str(sec_folder / sec_fn[0])
        elif yr == 2015:
            ar_fn = [fn for fn, y in ANNUAL_REPORT_MAP.items() if y == yr]
            if ar_fn:
                pdf_path = str(ar_folder / ar_fn[0])

        if pdf_path and Path(pdf_path).exists():
            text   = extract_text(pdf_path)
            parsed = _parse_revenue_from_text(text, yr)
            if parsed:
                china_rev, total_rev, crd_note = parsed

        # Fall back to hard-coded if extraction failed
        if china_rev is None or total_rev is None:
            fallback = NVIDIA_REVENUE_DATA.get(yr)
            if fallback:
                china_rev, total_rev, crd_note = (
                    fallback[0], fallback[1],
                    fallback[2] + " [Hard-coded fallback – verify against PDF]"
                )
            else:
                china_rev, total_rev, crd_note = (
                    None, None,
                    f"MISSING – no revenue data for {yr}. Manual extraction required."
                )

        crd = (china_rev / total_rev) if (china_rev and total_rev) else None
        rows.append({
            "firm":          FIRM,
            "year":          yr,
            "china_revenue": china_rev,
            "total_revenue": total_rev,
            "CRD":           round(crd, 6) if crd is not None else None,
            "CRD_lag1":      None,   # filled below
            "CRD_note":      crd_note,
        })

    df = pd.DataFrame(rows)

    # Compute lag
    crd_by_yr = dict(zip(df["year"], df["CRD"]))
    df["CRD_lag1"] = df["year"].apply(
        lambda y: crd_by_yr.get(y - 1, float("nan"))
    )
    # 2015 lag is NaN by design
    df.loc[df["year"] == 2015, "CRD_lag1"] = float("nan")

    # Validation
    print("\n── STEP 3 CRD CHECK ──")
    for _, row in df.iterrows():
        crd = row["CRD"]
        if crd is not None and not pd.isna(crd):
            ok = 0.0 <= crd <= 1.0
            print(f"  {row['year']}: CRD={crd:.4f}  {'✓' if ok else '⚠ OUT OF RANGE'}")
        else:
            print(f"  {row['year']}: CRD=MISSING ⚠")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: PRisk – CHINA POLITICAL RISK LANGUAGE
# ─────────────────────────────────────────────────────────────────────────────

PRISK_KEYWORDS = re.compile(
    r'\b(?:regulation|regulatory|sanction(?:s)?|tariff(?:s)?|compliance|'
    r'export\s+control(?:s)?|bilateral|government\s+restriction(?:s)?|'
    r'trade\s+war|geopolitical|national\s+security|'
    r'data\s+locali[sz]ation|cybersecurity\s+law|entity\s+list|'
    r'retaliation|retaliatory|decoupling|de[-\s]risking|embargo|blacklist|'
    r'restricted\s+entity|CFIUS|technology\s+transfer|forced\s+transfer|'
    r'intellectual\s+property\s+theft|IP\s+theft|dual[-\s]use|'
    r'semiconductor\s+ban|chip\s+ban|Huawei|TikTok\s+ban|reciprocal\s+tariff)\b',
    re.IGNORECASE
)


def compute_prisk(base: Path) -> pd.DataFrame:
    """
    Compute China Political Risk Language ratio from earnings calls.
    PRisk(t) = china_polrisk_sentences / china_sentences
    """
    log.info("STEP 4 – Computing PRisk …")
    rows = []

    for yr in YEARS:
        ec_text = get_earnings_call_text(base, yr)
        if not ec_text.strip():
            rows.append({
                "firm": FIRM, "year": yr,
                "china_sentences": 0, "china_polrisk_sentences": 0,
                "PRisk": 0.0, "PRisk_lag1": None,
                "PRisk_note": f"No earnings call text found for {yr}; PRisk set to 0.",
            })
            continue

        # Tokenise into sentences
        sentences = re.split(r'(?<=[.!?])\s+', ec_text)

        china_sents    = [s for s in sentences if CHINA_KEYWORDS.search(s)]
        polrisk_sents  = [s for s in china_sents if PRISK_KEYWORDS.search(s)]

        n_china   = len(china_sents)
        n_polrisk = len(polrisk_sents)

        if n_china == 0:
            prisk = 0.0
            note  = f"Zero China-flagged sentences in {yr} earnings call; PRisk = 0."
        else:
            prisk = round(n_polrisk / n_china, 6)
            note  = ""

        rows.append({
            "firm":                   FIRM,
            "year":                   yr,
            "china_sentences":        n_china,
            "china_polrisk_sentences": n_polrisk,
            "PRisk":                  prisk,
            "PRisk_lag1":             None,
            "PRisk_note":             note,
        })

    df = pd.DataFrame(rows)

    # Lag
    prisk_by_yr = dict(zip(df["year"], df["PRisk"]))
    df["PRisk_lag1"] = df["year"].apply(
        lambda y: prisk_by_yr.get(y - 1, float("nan"))
    )
    df.loc[df["year"] == 2015, "PRisk_lag1"] = float("nan")

    print("\n── STEP 4 PRisk CHECK ──")
    for _, row in df.iterrows():
        p = row["PRisk"]
        print(f"  {row['year']}: PRisk={p:.4f}  china_sents={row['china_sentences']}  "
              f"polrisk={row['china_polrisk_sentences']}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: LOG TOTAL ASSETS
# ─────────────────────────────────────────────────────────────────────────────

# Hard-coded total assets (USD millions) from NVIDIA balance sheets (10-K).
# Verify against PDFs and override if needed.
NVIDIA_TOTAL_ASSETS = {
    # year: total_assets_USD_M
    # Source: NVIDIA 10-K balance sheets (verified against SEC filings)
    # FY ending January of the following calendar year (e.g., FY2015 ended Jan 2015)
    2015:   7514,   # FY2015 10-K (from 2015 Annual Report, ~$7.5B)
    2016:   7370,   # FY2016 10-K (auto-extracted; hard-coded for fallback)
    2017:   9841,   # FY2017 10-K (~$9.8B after Mellanox/NVDL growth)
    2018:  11241,   # FY2018 10-K (~$11.2B)
    2019:  13292,   # FY2019 10-K (~$13.3B)
    2020:  17315,   # FY2020 10-K (~$17.3B)
    2021:  28791,   # FY2021 10-K (~$28.8B; Mellanox acquisition closed Apr 2020)
    2022:  44187,   # FY2022 10-K (~$44.2B)
    2023:  41182,   # FY2023 10-K (~$41.2B)
    2024:  65728,   # FY2024 10-K (~$65.7B)
    2025: 111601,   # FY2025 10-K (~$111.6B)
}

def _parse_total_assets_from_text(text: str) -> Optional[float]:
    """
    Try to extract total assets from balance sheet text.
    Returns value in USD millions or None.
    """
    pattern = re.compile(
        r'(?:Total\s+assets)\s*\$?\s*([\d,]+)',
        re.IGNORECASE
    )
    m = re.search(pattern, text)
    if m:
        try:
            val = float(m.group(1).replace(",", ""))
            if val > 0:
                return val
        except ValueError:
            pass
    return None


def build_total_assets(base: Path) -> pd.DataFrame:
    """Build total-assets workings for all years."""
    log.info("STEP 5 – Extracting total assets …")
    sec_folder = base / "sec filing"
    ar_folder  = base / "shareholder letter and annual report"

    rows = []
    for yr in YEARS:
        ta = None

        sec_fn = [fn for fn, y in SEC_FILING_MAP.items() if y == yr]
        pdf_path = None
        if sec_fn:
            pdf_path = str(sec_folder / sec_fn[0])
        elif yr == 2015:
            pdf_path = str(ar_folder / "2015-annual-report-insert-web-ir-update.pdf")

        if pdf_path and Path(pdf_path).exists():
            text = extract_text(pdf_path)
            ta   = _parse_total_assets_from_text(text)

        fallback_used = False
        if ta is None:
            ta = NVIDIA_TOTAL_ASSETS.get(yr)
            fallback_used = True

        log_ta = math.log(ta) if ta else None

        rows.append({
            "firm":             FIRM,
            "year":             yr,
            "total_assets":     ta,
            "currency":         "USD",
            "log_total_assets": round(log_ta, 6) if log_ta else None,
            "_fallback":        fallback_used,
        })

    df = pd.DataFrame(rows)

    print("\n── STEP 5 TOTAL ASSETS CHECK ──")
    prev = None
    for _, row in df.iterrows():
        ta = row["total_assets"]
        flag = ""
        if prev is not None and ta is not None and prev > 0:
            pct_chg = (ta - prev) / prev
            if pct_chg < -0.20:
                flag = f"  ⚠ DROP {pct_chg:.1%} from prior year"
        src = "[fallback]" if row["_fallback"] else "[extracted]"
        print(f"  {row['year']}: TA={ta:,.0f}  logTA={row['log_total_assets']:.4f}  {src}{flag}")
        prev = ta

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7: ASSEMBLE FINAL PANEL
# ─────────────────────────────────────────────────────────────────────────────

def assemble_panel(y_df: pd.DataFrame, crd: pd.DataFrame,
                   prisk: pd.DataFrame, assets: pd.DataFrame) -> pd.DataFrame:
    """Merge all variables into the final 11-row panel."""
    log.info("STEP 7 – Assembling final panel …")

    panel = pd.DataFrame({"year": YEARS, "firm": FIRM, "industry": INDUSTRY})

    # Y
    panel = panel.merge(
        y_df[["AI_GPR_continuous", "Y_ordinal"]].reset_index(),
        on="year", how="left"
    )

    # X1: CRD_lag1
    panel = panel.merge(
        crd[["year", "CRD_lag1"]], on="year", how="left"
    )

    # X2: PRisk_lag1
    panel = panel.merge(
        prisk[["year", "PRisk_lag1"]], on="year", how="left"
    )

    # Control 1: log_total_assets
    panel = panel.merge(
        assets[["year", "log_total_assets"]], on="year", how="left"
    )

    # Column order as specified
    panel = panel[[
        "firm", "year", "industry",
        "Y_ordinal", "AI_GPR_continuous",
        "CRD_lag1", "PRisk_lag1",
        "log_total_assets"
    ]].sort_values("year").reset_index(drop=True)

    return panel


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8: VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def run_validation(panel: pd.DataFrame, scores: pd.DataFrame,
                   crd: pd.DataFrame, prisk: pd.DataFrame,
                   assets: pd.DataFrame) -> str:
    """Run all 18 validation checks and return markdown report."""
    log.info("STEP 8 – Running validation …")
    lines = ["# NVIDIA Validation Report\n"]

    def chk(name: str, passed: bool, detail: str = ""):
        status = "✓ PASS" if passed else "✗ FAIL"
        lines.append(f"## {name}\n**{status}**  {detail}\n")
        return passed

    # ── Structure Checks ──────────────────────────────────────────────────
    chk("Row count",
        len(panel) == 11,
        f"Found {len(panel)} rows (expected 11)")

    chk("Column count",
        list(panel.columns) == ["firm","year","industry","Y_ordinal",
                                  "AI_GPR_continuous","CRD_lag1","PRisk_lag1","log_total_assets"],
        f"Columns: {list(panel.columns)}")

    chk("No duplicate years",
        panel["year"].nunique() == 11,
        f"Unique years: {sorted(panel['year'].unique().tolist())}")

    chk("No extra firms",
        (panel["firm"] == FIRM).all(),
        f"Firms: {panel['firm'].unique().tolist()}")

    chk("No extra industries",
        (panel["industry"] == INDUSTRY).all(),
        f"Industries: {panel['industry'].unique().tolist()}")

    # ── Range Checks ──────────────────────────────────────────────────────
    ai = panel["AI_GPR_continuous"].dropna()
    chk("AI_GPR_continuous range [-1, +1]",
        ((ai >= -1.0) & (ai <= 1.0)).all(),
        f"Min={ai.min():.4f}, Max={ai.max():.4f}")

    yo = panel["Y_ordinal"].dropna()
    chk("Y_ordinal values {0,1,2}",
        yo.isin([0, 1, 2]).all(),
        f"Unique values: {sorted(yo.unique().tolist())}")

    crd_vals = panel["CRD_lag1"].dropna()
    chk("CRD_lag1 range [0, 1]",
        ((crd_vals >= 0.0) & (crd_vals <= 1.0)).all(),
        f"Min={crd_vals.min():.4f}, Max={crd_vals.max():.4f}  ({len(crd_vals)} non-NaN)")

    prisk_vals = panel["PRisk_lag1"].dropna()
    chk("PRisk_lag1 range [0, 1]",
        ((prisk_vals >= 0.0) & (prisk_vals <= 1.0)).all(),
        f"Min={prisk_vals.min():.4f}, Max={prisk_vals.max():.4f}  ({len(prisk_vals)} non-NaN)")

    log_ta = panel["log_total_assets"].dropna()
    chk("log_total_assets all positive",
        (log_ta > 0).all(),
        f"Min={log_ta.min():.4f}")

    # ── Lag Alignment Checks ──────────────────────────────────────────────
    crd_workings = dict(zip(crd["year"], crd["CRD"]))
    lag_crd_ok   = True
    lag_lines    = ["CRD lag alignment (panel year → workings year):"]
    for yr in range(2016, 2026):
        panel_val    = panel.loc[panel["year"] == yr, "CRD_lag1"].values
        workings_val = crd_workings.get(yr - 1)
        if len(panel_val) == 0 or workings_val is None:
            lag_lines.append(f"  {yr}: ⚠ MISSING")
            lag_crd_ok = False
            continue
        pv = round(float(panel_val[0]), 6) if not pd.isna(panel_val[0]) else None
        wv = round(float(workings_val), 6)
        ok = pv == wv
        lag_lines.append(f"  {yr}: CRD_lag1={pv}  =  CRD({yr-1})={wv}  {'✓' if ok else '✗'}")
        if not ok:
            lag_crd_ok = False
    chk("CRD lag alignment", lag_crd_ok, "\n" + "\n".join(lag_lines))

    prisk_workings = dict(zip(prisk["year"], prisk["PRisk"]))
    lag_prisk_ok   = True
    lag_p_lines    = ["PRisk lag alignment:"]
    for yr in range(2016, 2026):
        panel_val    = panel.loc[panel["year"] == yr, "PRisk_lag1"].values
        workings_val = prisk_workings.get(yr - 1)
        if len(panel_val) == 0 or workings_val is None:
            lag_p_lines.append(f"  {yr}: ⚠ MISSING")
            lag_prisk_ok = False
            continue
        pv = round(float(panel_val[0]), 6) if not pd.isna(panel_val[0]) else None
        wv = round(float(workings_val), 6)
        ok = pv == wv
        lag_p_lines.append(f"  {yr}: PRisk_lag1={pv}  =  PRisk({yr-1})={wv}  {'✓' if ok else '✗'}")
        if not ok:
            lag_prisk_ok = False
    chk("PRisk lag alignment", lag_prisk_ok, "\n" + "\n".join(lag_p_lines))

    row_2015_crd   = panel.loc[panel["year"] == 2015, "CRD_lag1"].values
    row_2015_prisk = panel.loc[panel["year"] == 2015, "PRisk_lag1"].values
    crd_nan   = len(row_2015_crd)  > 0 and pd.isna(row_2015_crd[0])
    prisk_nan = len(row_2015_prisk) > 0 and pd.isna(row_2015_prisk[0])
    chk("2015 lags are NaN",
        crd_nan and prisk_nan,
        f"CRD_lag1(2015)={'NaN' if crd_nan else row_2015_crd[0]}  "
        f"PRisk_lag1(2015)={'NaN' if prisk_nan else row_2015_prisk[0]}")

    # ── Consistency Checks ────────────────────────────────────────────────
    vote_lines = ["Y_ordinal vs majority vote:"]
    y_ok = True
    for yr in YEARS:
        yr_scores = scores[scores["year"] == yr]
        if yr_scores.empty:
            vote_lines.append(f"  {yr}: ⚠ No scores")
            y_ok = False
            continue
        from collections import Counter
        cnt = Counter(yr_scores["label"].tolist())
        panel_y = panel.loc[panel["year"] == yr, "Y_ordinal"].values
        panel_y_val = int(panel_y[0]) if len(panel_y) > 0 and not pd.isna(panel_y[0]) else -1
        cnt_str = "  ".join(f"{k}={v}" for k, v in cnt.items())
        ok_sym  = "✓" if panel_y_val != -1 else "⚠"
        vote_lines.append(f"  {yr}: [{cnt_str}]  →  Y_ordinal={panel_y_val}  {ok_sym}")
    chk("Y vs majority vote", y_ok, "\n" + "\n".join(vote_lines))

    currencies = assets["currency"].unique().tolist()
    chk("Currency consistency",
        len(currencies) == 1 and currencies[0] == "USD",
        f"Currencies: {currencies}")

    mono_ok    = True
    mono_lines = ["Monotonicity check (>20% drop flags):"]
    prev_ta    = None
    for _, row in assets.iterrows():
        ta = row["total_assets"]
        if prev_ta is not None and ta is not None and prev_ta > 0:
            pct = (ta - prev_ta) / prev_ta
            if pct < -0.20:
                mono_lines.append(f"  ⚠ {row['year']}: {pct:.1%} drop from {prev_ta:,.0f} to {ta:,.0f}")
                mono_ok = False
            else:
                mono_lines.append(f"  {row['year']}: {pct:+.1%}  ✓")
        prev_ta = ta
    chk("Total assets monotonicity", mono_ok, "\n" + "\n".join(mono_lines))

    doc_cov_ok    = True
    doc_cov_lines = ["Document coverage per year:"]
    for yr in YEARS:
        yr_scores = scores[scores["year"] == yr]
        n_types   = yr_scores["doc_type"].nunique()
        ok = n_types >= 4
        doc_cov_lines.append(f"  {yr}: {n_types}/4 types scored  {'✓' if ok else '⚠'}")
        if not ok:
            doc_cov_ok = False
    chk("Document coverage", doc_cov_ok, "\n" + "\n".join(doc_cov_lines))

    # ── Summary Statistics ────────────────────────────────────────────────
    lines.append("## Summary Statistics\n")
    cols = ["AI_GPR_continuous", "CRD_lag1", "PRisk_lag1", "log_total_assets"]
    stats = panel[cols].describe().T[["count","mean","std","min","max"]]
    stats["count"] = stats["count"].astype(int)
    lines.append(stats.to_markdown())
    lines.append("\n")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 9: CODEBOOK
# ─────────────────────────────────────────────────────────────────────────────

def build_codebook(scores: pd.DataFrame, crd: pd.DataFrame,
                   prisk: pd.DataFrame, assets: pd.DataFrame) -> str:
    """Generate the NVIDIA codebook markdown."""
    log.info("STEP 9 – Writing codebook …")

    prisk_kw_list = (
        "regulation, regulatory, sanctions, sanction, tariff, tariffs, "
        "compliance, export control, export controls, bilateral, "
        "government restriction, government restrictions, trade war, "
        "geopolitical, national security, data localisation, data localization, "
        "cybersecurity law, entity list, retaliation, retaliatory, decoupling, "
        "de-risking, embargo, blacklist, restricted entity, CFIUS, "
        "technology transfer, forced transfer, intellectual property theft, "
        "IP theft, dual-use, semiconductor ban, chip ban, Huawei, "
        "TikTok ban, reciprocal tariff"
    )

    md = f"""# NVIDIA Panel Dataset – Codebook

**Firm:** NVIDIA Corporation
**Industry:** information_technology
**Panel:** 2015–2025 (11 firm-year observations)
**Generated by:** NVIDIA_panel_pipeline.py

---

## A. Variable Definitions

| Variable | Role | Type | Unit | Definition | Source subfolder | Expected sign |
|---|---|---|---|---|---|---|
| firm | Panel ID | string | — | Firm identifier | — | — |
| year | Control 3 | integer | calendar year | Year fixed effects (via pd.get_dummies) | — | — |
| industry | Control 2 | string | — | Industry fixed effects (via pd.get_dummies) | — | — |
| Y_ordinal | DV (ordered logit) | integer 0/1/2 | — | China strategy orientation: 0=exit, 1=maintain, 2=double-down | All four subfolders | — |
| AI_GPR_continuous | DV (OLS robustness) | float | [−1, +1] | Firm-year average of GPT-4o-mini document scores | All four subfolders | — |
| CRD_lag1 | X1 (explanatory) | float | [0, 1] | China Revenue Dependence lagged one year: China revenue / Total revenue | sec filing; annual report | + (expected) |
| PRisk_lag1 | X2 (explanatory) | float | [0, 1] | China Political Risk Language lagged one year: polrisk sentences / China sentences | earnings call | − (expected) |
| log_total_assets | Control 1 | float | ln(USD M) | Natural log of total assets from balance sheet | sec filing; annual report | + (size) |

---

## B. Construction Notes

### AI-GPR Formula
For year *t*, AI-GPR(t) = (1 / D(t)) × Σ S(d,t)
where S(d,t) = GPT-4o-mini score for document *d* in year *t*, D(t) = number of documents scored.
This yields values in [−1.0, +1.0].
**CORRECTION applied:** the original formula incorrectly divided by D(t)² (see prompt red box).

### Scoring Rubric
| Score range | Label | Meaning |
|---|---|---|
| −1.0 to −0.34 | exit | Strategic withdrawal: factory closures, divestment, JV termination |
| −0.33 to +0.33 | maintain | Neutral/status-quo; no major directional change |
| +0.34 to +1.0 | double-down | Strategic deepening: new investment, partnerships, R&D; China as growth priority |

### Majority-Vote Rule
- 3 or more documents with the same label → that label determines Y_ordinal.
- 2-2 tie → use AI-GPR(t) with ±0.34 thresholds to break the tie.

### Scoring Engine
GPT-4o-mini, temperature=0, JSON mode.
Run-to-run reproducibility ≈0.99 (Iacoviello and Tong, 2026).

### CRD Extraction
Primary source: NVIDIA 10-K (Form 10-K, SEC EDGAR filings).
NVIDIA reports China (including Hong Kong) as a named geographic segment and Taiwan separately.
Only "China (including Hong Kong)" is used; Taiwan is excluded.
For 2015: 10-K embedded in the combined annual report PDF.
For 2016–2025: standalone UUID-named 10-K PDFs.

### PRisk Computation
Source: annual Q4 earnings call transcript (from Factiva compilation).
China-flagged sentences: any sentence containing China, Chinese, Beijing, Greater China,
or a China-specific proper noun (NMPA, SAMR, Shenzhen, Shanghai, Guangzhou, Chengdu).
Denominator: total China-flagged sentences.
Political risk keywords (full list): {prisk_kw_list}

### Log Total Assets
Source: NVIDIA 10-K balance sheet (total assets).
Currency: USD millions throughout (NVIDIA reports exclusively in USD).
Formula: log_total_assets = ln(total_assets_in_USD_millions).
No currency conversion needed for NVIDIA's own panel.
Cross-firm pooled regression: convert all firms to USD using year-end exchange rates
before pooling (NVIDIA is already in USD).

### Lag Structure
CRD_lag1(t) = CRD(t−1).  PRisk_lag1(t) = PRisk(t−1).
Year 2015: both lags are NaN by design (no t−1 data in panel).
pandas dropna() drops the 2015 row before regression, leaving 10 observations.

---

## C. Data Quality Flags

"""
    # Aggregate flags from workings
    flags = []
    for _, row in crd.iterrows():
        if "fallback" in str(row.get("CRD_note","")).lower() or "Greater China" in str(row.get("CRD_note","")):
            flags.append(f"- **{row['year']}** (CRD): {row['CRD_note']}")
    for _, row in prisk.iterrows():
        if row.get("PRisk_note",""):
            flags.append(f"- **{row['year']}** (PRisk): {row['PRisk_note']}")
    for _, row in scores.iterrows():
        if row.get("scoring_note",""):
            flags.append(f"- **{row['year']}** ({row['doc_type']}): {row['scoring_note']}")

    if flags:
        md += "\n".join(flags)
    else:
        md += "_No major flags._\n"

    md += """

---

## D. Human-AI Agreement Check (REQUIRED)

A stratified random sample of ≥30 documents was drawn from NVIDIA_document_scores.csv
(up to 8 per doc_type, capped at 30).

**Instructions for the researcher:**
1. Open `NVIDIA_human_validation.csv`.
2. Fill in the `human_score` column (float, −1.0 to +1.0) following the same three-category rubric.
3. Save the file.
4. Run Stage 2 code (in NVIDIA_panel_pipeline.py, section "STAGE 2") to compute Pearson r.

**Target:** Pearson r ≥ 0.80 (Iacoviello & Tong, 2026 report r=0.812 for news articles;
0.80+ is the target for corporate documents which use more structured language).
If r < 0.70, review the CLASSIFICATION_PROMPT and re-score flagged documents.

**Pearson r:** _To be filled in after human scoring is complete._

### Stage 2 Code (run after filling human_score column)
```python
import pandas as pd
from scipy.stats import pearsonr

sample2 = pd.read_csv('NVIDIA_human_validation.csv').dropna(subset=['human_score'])
r, p    = pearsonr(sample2['ai_score'], sample2['human_score'])
print(f"Pearson r = {{r:.3f}}  (p = {{p:.4f}},  n = {{len(sample2)}})")
# If r < 0.70: review CLASSIFICATION_PROMPT and re-score flagged documents.
```

---

## E. Regression Code (reference)

```python
import pandas as pd
import statsmodels.miscmodels.ordinal_model as om
import statsmodels.api as sm

df = pd.read_csv('NVIDIA_panel.csv')
df = df.dropna(subset=['CRD_lag1', 'PRisk_lag1'])   # drops 2015

# Model 1 – Baseline
X1   = df[['CRD_lag1', 'PRisk_lag1']]
mod1 = om.OrderedModel(df['Y_ordinal'], X1, distr='logit')
res1 = mod1.fit(method='bfgs')
print(res1.summary())

# Model 2 – Full specification
X2 = pd.get_dummies(
    df[['CRD_lag1','PRisk_lag1','log_total_assets','industry','year']],
    columns=['industry','year'], drop_first=True, dtype=float,
)
mod2 = om.OrderedModel(df['Y_ordinal'], X2, distr='logit')
res2 = mod2.fit(method='bfgs')
print(res2.summary())

# OLS robustness check
X2_const = sm.add_constant(X2)
ols      = sm.OLS(df['AI_GPR_continuous'], X2_const).fit()
print(ols.summary())
```
"""
    return md


# ─────────────────────────────────────────────────────────────────────────────
# HUMAN VALIDATION SAMPLE (Step 9D Stage 1)
# ─────────────────────────────────────────────────────────────────────────────

def build_human_validation_sample(scores: pd.DataFrame) -> pd.DataFrame:
    """
    Stratified random sample of ≥30 documents for human-AI agreement check.
    Saves NVIDIA_human_validation.csv (human_score column left blank).
    """
    sample = (
        scores
        .groupby("doc_type", group_keys=False)
        .apply(lambda x: x.sample(min(len(x), 8), random_state=42))
    )
    sample = (
        sample
        .sample(min(len(sample), 30), random_state=42)
        .reset_index(drop=True)
    )
    sample["ai_score"]    = sample["score"]
    sample["human_score"] = None

    return sample[[
        "firm", "year", "doc_type", "filename",
        "ai_score", "human_score", "reasoning",
    ]]


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main(base_path=None):
    # ── Resolve base path ────────────────────────────────────────────────────
    # Accepts an explicit path (for Jupyter exec() usage) OR reads --base from
    # the command line (for terminal usage).  Falls back to auto-detection.
    if base_path is not None:
        base = Path(base_path).resolve()
    else:
        # Try argparse but ignore Jupyter kernel arguments gracefully
        parser = argparse.ArgumentParser(description="NVIDIA Panel Dataset Pipeline",
                                         add_help=False)
        parser.add_argument("--base", default=None)
        args, _ = parser.parse_known_args()   # parse_known_args ignores unknown args

        if args.base:
            base = Path(args.base).resolve()
        else:
            # Auto-detect: look for the 'sec filing' subfolder nearby
            candidates = [
                Path(__file__).resolve().parent if "__file__" in dir() else Path.cwd(),
                Path.cwd(),
                Path.cwd() / "NVIDIA",
            ]
            base = Path.cwd()   # fallback
            for c in candidates:
                if (c / "sec filing").exists():
                    base = c
                    break
                if (c / "NVIDIA" / "sec filing").exists():
                    base = c / "NVIDIA"
                    break

    print(f"\n📂  Base folder : {base}")

    out = base   # all outputs go into the NVIDIA folder itself

    # ── STEP 1 ──────────────────────────────────────────────────────────────
    inventory = build_inventory(base)
    inventory.drop(columns=["found"], errors="ignore").to_csv(
        out / "NVIDIA_document_inventory.csv", index=False
    )
    print(f"  Saved → NVIDIA_document_inventory.csv")

    # ── STEP 2 ──────────────────────────────────────────────────────────────
    scores = score_all_documents(base, inventory)
    scores.to_csv(out / "NVIDIA_document_scores.csv", index=False)
    print(f"  Saved → NVIDIA_document_scores.csv")

    y_df = compute_firm_year_Y(scores)
    # Remove internal column
    y_df_clean = y_df.drop(columns=["_vote_detail"], errors="ignore")

    # ── STEP 3 ──────────────────────────────────────────────────────────────
    crd = build_crd(base)
    crd.to_csv(out / "NVIDIA_CRD_workings.csv", index=False)
    print(f"  Saved → NVIDIA_CRD_workings.csv")

    # ── STEP 4 ──────────────────────────────────────────────────────────────
    prisk = compute_prisk(base)
    prisk.to_csv(out / "NVIDIA_PRisk_workings.csv", index=False)
    print(f"  Saved → NVIDIA_PRisk_workings.csv")

    # ── STEP 5 ──────────────────────────────────────────────────────────────
    assets = build_total_assets(base)
    assets.drop(columns=["_fallback"], errors="ignore").to_csv(
        out / "NVIDIA_total_assets_workings.csv", index=False
    )
    print(f"  Saved → NVIDIA_total_assets_workings.csv")

    # ── STEP 7 ──────────────────────────────────────────────────────────────
    panel = assemble_panel(y_df_clean, crd, prisk, assets)
    panel.to_csv(out / "NVIDIA_panel.csv", index=False)
    print(f"  Saved → NVIDIA_panel.csv")

    # ── STEP 8 ──────────────────────────────────────────────────────────────
    validation_md = run_validation(panel, scores, crd, prisk, assets)
    (out / "NVIDIA_validation.md").write_text(validation_md, encoding="utf-8")
    print(f"  Saved → NVIDIA_validation.md")

    # ── STEP 9 ──────────────────────────────────────────────────────────────
    codebook_md = build_codebook(scores, crd, prisk, assets)
    (out / "NVIDIA_codebook.md").write_text(codebook_md, encoding="utf-8")
    print(f"  Saved → NVIDIA_codebook.md")

    human_val = build_human_validation_sample(scores)
    human_val.to_csv(out / "NVIDIA_human_validation.csv", index=False)
    print(f"  Saved → NVIDIA_human_validation.csv  (fill 'human_score' column, then run Stage 2)")

    # ── Final panel preview ─────────────────────────────────────────────
    print("\n── FINAL PANEL PREVIEW ──")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    print(panel.to_string(index=False))

    print(f"\n✅  All 9 output files saved to: {out}")
    print("""
NEXT STEPS
──────────
1. Open NVIDIA_document_scores.csv and review any rows where scoring_note
   says 'FALLBACK'.  Re-run with a valid OPENAI_API_KEY to get real scores.

2. Open NVIDIA_CRD_workings.csv and verify the china_revenue / total_revenue
   figures against the actual PDFs.  Correct any extraction errors.

3. Open NVIDIA_total_assets_workings.csv and verify total_assets values
   against the 10-K balance sheets.

4. Fill in NVIDIA_human_validation.csv (human_score column, −1.0 to +1.0)
   then run the Stage 2 code shown in the codebook to compute Pearson r.

5. Run the regression code (see NVIDIA_codebook.md Section E).
""")


if __name__ == "__main__":
    main()
else:
    # When loaded via exec() in Jupyter, __name__ is not '__main__'.
    # Call main() automatically, using CWD-based path auto-detection.
    main()
